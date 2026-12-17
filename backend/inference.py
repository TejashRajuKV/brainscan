"""CPU inference for this project's seven classifiers and their training seeds."""
import base64
import io
from functools import lru_cache
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps

from backend.reliability import OutsideProfile, all_seed_policy, decision, policy, screen_image, zscore_policy
from backend.normalization import normalize_foreground
from src.data.preprocessing import build_transforms, resize_224
from src.models.checkpoints import SEEDS, seed_checkpoint
from src.models.kaggle_models import build_kaggle_model, get_default_cam_layer, list_kaggle_models

MODELS = tuple(list_kaggle_models())
LABELS = ('glioma', 'meningioma', 'notumor', 'pituitary')
LOCK = Lock()


def decode(data):
    try:
        with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as im:
            if min(im.size) < 32 or im.width * im.height > 12_000_000:
                raise ValueError('Use an image at least 32 pixels per side and up to 12 megapixels.')
            if getattr(im, 'is_animated', False) or im.mode.startswith('I'):
                raise ValueError('Use a single 8-bit PNG or JPEG slice.')
            im = ImageOps.exif_transpose(im)
            if 'A' in im.getbands() or 'transparency' in im.info:
                if im.convert('RGBA').getchannel('A').getextrema()[0] < 255:
                    raise OutsideProfile('Transparent images are unsupported. Choose an opaque MRI slice.')
            if im.mode != 'L':
                thumbnail = np.asarray(im.convert('RGB').resize((128, 128)))
                # Training maximum mean channel spread was 3.46 on an 8-bit scale.
                if np.ptp(thumbnail, axis=2).mean() > 4:
                    raise OutsideProfile('Too much colour for the scan profile. Use an original grayscale slice.')
            pixels = np.asarray(im.convert('L'), dtype=np.float32)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Choose a readable PNG or JPEG image.') from exc
    if pixels.max() == pixels.min():
        raise ValueError('The image is blank. Choose a different slice.')
    if pixels.max() > 1:
        pixels /= 255
    return torch.from_numpy(resize_224(pixels)).unsqueeze(0)


@lru_cache(maxsize=len(MODELS) * len(SEEDS))
def load(name, seed=42):
    ck = torch.load(seed_checkpoint(name, seed), map_location='cpu', weights_only=True)
    if ck['model_name'] != name or tuple(ck['class_names']) != LABELS:
        raise ValueError('Unexpected checkpoint metadata')
    cfg = ck['config']['model']
    net = build_kaggle_model(name, num_classes=len(LABELS), in_channels=cfg['in_channels'],
                             pretrained=False, dropout=cfg['dropout'])
    net.load_state_dict(ck['state_dict'], strict=True)
    net.requires_grad_(False).eval()
    transform = build_transforms('test', in_channels=cfg['in_channels'],
                                 mean=ck['norm_mean'], std=ck['norm_std'])
    return net, transform, net.get_submodule(get_default_cam_layer(name, net))


def heatmap(score, features, image):
    # Each seed contributes through the gradient of the same winning score.
    grads = torch.autograd.grad(score, features)
    maps = [(x.detach() * g.mean((2, 3), keepdim=True)).sum(1).relu()
            for x, g in zip(features, grads)]
    cam = torch.stack(maps).mean(0)
    if not torch.isfinite(cam).all() or cam.max() <= cam.min():
        return None
    cam = (cam - cam.min()) / (cam.max() - cam.min())
    heat = torch.nn.functional.interpolate(cam[None], size=(224, 224), mode='bilinear',
                                            align_corners=False)[0, 0].numpy()[:, :, None]
    gray = image[0].numpy()[:, :, None]
    color = np.concatenate((np.ones_like(heat), heat ** 2, np.zeros_like(heat)), axis=2)
    rgb = gray * (1 - .75 * heat) + color * (.75 * heat)
    out = io.BytesIO()
    Image.fromarray((rgb.clip(0, 1) * 255).astype(np.uint8)).save(out, format='PNG')
    return base64.b64encode(out.getvalue()).decode('ascii')


def forward_seed(name, seed, image):
    net, transform, target = load(name, seed)
    x = transform(image.clone()).unsqueeze(0)
    features = []

    def capture(module, inputs, output):
        features.append(output.requires_grad_(True))

    handle = target.register_forward_hook(capture)
    try:
        start = perf_counter()
        logits = net(x)[0]
        ms = (perf_counter() - start) * 1000
    finally:
        handle.remove()
    return logits, features[0], ms


def average_logits(scores):
    # Average probabilities, never class IDs or raw logits. The log lets
    # temperature scaling operate on the pooled distribution.
    return torch.stack(scores).double().softmax(-1).mean(0).clamp_min(1e-12).log()


def predict(name, image, *, normalized=None, all_seeds=False):
    profile = all_seed_policy() if all_seeds else (zscore_policy() if normalized is not None else policy())
    source = normalized if normalized is not None else image
    seeds = SEEDS if all_seeds else (42,)
    scores, features, times = zip(*(forward_seed(name, seed, source) for seed in seeds))
    logits = average_logits(scores) if all_seeds else scores[0]
    row, probs = decision(logits, profile[name], LABELS)
    overlay = None
    if not row['abstained']:
        overlay = heatmap(logits[int(probs.argmax())], features, image)
    row.update(id=name, inference_ms=round(sum(times), 1), overlay=overlay)
    return row, probs


def combine(probabilities, *, zscore=False, all_seeds=False):
    # Votes count architectures, not individual training seeds.
    stack = torch.stack(probabilities)
    mean = stack.mean(0)
    votes = int((stack.argmax(1) == mean.argmax()).sum())
    profile = all_seed_policy() if all_seeds else (zscore_policy() if zscore else policy())
    config = profile['ensemble']
    result, _ = decision(mean.clamp_min(1e-12).log(), config, LABELS, agreement=votes)
    result.update(agreement=votes, min_agreement=config['min_agreement'])
    return result


def analyze(data, names, *, zscore=False, all_seeds=False):
    if zscore and all_seeds:
        raise ValueError('Experimental Z-score has only been calibrated for seed 42.')
    with LOCK:
        image = decode(data)
        screen_image(image, policy()['screen'])
        normalized = normalize_foreground(image) if zscore else None
        rows, probs = zip(*(predict(name, image, normalized=normalized, all_seeds=all_seeds)
                            for name in names))
        result = {'models': rows, 'screen': 'passed', 'zscore': zscore,
                  'seeds': SEEDS if all_seeds else (42,)}
        if len(rows) > 1:
            result['ensemble'] = combine(probs, zscore=zscore, all_seeds=all_seeds)
        return result
