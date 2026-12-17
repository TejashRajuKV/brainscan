"""Replay four-class MRI evaluations from local images without updating saved results."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import f1_score

from backend.inference import LABELS, MODELS, decode
from backend.normalization import normalize_foreground
from experiments.validation_logits import ROOT, partition
from src.data.preprocessing import build_transforms
from src.models.kaggle_models import build_kaggle_model

METHODS = ('baseline', 'zscore', 'percentile', 'histogram', 'clahe', 'tta')
STRESS = dict(noise=[5, 15, 30], brightness=[.8, .9, 1.1, 1.2],
              rotation=[-5, 5, -10, 10, -15, 15], jpeg=[90, 70, 50],
              blur=[.5, 1, 2], contrast=[.8, 1.2])


def checkpoint(name, seed, directory):
    table = ROOT / 'docs/study/checkpoints.csv'
    with table.open() as file:
        row = next(r for r in csv.DictReader(file) if r['model'] == name and int(r['seed']) == seed)
    path = directory / f'kaggle_{name}_unique_clean_s{seed}_f0_best.pt'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
            raise ValueError(f'Checkpoint hash mismatch for {path.name}')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['model_name'] != name or tuple(ck['class_names']) != LABELS:
        raise ValueError('Unexpected model or label order')
    cfg = ck['config']['model']
    net = build_kaggle_model(name, num_classes=4, in_channels=cfg['in_channels'],
                             pretrained=False, dropout=cfg['dropout'])
    net.load_state_dict(ck['state_dict'], strict=True)
    tx = build_transforms('test', in_channels=cfg['in_channels'], mean=ck['norm_mean'], std=ck['norm_std'])
    return net.eval(), tx


def training_cdf():
    curves = []
    for path in partition('train').paths:
        with Image.open(ROOT / path) as im:
            a = np.array(im.convert('L').resize((224, 224), Image.Resampling.BILINEAR))
        x = a[a > 10]
        if x.size > 1:
            curves.append(np.cumsum(np.bincount(x, minlength=256)) / len(x))
    return np.mean(curves, axis=0)


def preprocess(image, method, cdf=None):
    if method == 'baseline':
        return image
    if method == 'zscore':
        return normalize_foreground(image)
    if method == 'tta':
        return image.flip(-1)
    a = np.rint(image.numpy()[0] * 255).clip(0, 255).astype(np.uint8)
    mask = a > 10
    x = a[mask].astype(float)
    if x.size < 2 or x.std() < 1e-6:
        return image
    b = a.astype(float)
    if method == 'percentile':
        lo, hi = np.percentile(x, [1, 99])
        if hi <= lo:
            return image
        b[mask] = 255 * (x - lo) / (hi - lo)
    elif method == 'histogram':
        q = np.cumsum(np.bincount(a[mask], minlength=256)) / x.size
        b[mask] = np.searchsorted(cdf, q[a[mask]])
    elif method == 'clahe':
        b[mask] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(a)[mask]
    else:
        raise ValueError(method)
    return torch.from_numpy(b.clip(0, 255).astype('float32') / 255).unsqueeze(0)


def perturb(data, kind, value, key):
    im = Image.open(io.BytesIO(data)).convert('L')
    if kind == 'noise':
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
        noisy = np.asarray(im) + rng.normal(size=im.size[::-1]) * value
        im = Image.fromarray(noisy.clip(0, 255).round().astype('uint8'))
    elif kind == 'brightness':
        im = ImageEnhance.Brightness(im).enhance(value)
    elif kind == 'contrast':
        im = ImageEnhance.Contrast(im).enhance(value)
    elif kind == 'blur':
        im = im.filter(ImageFilter.GaussianBlur(value))
    elif kind == 'rotation':
        im = im.rotate(value, resample=Image.Resampling.BILINEAR)
    elif kind != 'jpeg':
        raise ValueError(kind)
    buf = io.BytesIO()
    if kind == 'jpeg':
        im.save(buf, 'JPEG', quality=value)
    else:
        im.save(buf, 'PNG')
    return decode(buf.getvalue())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.manifest:
        cases = pd.read_csv(args.manifest, dtype=str)
        paths = [args.manifest.parent / p for p in cases.path]
        ids, labels = list(cases.id), list(cases.label)
    else:
        test = partition('test')
        paths = [ROOT / p for p in test.paths]
        ids, labels = test.image_ids, test.labels
    if not ids or len(set(ids)) != len(ids) or not set(labels) <= set(LABELS):
        raise ValueError('Expected unique IDs and supported labels')
    data = [p.read_bytes() for p in paths]
    images = [decode(x) for x in data]
    y = np.array(labels)
    cdf = training_cdf() if args.suite == 'methods' else None
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'seed', 'condition', 'n', 'correct', 'accuracy', 'macro_f1', 'prediction_flip'])
        for model in args.models:
            net, tx = checkpoint(model, args.seed, args.weights)
            batch = 2 if model == 'medvit_v2' else 8

            def forward(xs):
                return torch.cat([net(torch.stack([tx(x) for x in xs[i:i+batch]]))
                                  for i in range(0, len(xs), batch)])

            baseline = forward(images)
            reference = baseline.argmax(1).numpy()

            def report(tag, scores):
                if not torch.isfinite(scores).all():
                    raise ValueError('Nonfinite scores')
                indices = scores.argmax(1).numpy()
                p = np.array(LABELS)[indices]
                writer.writerow([model, args.seed, tag, len(y), (p == y).sum(), (p == y).mean(),
                                 f1_score(y, p, labels=list(LABELS), average='macro', zero_division=0),
                                 (indices != reference).mean()])
                stream.flush()

            report('baseline', baseline)
            if args.suite == 'stress':
                for kind, values in STRESS.items():
                    for val in values:
                        xs = [perturb(x, kind, val, key) for x, key in zip(data, ids)]
                        report(f'{kind}_{val}', forward(xs))
            else:
                for method in (METHODS[1:] if args.suite == 'methods' else ['zscore']):
                    scores = forward([preprocess(x, method, cdf) for x in images])
                    report(method, (baseline + scores) / 2 if method == 'tta' else scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--weights', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--seed', type=int, choices=[42, 123, 2026], default=42)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--suite', choices=['paired', 'methods', 'stress'], default='paired')
    run(parser.parse_args())
