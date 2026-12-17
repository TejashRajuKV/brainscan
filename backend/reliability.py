"""Post-training policy for the seed-42 release. Fitting lives in experiments/."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from src.models.checkpoints import CHECKSUMS, SEEDS, seed_digests
from backend.normalization import REFERENCE

PROFILE = Path(__file__).resolve().parents[1] / 'configs/reliability_s42.json'
ZSCORE_PROFILE = PROFILE.with_name('reliability_s42_zscore.json')
VERSION = 1


def features(image):
    """Spatial intensity, texture, framing and symmetry of the 224px grayscale input."""
    x = image.numpy()[0].astype(float)
    patches = x.reshape(7, 32, 7, 32)
    border = np.concatenate((x[:12].ravel(), x[-12:].ravel(), x[:, :12].ravel(), x[:, -12:].ravel()))
    gradients = np.hypot(*np.gradient(x))
    return np.r_[patches.mean((1, 3)).ravel(), patches.std((1, 3)).ravel(),
                 np.quantile(x, [.05, .25, .50, .75, .95, .99]),
                 (x < .04).mean(), (x > .95).mean(), border.mean(), border.std(),
                 np.abs(x - x[:, ::-1]).mean(), np.abs(x - x[::-1]).mean(),
                 gradients.mean(), gradients.std(), (gradients > .10).mean()]


def distance(values, screen):
    z = (values - np.asarray(screen['center'])) / screen['scale']
    return np.einsum('...i,ij,...j->...', z, np.asarray(screen['precision']), z)


@lru_cache(maxsize=1)
def policy():
    profile = json.loads(PROFILE.read_text())
    if profile['version'] != VERSION or profile['checkpoints'] != CHECKSUMS:
        raise RuntimeError('Release weights and calibration profile do not match')
    return profile


@lru_cache(maxsize=1)
def zscore_policy():
    profile = json.loads(ZSCORE_PROFILE.read_text())
    base = policy()
    for key in ('version', 'checkpoints', 'split_sha256', 'val_screen_pass'):
        if profile[key] != base[key]:
            raise RuntimeError('Mismatched Z-score calibration profile')
    if tuple(profile['reference']) != REFERENCE:
        raise RuntimeError('Mismatched Z-score intensity reference')
    return profile


@lru_cache(maxsize=1)
def all_seed_policy():
    profile = json.loads(PROFILE.with_name('reliability_all_seeds.json').read_text())
    base = policy()
    if (tuple(profile['seeds']) != SEEDS or profile['checkpoints'] != seed_digests()
            or any(profile[key] != base[key] for key in ('version', 'split_sha256', 'val_screen_pass'))
            or any(profile['checkpoints'].get(k) != v for k, v in CHECKSUMS.items())):
        raise RuntimeError('Study weights and calibration profile do not match')
    return profile


class OutsideProfile(ValueError):
    """Input was rejected before any classifier was called."""


def screen_image(image, screen):
    d = float(distance(features(image), screen))
    if not np.isfinite(d) or d > screen['cutoff']:
        raise OutsideProfile('Image outside the training scan profile. No prediction was made. '
                             'Try an unannotated, single brain MRI slice.')


def decision(logits, calibration, labels, *, agreement=None):
    probs = torch.softmax(logits.detach().double() / calibration['temperature'], dim=0)
    if not torch.isfinite(probs).all():
        raise RuntimeError('Nonfinite prediction')
    confidence, winner = probs.max(0)
    reason = None
    if agreement is not None and agreement < calibration['min_agreement']:
        reason = 'model_disagreement'
    elif confidence.item() < calibration['threshold']:
        reason = 'low_confidence'
    return dict(label=None if reason else labels[int(winner)],
                probabilities=None if reason else dict(zip(labels, probs.tolist())),
                confidence=confidence.item(), threshold=calibration['threshold'],
                abstained=bool(reason), reason=reason, calibrated=True), probs
