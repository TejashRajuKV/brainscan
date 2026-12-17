"""Fit the optional seed-42 profile on screened validation slices only.

Run python -m experiments.fit_zscore OUTPUT [VALIDATION_NPZ].
The optional cache must contain ids and raw Z-score logits keyed by model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from backend.inference import MODELS, decode, load
from backend.normalization import REFERENCE, normalize_foreground
from backend.reliability import OutsideProfile, policy, screen_image
from experiments.fit_reliability import calibrate
from experiments.validation_logits import ROOT, partition


@torch.no_grad()
def fit(cache=None):
    base = policy()
    val = partition('val')
    split = ROOT / 'data/manifests/splits_kaggle_unique_clean.csv'
    if hashlib.sha256(split.read_bytes()).hexdigest() != base['split_sha256']:
        raise ValueError('Unexpected validation split')
    if cache is not None and list(cache['ids']) != val.image_ids:
        raise ValueError('Validation ids do not match')
    keep, images = [], []
    for i, path in enumerate(val.paths):
        image = decode((ROOT / path).read_bytes())
        try:
            screen_image(image, base['screen'])
        except OutsideProfile:
            continue
        keep.append(i)
        if cache is None:
            images.append(normalize_foreground(image))
    if len(keep) != base['val_screen_pass']:
        raise ValueError('Unexpected validation screen count')
    y = np.asarray(val.label_ids)[keep]
    config = {k: base[k] for k in ('version', 'checkpoints', 'split_sha256', 'val_size', 'val_screen_pass')}
    config['reference'] = REFERENCE
    members = []
    for name in MODELS:
        if cache is None:
            net, transform, _ = load(name)
            batches = torch.stack([transform(x) for x in images]).split(2 if name == 'medvit_v2' else 8)
            scores = torch.cat([net(batch) for batch in batches]).numpy()
            load.cache_clear()
        else:
            scores = cache[name][keep]
        config[name], probs = calibrate(scores.astype(float), y)
        members.append(probs)
    config['ensemble'], _ = calibrate(np.log(np.mean(members, axis=0).clip(1e-12)), y)
    config['ensemble']['min_agreement'] = base['ensemble']['min_agreement']
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('cache', nargs='?', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = fit(np.load(args.cache) if args.cache else None)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
