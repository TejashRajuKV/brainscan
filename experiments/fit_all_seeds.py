"""Fit calibration on screened validation cases after averaging seed probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backend.inference import MODELS, SEEDS, decode, load
from backend.reliability import OutsideProfile, policy, screen_image
from experiments.fit_reliability import calibrate
from experiments.validation_logits import ROOT, partition
from src.models.checkpoints import seed_digests


@torch.inference_mode()
def fit(folder, device):
    import hashlib
    base = policy()
    split = ROOT / 'data/manifests/splits_kaggle_unique_clean.csv'
    if hashlib.sha256(split.read_bytes()).hexdigest() != base['split_sha256']:
        raise ValueError('Unexpected split')
    val = partition('val')
    xs, ys = [], []
    for path, label in zip(val.paths, val.label_ids):
        x = decode((ROOT / path).read_bytes())
        try:
            screen_image(x, base['screen'])
        except OutsideProfile:
            continue
        xs.append(x)
        ys.append(label)
    if len(xs) != base['val_screen_pass']:
        raise ValueError('Validation screening mismatch')
    config = dict(seeds=SEEDS, checkpoints=seed_digests(), split_sha256=base['split_sha256'],
                  val_screen_pass=len(xs), version=base['version'])
    members = []
    for name in MODELS:
        probs = []
        for seed in SEEDS:
            net, tx, _ = load(name, seed)
            net.to(device)
            batches = torch.stack([tx(x) for x in xs]).split(2 if name == 'medvit_v2' else 8)
            scores = torch.cat([net(batch.to(device)).cpu() for batch in batches])
            if scores.shape != (len(xs), 4) or not torch.isfinite(scores).all():
                raise ValueError('Invalid logits')
            probs.append(scores.double().softmax(1).numpy())
            np.save(folder / f'{name}_{seed}.npy', scores.numpy())
            load.cache_clear()
            del net
            print(name, seed, len(xs), flush=True)
        logits = np.log(np.mean(probs, axis=0).clip(1e-12))
        config[name], p = calibrate(logits, np.array(ys))
        members.append(p)
    config['ensemble'], _ = calibrate(np.log(np.mean(members, axis=0).clip(1e-12)), np.array(ys))
    config['ensemble']['min_agreement'] = base['ensemble']['min_agreement']
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    profile = fit(args.folder, args.device)
    with (args.folder / 'reliability_all_seeds.json').open('x') as out:
        json.dump(profile, out, indent=2, allow_nan=False)
        out.write('\n')
