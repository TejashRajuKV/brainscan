"""Replay saved probabilities on the frozen test split using the website policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from backend.inference import MODELS, LABELS, SEEDS, combine, decode
from backend.reliability import all_seed_policy, decision, OutsideProfile, policy, screen_image
from experiments.validation_logits import ROOT, partition


def evaluate(study):
    test = partition('test')
    y = np.array(test.label_ids)
    profile = all_seed_policy()
    pooled = {}
    for name in MODELS:
        scores = []
        for seed in SEEDS:
            root = ROOT if seed == 42 else study / ('medvit_outputs' if name == 'medvit_v2' else 'benchmark_outputs')
            path = root / 'results/predictions' / f'kaggle_{name}_unique_clean_s{seed}_f0.csv'
            frame = pd.read_csv(path).set_index('image_id')
            if not frame.index.is_unique or set(frame.index) != set(test.image_ids):
                raise ValueError(f'Unexpected split in {path.name}')
            frame = frame.loc[test.image_ids]
            p = frame[['prob_' + label for label in LABELS]].to_numpy()
            if not (np.array_equal(frame.true, y) and np.allclose(p.sum(1), 1) and (p >= 0).all()
                    and np.array_equal(p.argmax(1), frame.pred)):
                raise ValueError(f'Invalid scores in {path.name}')
            scores.append(p)
        pooled[name] = torch.tensor(np.mean(scores, axis=0)).clamp_min(1e-12).log()
    rows = []
    for i, path in enumerate(test.paths):
        try:
            screen_image(decode((ROOT / path).read_bytes()), policy()['screen'])
            passed = True
        except OutsideProfile:
            passed = False
        members = []
        for name in (*MODELS, 'ensemble'):
            if name == 'ensemble':
                result = combine(members, all_seeds=True)
                pred = int(torch.stack(members).mean(0).argmax())
            else:
                result, probs = decision(pooled[name][i], profile[name], LABELS)
                pred = int(probs.argmax())
                members.append(probs)
            rows.append(dict(model=name, truth=int(y[i]), pred=pred,
                             shown=passed and not result['abstained'], correct=pred == y[i]))
    report = {}
    for model, data in pd.DataFrame(rows).groupby('model'):
        report[model] = dict(n=len(data), correct=int(data.correct.sum()), accuracy=float(data.correct.mean()),
                             f1=float(f1_score(data.truth, data.pred, average='macro')),
                             shown=int(data.shown.sum()), shown_correct=int((data.shown & data.correct).sum()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--study', type=Path, default=ROOT / 'kaggle_runs/study_123_2026')
    args = parser.parse_args()
    result = evaluate(args.study)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
