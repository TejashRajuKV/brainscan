"""Fit appearance on train only. Set all operating points and temperatures on validation."""
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.covariance import LedoitWolf

from backend.inference import LABELS, MODELS, decode
from backend.reliability import PROFILE, VERSION, distance, features
from experiments.validation_logits import ROOT, partition, collect
from src.models.checkpoints import CHECKSUMS


def extract(data):
    return np.stack([features(decode((ROOT / path).read_bytes())) for path in data.paths])


def calibrate(logits, y):
    def loss(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    fit = minimize_scalar(loss, bounds=(.25, 5), method='bounded')
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError('Calibration failed')
    calibrated = softmax(logits / fit.x, axis=1)
    cutoff = max(.60, float(np.quantile(calibrated.max(1), .10)))
    return dict(temperature=float(fit.x), threshold=cutoff), calibrated


def main():
    train, val = partition('train'), partition('val')
    assert (len(train), len(val)) == (2035, 407)
    assert set(train.image_ids).isdisjoint(val.image_ids)
    assert [LABELS[k] for k in val.label_ids] == val.labels
    x = extract(train)
    center, scale = x.mean(0), x.std(0).clip(min=.001)
    precision = LedoitWolf().fit((x - center) / scale).precision_
    screen = dict(center=center.tolist(), scale=scale.tolist(), precision=precision.round(9).tolist())
    d = distance(extract(val), screen)
    screen['cutoff'] = float(np.quantile(d, .975))
    keep = d <= screen['cutoff']
    y = np.array(val.label_ids)[keep]
    split = ROOT/'data/manifests/splits_kaggle_unique_clean.csv'
    config = dict(version=VERSION, checkpoints=CHECKSUMS, train_size=len(train),
                  val_size=len(val), val_screen_pass=int(keep.sum()),
                  split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(), screen=screen)
    logits = np.load(sys.argv[1]) if len(sys.argv) > 1 else collect()
    assert list(logits['ids']) == val.image_ids
    probs = []
    for name in MODELS:
        config[name], p = calibrate(logits[name][keep].astype(float), y)
        probs.append(p)
    config['ensemble'], _ = calibrate(np.log(np.mean(probs, axis=0).clip(1e-12)), y)
    config['ensemble']['min_agreement'] = 5
    PROFILE.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    print({k:v for k,v in config.items() if k not in ('screen','checkpoints')})


if __name__ == '__main__':
    main()
