"""Collect validation-only logits for local post-training calibration."""
from pathlib import Path
import numpy as np
import torch
from backend.inference import MODELS, load, decode
from src.data.dataset import BrainMRIDataset

ROOT = Path(__file__).resolve().parents[1]


def partition(split):
    return BrainMRIDataset('data/manifests/dataset_manifest.csv',
                           'data/manifests/splits_kaggle_unique_clean.csv', split, cache_dir=None)


@torch.no_grad()
def collect():
    torch.set_num_threads(4)
    val = partition('val')
    images = [decode((ROOT / p).read_bytes()) for p in val.paths]
    logits = {}
    for name in MODELS:
        net, transform, _ = load(name)
        batches = torch.stack([transform(x.clone()) for x in images]).split(2 if name == 'medvit_v2' else 8)
        logits[name] = torch.cat([net(batch) for batch in batches]).numpy()
        print(name, logits[name].shape, flush=True)
    return dict(ids=val.image_ids, **logits)


if __name__ == '__main__':
    np.savez(ROOT / 'reports/validation_logits.npz', **collect())
