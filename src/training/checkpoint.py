"""Atomic training snapshots and random state restoration."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path: Path, payload: dict) -> None:
    pending = path.with_suffix(".pt.tmp")
    with pending.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def capture_random_state(device: torch.device) -> dict:
    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": [algorithm, keys.tolist(), position, has_gaussian, cached_gaussian],
        "torch": torch.get_rng_state(),
    }
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_random_state(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
