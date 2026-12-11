"""Export a frozen checkpoint and compare PyTorch and ONNX Runtime CPU latency."""

import argparse
import inspect
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.evaluation.study import load_study_checkpoint
from src.utils.io import ensure_dir, sha256_file, write_json


def latency(operation, samples, warmup, repeats):
    for index in range(warmup):
        operation(samples[index % len(samples)])
    durations = []
    for index in range(repeats):
        sample = samples[index % len(samples)]
        start = perf_counter_ns()
        operation(sample)
        durations.append((perf_counter_ns() - start) / 1_000_000)
    return {"median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95))}


@torch.inference_mode()
def run(checkpoint: Path, cache: Path, output: Path, threads: int, warmup: int, repeats: int):
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(threads)
    study = load_study_checkpoint(checkpoint, torch.device("cpu"), cache_dir=cache)
    state = study.metadata
    model_id = state["config"]["model"]["name"]
    stem = f"{state['dataset']}_{model_id}_s{state['seed']}_f{state['fold']}"
    directory = ensure_dir(output / "onnx")
    path = directory / f"{stem}.onnx"
    pending = directory / f".{stem}.pending.onnx"
    indices = np.linspace(0, len(study.test) - 1, min(16, len(study.test)), dtype=int)
    samples = [study.normalize(study.test[int(index)][0])[None].contiguous() for index in indices]
    export_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        study.model, samples[0], str(pending), opset_version=17, input_names=["normalized_slice"],
        output_names=["logits"], dynamic_axes={"normalized_slice": {0: "batch"}, "logits": {0: "batch"}},
        **export_options,
    )
    onnx.checker.check_model(str(pending))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(pending), sess_options=options, providers=["CPUExecutionProvider"])

    def runtime(image):
        return session.run(["logits"], {"normalized_slice": image})[0]

    inputs = [sample.numpy() for sample in samples]
    batch = torch.cat(samples)
    expected, actual = study.model(batch).numpy(), runtime(batch.numpy())
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    np.testing.assert_allclose(runtime(inputs[0]), study.model(samples[0]).numpy(), rtol=1e-4, atol=1e-5)
    pytorch = latency(study.model, samples, warmup, repeats)
    runtime_result = latency(runtime, inputs, warmup, repeats)
    del session
    pending.replace(path)
    result = {
        "dataset": state["dataset"], "model": model_id, "fold": state["fold"], "seed": state["seed"],
        "checkpoint_sha256": sha256_file(checkpoint), "split_sha256": state["split_sha256"],
        "onnx_sha256": sha256_file(path), "onnx_size_bytes": path.stat().st_size, "opset": 17,
        "input": "preprocessed and normalized float32 NCHW", "output": "logits",
        "normalization": {"mean": state["norm_mean"], "std": state["norm_std"], "input_shape": list(samples[0].shape)},
        "class_names": state["class_names"], "platform": platform.platform(), "processor": platform.processor(),
        "torch": str(torch.__version__), "onnxruntime": ort.__version__, "threads": threads,
        "batch_size_for_latency": 1, "warmup": warmup, "repeats": repeats,
        "parity_slices": len(samples), "max_absolute_logit_difference": float(np.abs(actual - expected).max()),
        "pytorch_cpu": pytorch, "onnxruntime_cpu": runtime_result,
    }
    write_json(result, ensure_dir(output / "tables") / f"onnx_{stem}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=60)
    args = parser.parse_args()
    if min(args.threads, args.warmup, args.repeats) < 1:
        parser.error("Threads, warmup and repeats must all be positive.")
    print(run(args.checkpoint, args.cache_dir, args.output, args.threads, args.warmup, args.repeats))
