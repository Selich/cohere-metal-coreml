"""Check padded encoder parity, Core ML predictions, and anticipated device placement."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile as sf
import torch
from coremltools.models.compute_plan import MLComputePlan

from export_coreml import Conformer
from reference import Weights, encoder, mel


def error(ref: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    a, b = ref.astype(np.float64).ravel(), actual.astype(np.float64).ravel()
    return {
        "max_abs": float(np.abs(a - b).max()),
        "relative_rmse": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--units", choices=["ane", "gpu", "all", "cpu"], default="ane")
    args = parser.parse_args()
    units = {
        "ane": ct.ComputeUnit.CPU_AND_NE,
        "gpu": ct.ComputeUnit.CPU_AND_GPU,
        "all": ct.ComputeUnit.ALL,
        "cpu": ct.ComputeUnit.CPU_ONLY,
    }[args.units]
    bucket = int(args.package.stem.split("-")[-1])
    if args.package.suffix == ".mlpackage":
        compiled = args.package.with_suffix(".mlmodelc")
        if not compiled.exists():
            ct.models.utils.compile_model(str(args.package), str(compiled))
    else:
        compiled = args.package
    plan = MLComputePlan.load_from_path(str(compiled), units)
    counts, costs = Counter(), defaultdict(float)
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        device = type(usage.preferred_compute_device).__name__
        counts[device] += 1
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        if cost is not None:
            costs[device] += cost.weight
    print(
        json.dumps(
            {
                "preferred_operation_counts": dict(counts),
                "estimated_cost_weights": dict(costs),
            }
        ),
        flush=True,
    )

    samples, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or samples.ndim != 1:
        raise ValueError("expected 16 kHz mono audio")
    torch.set_num_threads(4)
    w = Weights(args.weights)
    with torch.inference_mode():
        record: dict = {}
        ref = encoder(w, mel(w, samples), record).numpy()
        sub = record["sub"]
        frames, dim = sub.shape
        if not 0 < frames <= bucket:
            raise ValueError("audio does not fit selected bucket")
        features = torch.zeros(1, bucket, dim)
        features[0, :frames] = sub
        mask = torch.zeros(1, 1, 1, bucket)
        mask[..., :frames] = 1
        exact = (
            Conformer(w, frames)
            .eval()(sub[None], torch.ones(1, 1, 1, frames))[0]
            .numpy()
        )
        padded = Conformer(w, bucket).eval()(features, mask)[0, :frames].numpy()
    model = ct.models.CompiledMLModel(str(compiled), compute_units=units)
    result = model.predict(
        {"features": features.numpy(), "mask": mask.numpy().astype(np.float16)}
    )["encoded"][0, :frames]
    report = {
        "frames": frames,
        "bucket": bucket,
        "units": args.units,
        "padded_vs_exact": error(exact, padded),
        "exact_vs_reference": error(ref, exact),
        "coreml_vs_reference": error(ref, result),
        "finite": bool(np.isfinite(result).all()),
    }
    print(json.dumps(report, indent=2), flush=True)
    if (
        not report["finite"]
        or report["padded_vs_exact"]["relative_rmse"] > 0.002
        or report["exact_vs_reference"]["relative_rmse"] > 0.002
        or report["coreml_vs_reference"]["relative_rmse"] > 0.05
    ):
        raise SystemExit("encoder parity check failed")


if __name__ == "__main__":
    main()
