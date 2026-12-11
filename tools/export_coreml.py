"""Export the Conformer encoder using the same folded weights as Metal.

Input: padded subsampler output [1, S, D], valid-frame mask [1, 1, 1, S].
Output: [1, S, D] (FP16), with padded rows excluded from attention and convolution.
One package per static sequence bucket. The Metal frontend and decoder are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reference import DIR, Weights


def stable_rms(
    x: torch.Tensor, weight: torch.Tensor, eps: float, axis: int
) -> torch.Tensor:
    # Rescale before squaring: the encoder's residual stream can exceed 256,
    # which would overflow the square in FP16. Tiny epsilon alone underflows.
    scale = x.abs().amax(dim=axis, keepdim=True).clamp_min(0.001)
    z = x / scale
    denominator = (
        z.square().mean(dim=axis, keepdim=True) + (eps**0.5 / scale).square()
    ).sqrt()
    return z / denominator.clamp_min(0.0001) * weight


class Block(nn.Module):
    def __init__(self, w: Weights, i: int, frames: int) -> None:
        super().__init__()
        c = w.config["encoder"]
        self.d, self.heads, self.eps = c["dim"], c["heads"], c["eps"]
        self.hd = self.d // self.heads
        self.frames = frames
        prefix = f"enc.{i}."

        def projection(name: str, bias: bool = True) -> nn.Conv2d:
            weight = w[prefix + name + ".w"]
            conv = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias)
            conv.weight = nn.Parameter(weight[:, :, None, None], requires_grad=False)
            if bias:
                conv.bias = nn.Parameter(w[prefix + name + ".b"], requires_grad=False)
            return conv

        self.ff1_gu, self.ff1_down = projection("ff1.gu"), projection("ff1.down")
        self.ff2_gu, self.ff2_down = projection("ff2.gu"), projection("ff2.down")
        self.qkv, self.attn_o = projection("attn.qkv", False), projection("attn.o")
        self.pw1, self.pw2 = projection("conv.pw1"), projection("conv.pw2")
        dw = w[prefix + "conv.dw.w"]
        self.dw = nn.Conv2d(
            self.d,
            self.d,
            (1, dw.shape[1]),
            padding=(0, dw.shape[1] // 2),
            groups=self.d,
        )
        self.dw.weight = nn.Parameter(dw[:, None, None, :], requires_grad=False)
        self.dw.bias = nn.Parameter(w[prefix + "conv.dw.b"], requires_grad=False)
        for name in (
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ):
            self.register_buffer(name, w[prefix + name].reshape(1, self.d, 1, 1))
        self.register_buffer("qn", w[prefix + "attn.qn"].reshape(1, 1, self.hd, 1))
        self.register_buffer("kn", w[prefix + "attn.kn"].reshape(1, 1, self.hd, 1))
        inv = 1 / (
            c["rope_theta"]
            ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)
        )
        phase = inv[:, None] * torch.arange(frames, dtype=torch.float32)[None, :]
        phase = torch.cat((phase, phase), dim=0)[None, None]
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, 2)
        return x * self.cos + torch.cat((-b, a), dim=2) * self.sin

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        g, u = self.ff1_gu(stable_rms(x, self.norm_feed_forward1, self.eps, 1)).chunk(
            2, 1
        )
        x = x + 0.5 * self.ff1_down(F.silu(g) * u)
        q, k, v = self.qkv(stable_rms(x, self.norm_self_att, self.eps, 1)).chunk(3, 1)
        q, k, v = (a.reshape(1, self.heads, self.hd, self.frames) for a in (q, k, v))
        q = self.rotate(stable_rms(q, self.qn, self.eps, 2))
        k = self.rotate(stable_rms(k, self.kn, self.eps, 2))
        scores = q.transpose(2, 3) @ k * (self.hd**-0.5)
        attn = torch.softmax(scores + bias, dim=-1) @ v.transpose(2, 3)
        x = x + self.attn_o(attn.transpose(2, 3).reshape(1, self.d, 1, self.frames))
        a, b = self.pw1(stable_rms(x, self.norm_conv, self.eps, 1)).chunk(2, 1)
        # Mask before temporal convolution: padded frames must behave like zero padding.
        x = x + self.pw2(F.silu(self.dw(a * torch.sigmoid(b) * mask)))
        g, u = self.ff2_gu(stable_rms(x, self.norm_feed_forward2, self.eps, 1)).chunk(
            2, 1
        )
        return (x + 0.5 * self.ff2_down(F.silu(g) * u)) * mask


class Conformer(nn.Module):
    def __init__(self, weights: Weights, frames: int) -> None:
        super().__init__()
        c = weights.config["encoder"]
        self.eps = c["eps"]
        self.blocks = nn.ModuleList(
            Block(weights, i, frames) for i in range(c["layers"])
        )
        self.register_buffer("norm", weights["enc.out_norm"].reshape(1, c["dim"], 1, 1))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = features.transpose(1, 2).unsqueeze(2) * mask
        bias = (1 - mask) * -10000
        for block in self.blocks:
            x = block(x, mask, bias)
        return (stable_rms(x, self.norm, self.eps, 1) * mask).squeeze(2).transpose(1, 2)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--buckets", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--precision", choices=["fp16", "mixed"], default="fp16")
    parser.add_argument(
        "--palettize-bits",
        type=int,
        choices=[6, 8],
        help="experimental weight-only Core ML palettization (FP16 compute)",
    )
    parser.add_argument(
        "--compile", action="store_true", help="also save reusable .mlmodelc bundles"
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="permit unqualified buckets or mixed precision",
    )
    args = parser.parse_args()
    if any(not 1 <= n <= 448 for n in args.buckets):
        parser.error("buckets must be in 1...448")
    if not args.experimental and (
        args.precision != "fp16" or not set(args.buckets) <= {64, 128}
    ):
        parser.error("unqualified buckets or precision require --experimental")
    if args.palettize_bits and (not args.experimental or args.precision != "fp16"):
        parser.error("palettization requires --experimental and FP16 compute")
    buckets = sorted(set(args.buckets))
    for frames in buckets:
        package = args.out / f"encoder-{frames}.mlpackage"
        if package.exists() or package.with_suffix(".mlmodelc").exists():
            parser.error(
                f"{package} or compiled bundle already exists; choose a fresh output directory"
            )
    import coremltools as ct

    torch.set_num_threads(4)
    w = Weights(args.weights)
    dim = w.config["encoder"]["dim"]
    args.out.mkdir(parents=True, exist_ok=True)
    index_hash = file_sha256(args.weights / "index.json")
    weights_hash = file_sha256(args.weights / "weights.bin")
    for frames in buckets:
        package = args.out / f"encoder-{frames}.mlpackage"
        compiled = package.with_suffix(".mlmodelc")
        module = Conformer(w, frames).eval()
        torch.manual_seed(42)
        inputs = (torch.randn(1, frames, dim), torch.ones(1, 1, 1, frames))
        with torch.inference_mode():
            traced = torch.jit.trace(module, inputs, check_trace=False)
        precision = (
            ct.precision.FLOAT16
            if args.precision == "fp16"
            else ct.transform.FP16ComputePrecision(
                op_selector=lambda op: op.op_type in {"conv", "matmul", "linear"}
            )
        )
        model = ct.convert(
            traced,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            inputs=[
                ct.TensorType(name="features", shape=inputs[0].shape, dtype=np.float32),
                ct.TensorType(name="mask", shape=inputs[1].shape, dtype=np.float16),
            ],
            outputs=[ct.TensorType(name="encoded", dtype=np.float16)],
            compute_precision=precision,
            skip_model_load=True,
        )
        if args.palettize_bits:
            # Compress large constant weights of the projections, not small
            # normalization or RoPE constants. Compute precision stays FP16.
            config = ct.optimize.coreml.OpPalettizerConfig(
                mode="kmeans",
                nbits=args.palettize_bits,
                weight_threshold=32768,
                num_kmeans_workers=1,
            )
            model = ct.optimize.coreml.palettize_weights(
                model,
                config=ct.optimize.coreml.OptimizationConfig(
                    op_type_configs={
                        name: config for name in ("conv", "linear", "matmul")
                    }
                ),
            )
        model.user_defined_metadata["weights_index_sha256"] = index_hash
        model.user_defined_metadata["weights_sha256"] = weights_hash
        # The runtime only accepts plain FP16 by default. A compressed package
        # cannot accidentally masquerade as a previously qualified export.
        model.user_defined_metadata["precision"] = (
            f"fp16-palettized-{args.palettize_bits}"
            if args.palettize_bits
            else args.precision
        )
        if args.palettize_bits:
            model.user_defined_metadata["weight_compression"] = (
                f"kmeans-{args.palettize_bits}bit"
            )
        model.user_defined_metadata["source_model"] = w.config["model"]
        model.user_defined_metadata["source_revision"] = w.config.get(
            "revision", "unspecified"
        )
        model.user_defined_metadata["license"] = "Apache-2.0"
        model.user_defined_metadata["modifications"] = (
            "Folded FP16/FP32 weights; Core ML masked Conformer encoder"
            + (
                f"; {args.palettize_bits}-bit weight palettization"
                if args.palettize_bits
                else ""
            )
        )
        model.save(str(package))
        print(f"Saved {package}", flush=True)
        if args.compile:
            ct.models.utils.compile_model(str(package), str(compiled))
            print(f"Compiled {compiled}", flush=True)
        del module, traced, model
    repo = Path(__file__).resolve().parent.parent
    (args.out / "MODEL_LICENSE.txt").write_bytes(
        (repo / "licenses/Apache-2.0.txt").read_bytes()
    )
    (args.out / "MODEL_NOTICE.md").write_bytes((repo / "MODEL_NOTICE.md").read_bytes())


if __name__ == "__main__":
    main()
