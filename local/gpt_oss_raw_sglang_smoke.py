"""GPU smoke test for GPT-OSS raw expert weight conversion.

This script is intentionally kept under local/ so it does not become part of
the PR. Run it on a GPU machine with SGLang installed and a local GPT-OSS HF
checkpoint. It rebuilds one layer of expert tensors through slime's raw
converter, sends them to SGLang via update_weights_from_tensor, and verifies a
deterministic prompt is unchanged by the no-op update.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import torch
from safetensors import safe_open


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Local GPT-OSS HuggingFace checkpoint path")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--mem-fraction-static", type=float, default=0.75)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prompt", default="The capital of France is")
    return parser.parse_args()


def find_tensor(model_path: Path, names: list[str]) -> tuple[str, torch.Tensor]:
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors files found under {model_path}")

    wanted = set(names)
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for name in names:
                if name in wanted and name in keys:
                    return name, handle.get_tensor(name)

    raise KeyError(f"Could not find any of {names} in {model_path}")


def deinterleave_gate_up(param: torch.Tensor) -> torch.Tensor:
    gate = param[0::2]
    up = param[1::2]
    return torch.cat([gate, up], dim=0).contiguous()


def load_converter(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    from slime.backends.megatron_utils.megatron_to_hf.gpt_oss import convert_gpt_oss_to_hf

    return convert_gpt_oss_to_hf


def convert_all_experts(
    convert_to_hf, args, layer: int, stem: str, experts: torch.Tensor
) -> list[tuple[str, torch.Tensor]]:
    converted: list[tuple[str, torch.Tensor]] = []
    for expert_idx in range(experts.shape[0]):
        name = f"module.module.decoder.layers.{layer}.mlp.experts.{stem}{expert_idx}"
        converted.extend(convert_to_hf(args, name, experts[expert_idx].contiguous()))
    if len(converted) != 1:
        raise AssertionError(f"Expected one fused tensor for {stem}, got {len(converted)}")
    return converted


def build_noop_update_tensors(model_path: Path, repo_root: Path, layer: int) -> list[tuple[str, torch.Tensor]]:
    convert_to_hf = load_converter(repo_root)

    gate_up_name, gate_up = find_tensor(
        model_path,
        [
            f"model.layers.{layer}.mlp.experts.gate_up_proj",
            f"model.layers.{layer}.mlp.experts.gate_up_proj.weight",
            f"block.{layer}.mlp.experts.gate_up_proj",
            f"block.{layer}.mlp.gate_up_proj",
        ],
    )
    down_name, down = find_tensor(
        model_path,
        [
            f"model.layers.{layer}.mlp.experts.down_proj",
            f"model.layers.{layer}.mlp.experts.down_proj.weight",
            f"block.{layer}.mlp.experts.down_proj",
            f"block.{layer}.mlp.down_proj",
        ],
    )
    gate_up_bias_name, gate_up_bias = find_tensor(
        model_path,
        [
            f"model.layers.{layer}.mlp.experts.gate_up_proj_bias",
            f"model.layers.{layer}.mlp.experts.gate_up_proj_bias.weight",
            f"block.{layer}.mlp.experts.gate_up_proj_bias",
            f"block.{layer}.mlp.gate_up_proj_bias",
        ],
    )
    down_bias_name, down_bias = find_tensor(
        model_path,
        [
            f"model.layers.{layer}.mlp.experts.down_proj_bias",
            f"model.layers.{layer}.mlp.experts.down_proj_bias.weight",
            f"block.{layer}.mlp.experts.down_proj_bias",
            f"block.{layer}.mlp.down_proj_bias",
        ],
    )

    num_experts = gate_up.shape[0]
    hidden_size = gate_up.shape[1]
    megatron_args = types.SimpleNamespace(
        hidden_size=hidden_size,
        kv_channels=None,
        num_attention_heads=1,
        num_query_groups=1,
        num_experts=num_experts,
    )

    megatron_fc1 = torch.stack([deinterleave_gate_up(gate_up[i].transpose(0, 1)) for i in range(num_experts)], dim=0)
    megatron_fc2 = down.transpose(1, 2).contiguous()
    megatron_fc1_bias = torch.stack([deinterleave_gate_up(gate_up_bias[i]) for i in range(num_experts)], dim=0)
    megatron_fc2_bias = down_bias.contiguous()

    converted = []
    converted += convert_all_experts(convert_to_hf, megatron_args, layer, "linear_fc1.weight", megatron_fc1)
    converted += convert_all_experts(convert_to_hf, megatron_args, layer, "linear_fc2.weight", megatron_fc2)
    converted += convert_all_experts(convert_to_hf, megatron_args, layer, "linear_fc1.bias", megatron_fc1_bias)
    converted += convert_all_experts(convert_to_hf, megatron_args, layer, "linear_fc2.bias", megatron_fc2_bias)

    expected = {
        f"model.layers.{layer}.mlp.experts.gate_up_proj": gate_up,
        f"model.layers.{layer}.mlp.experts.down_proj": down,
        f"model.layers.{layer}.mlp.experts.gate_up_proj_bias": gate_up_bias,
        f"model.layers.{layer}.mlp.experts.down_proj_bias": down_bias,
    }
    for name, tensor in converted:
        if name not in expected:
            raise AssertionError(f"Unexpected converted tensor name: {name}")
        if not torch.equal(tensor.cpu(), expected[name].cpu()):
            raise AssertionError(
                f"Converted tensor {name} does not match source checkpoint tensor. "
                f"Source names: {gate_up_name}, {down_name}, {gate_up_bias_name}, {down_bias_name}"
            )

    return [(name, tensor.cuda(non_blocking=True)) for name, tensor in converted]


def response_text(response) -> str:
    if isinstance(response, dict):
        return response.get("text") or response.get("output_text") or str(response)
    if isinstance(response, list) and response:
        return response_text(response[0])
    return str(response)


def main():
    args = parse_args()
    model_path = Path(args.model_path).resolve()
    repo_root = Path(args.repo_root).resolve()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run this on a GPU machine.")

    import sglang as sgl

    update_tensors = build_noop_update_tensors(model_path, repo_root, args.layer)
    print("Prepared update tensors:")
    for name, tensor in update_tensors:
        print(f"  {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}")

    engine = sgl.Engine(
        model_path=str(model_path),
        tp_size=args.tp_size,
        dtype=args.dtype,
        mem_fraction_static=args.mem_fraction_static,
        trust_remote_code=True,
    )
    try:
        sampling_params = {"temperature": 0, "max_new_tokens": args.max_new_tokens}
        before = response_text(engine.generate(args.prompt, sampling_params=sampling_params))
        print(f"Before update: {before!r}")

        result = engine.update_weights_from_tensor(update_tensors, flush_cache=True)
        print(f"Update result: {result}")

        after = response_text(engine.generate(args.prompt, sampling_params=sampling_params))
        print(f"After update:  {after!r}")

        if before != after:
            raise AssertionError("No-op raw expert update changed deterministic generation output")

        print("GPT-OSS raw SGLang smoke passed.")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
