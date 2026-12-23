#!/usr/bin/env python3
"""TensorRT-LLM's FP8 checkpoint of Qwen2.5-7B-Instruct, made once with NVIDIA ModelOpt.

  python quantize_fp8.py <yarn copy from run.py prepare> <output folder>

TensorRT-LLM 1.2.1's PyTorch backend loads a pre-quantized ModelOpt checkpoint and does
not quantize at load (docs/source/features/quantization.md at v1.2.1). vLLM and SGLang
quantize the same weights at load, one scale per tensor. This makes the matching
checkpoint: FP8 weights and activations, one scale per tensor (ModelOpt's FP8_DEFAULT_CFG),
calibrated on 32 slices of 512 tokens of the installed tensorrt_llm package's Python
source, since vLLM's source, chapter 6's corpus, is not in this environment.
Run it in TensorRT-LLM's environment, which installs nvidia-modelopt. It needs the card:
the bf16 model is 15.2 GB. Not run on the Mac.
"""
import pathlib
import shutil
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint

SLICES, LENGTH = 32, 512


def calibration_ids(tok):
    import importlib.util
    spec = importlib.util.find_spec("tensorrt_llm")
    root = pathlib.Path(list(spec.submodule_search_locations)[0]) if spec else pathlib.Path(".")
    text = "".join(p.read_text(errors="replace") for p in sorted(root.rglob("*.py"))[:400])
    ids = tok.encode(text, add_special_tokens=False)
    return [ids[i * LENGTH:(i + 1) * LENGTH] for i in range(SLICES)]


def main(src, dst):
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    batches = calibration_ids(tok)

    def forward_loop(m):
        with torch.no_grad():
            for ids in batches:
                m(torch.tensor([ids], device="cuda"))

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    out = pathlib.Path(dst)
    export_hf_checkpoint(model, export_dir=str(out))
    tok.save_pretrained(str(out))
    for name in ("generation_config.json",):
        if (pathlib.Path(src) / name).exists():
            shutil.copy(pathlib.Path(src) / name, out / name)
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
