#!/usr/bin/env python3
"""The transformers arm of the offload ablation: k of 28 layers mapped to the CPU.

  python hf_offload.py --cpu-layers 7 --out results/raw/hf-k7.json

transformers hands the device map to accelerate, and accelerate 1.16.0 copies a CPU-mapped
layer's weights to the GPU before each forward pass (big_modeling.py, lines 396 to 401). So
the CPU computes nothing here, and the extra time per step is the PCIe link moving k layers.
That is the contrast the chapter prints beside llama.cpp, where the CPU computes its layers.

Timing: the mini-session prompt, greedy, 180 new tokens with the end-of-sequence token
ignored. Prefill is a 1-token generate; the decode step is (180-token time - prefill time)
/ 179. Median of 5 after 1 warm-up.
"""
import argparse
import json
import statistics
import sys
import time
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def device_map(k):
    """Layers 0 .. k-1 on the CPU, everything else on GPU 0, the same layers llama.cpp puts
    on the CPU at -ngl 29-k."""
    dm = {"model.embed_tokens": 0, "model.norm": 0, "model.rotary_emb": 0, "lm_head": 0}
    for i in range(common.N_LAYERS):
        dm[f"model.layers.{i}"] = "cpu" if i < k else 0
    return dm


def timed_generate(model, ids, new_tokens):
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-layers", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"ok": False, "cpu_layers": a.cpu_layers, "device_map": device_map(a.cpu_layers)}
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(common.MODEL)
        model = AutoModelForCausalLM.from_pretrained(common.MODEL, dtype=torch.bfloat16,
                                                     device_map=res["device_map"])
        model.generation_config.eos_token_id = None      # decode all 180 tokens every run
        model.generation_config.pad_token_id = tok.pad_token_id or tok.eos_token_id
        # greedy with no repetition penalty, the setting vLLM's --generation-config vllm runs
        # (Qwen's generation_config.json sets 1.05 and sampling fields that greedy ignores)
        gc = model.generation_config
        gc.repetition_penalty, gc.temperature, gc.top_p, gc.top_k = 1.0, None, None, None
        ids = tok(common.mini_prompt_text(), return_tensors="pt").input_ids.to("cuda:0")
        res["prompt_tokens"] = int(ids.shape[1])
        n = common.COMPLETION_TOKENS
        timed_generate(model, ids, n)                     # warm-up
        pre, full = [], []
        for _ in range(common.RUNS):
            pre.append(timed_generate(model, ids, 1))
            full.append(timed_generate(model, ids, n))
        steps = [(f - p) * 1000 / (n - 1) for p, f in zip(pre, full)]
        res.update({"prefill_s_per_run": pre, "full_s_per_run": full,
                    "decode_step_ms_per_run": [round(s, 3) for s in steps],
                    "decode_step_ms": round(statistics.median(steps), 2),
                    "decode_step_spread_ms": round(max(steps) - min(steps), 2),
                    "prefill_s": round(statistics.median(pre), 4),
                    "attn_implementation": getattr(model.config, "_attn_implementation", None),
                    "ok": True})
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
