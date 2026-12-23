#!/usr/bin/env python3
"""Time the tokenizer and the block hashing on this host, with the engine's own code.

  python host_stages.py turns.json          prints one JSON object

run.py starts it as its own process, pinned with taskset, after the servers have stopped:
the pin ends with the process, and nothing else is using the processors. `turns.json` holds
{name: [{"text": ..., "ids": [...]}, ...]}, one entry a repeat. The hashing is vLLM 0.30.0's hash_block_tokens with
sha256 over 16-token blocks (vllm/v1/core/kv_cache_utils.py, vllm/utils/hashing.py); the
Rust tokenizer is fastokens 0.3.7, which VLLM_USE_FASTOKENS=1 turns on.
"""
import json
import sys
import time

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def timed(fn, turns):
    """Seconds for each turn, each its own text. The first is kept apart: fastokens remembers
    text it has split before, so a repeat of one text would read far too fast, while a turn
    that grows a session it has seen is the case a server meets."""
    out = []
    for t in turns:
        t0 = time.perf_counter()
        fn(t)
        out.append(round(time.perf_counter() - t0, 5))
    return {"first": out[0], "seconds": out[1:]}


def attempt(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  one missing library must not hide the others
        return {"error": repr(e)}


def main(path):
    turns = json.load(open(path, encoding="utf-8"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    def rust():
        from fastokens import Tokenizer
        out = {}
        for name, ts in turns.items():
            fast = Tokenizer.from_model(MODEL)
            out[name] = timed(lambda t: fast.encode(t["text"]), ts)
            out[name]["same_ids"] = ids_of(fast.encode(ts[-1]["text"])) == ts[-1]["ids"]
        return out

    def hashing():
        from vllm.utils.hashing import sha256
        from vllm.v1.core import kv_cache_utils as kv
        kv.init_none_hash(sha256)

        def chain(t):
            parent = None
            for i in range(0, len(t["ids"]) - 15, 16):
                parent = kv.hash_block_tokens(sha256, parent, t["ids"][i:i + 16])
        return {name: timed(chain, ts) for name, ts in turns.items()}

    def slow():
        return {name: timed(lambda t: tok.encode(t["text"], add_special_tokens=False), ts)
                for name, ts in turns.items()}

    print(json.dumps({"characters": {n: len(ts[-1]["text"]) for n, ts in turns.items()},
                      "tokenizer": attempt(slow), "rust_tokenizer": attempt(rust),
                      "hashing": attempt(hashing)}))


def ids_of(encoded):
    return list(getattr(encoded, "ids", encoded))


if __name__ == "__main__":
    main(sys.argv[1])
