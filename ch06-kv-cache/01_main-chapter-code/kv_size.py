#!/usr/bin/env python3
"""Size a model's KV cache from its configuration file (chapter 6, section 6.1).

  python3 kv_size.py                              Qwen2.5-7B-Instruct, the book's model (shipped config)
  python3 kv_size.py configs/Qwen2.5-7B-Instruct.json
  python3 kv_size.py Qwen/Qwen3-8B                 any public Hugging Face model id: fetches its config.json
  python3 kv_size.py --fp8 ...                    the same entry with a 1-byte cache (section 6.6)

The cache entry for one token is: keys and values (2), times layers, times KV heads, times
head size, times bytes per number. The script reads `num_key_value_heads`, never
`num_attention_heads`: section 6.2 shows what the other field would cost.
"""
import json
import pathlib
import sys
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT = HERE / "configs" / "Qwen2.5-7B-Instruct.json"
LENGTHS = (1457, 32768, 131072)   # the mini-session's prompt, the model's own limit, the 128k session


def load_config(ref):
    """A path on disk, or a Hugging Face model id whose config.json is fetched and cached."""
    p = pathlib.Path(ref)
    if p.exists():
        return json.load(open(p))
    cached = HERE / "configs" / (ref.replace("/", "__") + ".json")
    if not cached.exists():
        url = f"https://huggingface.co/{ref}/resolve/main/config.json"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                cached.parent.mkdir(exist_ok=True)
                cached.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            sys.exit(f"{ref}: {e.code} from Hugging Face. A gated model needs a login; download its "
                     f"config.json by hand and pass the path instead.")
    return json.load(open(cached))


def head_dim(cfg):
    return cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]


def bytes_per_token(cfg, bytes_per_number=2):
    """The chapter's multiplication, one field at a time."""
    layers = cfg["num_hidden_layers"]
    kv_heads = cfg["num_key_value_heads"]
    return 2 * layers * kv_heads * head_dim(cfg) * bytes_per_number


def main(argv):
    fp8 = "--fp8" in argv
    args = [a for a in argv if a != "--fp8"]
    ref = args[0] if args else str(DEFAULT)
    cfg = load_config(ref)
    width = 1 if fp8 else 2
    per_token = bytes_per_token(cfg, width)
    print(f"{per_token:,} bytes per token in {'fp8' if fp8 else 'bf16'}")
    for n in LENGTHS:
        print(f"{n:>7,} tokens: {n * per_token / 1e9:.3f} GB")
    mha = 2 * cfg["num_hidden_layers"] * cfg["num_attention_heads"] * head_dim(cfg) * width
    if mha != per_token:
        print(f"under multi-head attention it would be {mha:,} bytes per token, "
              f"{mha / per_token:.0f}x (section 6.2)")


if __name__ == "__main__":
    main(sys.argv[1:])
