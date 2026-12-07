"""Parsers for what chapter 4's tools print. Each format is named beside its parser, with the
source file that writes it, so a test can feed the real shape without the tool installed."""
import json
import re
import statistics

# vLLM 0.30.0, vllm/platforms/rocm.py, RocmPlatform.get_attn_backend_cls:
#   logger.info_once("Using %s backend (selected via --attention-backend).", name)
#   logger.info("Found incompatible backend(s) [%s] with %s. Overriding with %s out of
#                potential backends: %s.", ...)
#   logger.info_once("Using %s backend out of potential backends: %s.", name, valid)
BACKEND_LINES = [
    re.compile(r"Using (\w+) backend \(selected via --attention-backend\)"),
    re.compile(r"Overriding with (\w+) out of potential backends: (\[.*?\])"),
    re.compile(r"Using (\w+) backend out of potential backends: (\[.*?\])"),
]


def attention_backend(log_text):
    """(backend name, candidate list or None, the matching line) from a vLLM server log."""
    for line in log_text.splitlines():
        for rx in BACKEND_LINES:
            m = rx.search(line)
            if m:
                cands = m.group(2) if m.lastindex and m.lastindex >= 2 else None
                return m.group(1), cands, line.strip()
    return None, None, None


def llama_bench(text):
    """Rows of `llama-bench -o json` (llama.cpp v1.0.0, tools/llama-bench/llama-bench.cpp,
    json_printer): a JSON array of objects with n_gpu_layers, n_threads, n_gen, n_depth,
    samples_ns, avg_ts and the build fields."""
    rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError("llama-bench -o json prints a JSON array")
    return rows


def decode_step_ms(row):
    """Median milliseconds per generated token of one llama-bench generation test.

    Each sample is the wall time of one repetition's n_gen tokens; the depth prefill runs
    before the timer starts (llama-bench.cpp, the loop that sets t_start)."""
    if not row.get("n_gen") or row.get("n_prompt"):
        raise ValueError("a decode-step row needs n_gen > 0 and n_prompt 0")
    per = [ns / row["n_gen"] / 1e6 for ns in row["samples_ns"]]
    return round(statistics.median(per), 3), round(max(per) - min(per), 3)


def chat_sse(lines_with_times):
    """Time to first token and the decode step from an OpenAI-style chat completion stream.

    lines_with_times: [(monotonic seconds, raw line bytes)], with t=0 at the request. The
    usage chunk (stream_options.include_usage) carries completion_tokens; a provider may put
    several tokens in one chunk, so the step divides by tokens, never by chunks."""
    first = last = None
    chunks, reasoning, usage = 0, 0, {}
    for t, raw in lines_with_times:
        raw = raw.strip()
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        msg = json.loads(data)
        usage = msg.get("usage") or (msg.get("x_groq") or {}).get("usage") or usage
        for ch in msg.get("choices") or []:
            delta = ch.get("delta") or {}
            # a reasoning model streams its reasoning first, and completion_tokens counts both
            # kinds, so a reasoning token is a token arriving too
            think = delta.get("reasoning") or delta.get("reasoning_content")
            if delta.get("content") or think:
                last = t
                first = t if first is None else first
                chunks += 1
                reasoning += 1 if think else 0
    tokens = usage.get("completion_tokens")
    if first is None or not tokens or tokens < 2:
        raise ValueError("the stream carried fewer than 2 tokens, or no usage count")
    return {"ttft_s": round(first, 4), "decode_step_ms": round((last - first) * 1000 / (tokens - 1), 3),
            "completion_tokens": tokens, "chunks": chunks, "reasoning_chunks": reasoning,
            "prompt_tokens": usage.get("prompt_tokens")}


def smi_sample(text):
    """One row of `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit
    --format=csv,noheader,nounits` as floats, or None when the row is not 4 numbers."""
    parts = [p.strip() for p in text.strip().split(",")]
    if len(parts) != 4:
        return None
    try:
        return dict(zip(("sm_mhz", "mem_mhz", "power_w", "limit_w"), map(float, parts)))
    except ValueError:
        return None


def smi_clock_sample(text):
    """One row of `nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits`.

    The SM clock must be a number; power draw is None where the driver prints [N/A], as the
    DGX Spark's may. Returns None for any other row."""
    parts = [p.strip() for p in text.strip().split(",")]
    if len(parts) != 2:
        return None
    try:
        sm = float(parts[0])
    except ValueError:
        return None
    try:
        power = float(parts[1])
    except ValueError:
        power = None
    return {"sm_mhz": sm, "power_w": power}

