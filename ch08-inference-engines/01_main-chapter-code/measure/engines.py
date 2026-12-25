"""The 3 engines chapter 8 compares, behind one interface: start, read the log, send, reset.

Each adapter builds its engine's start command from one Config, parses the lines its
engine prints at startup, sends a request on token ids and reads the cached tokens the
engine reports. Every flag and log line cites the file it was read in, at the version
the book pins: vLLM 0.30.0, SGLang 0.5.20, TensorRT-LLM 1.2.1. Versions are arguments,
never constants; a rerun on a newer version records what it ran.

Chapter 6's measure folder supplies vLLM's log parsers (vlog.py), the long prompts
(prompts.py) and the YaRN override (engine.py), so each lives in one place.
"""
import contextlib
import dataclasses
import http.client
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CH06 = HERE.parents[2] / "ch06-kv-cache" / "01_main-chapter-code" / "measure"
sys.path.append(str(CH06))
import engine as ch06  # noqa: E402  chapter 6's YaRN override and helpers
import vlog  # noqa: E402
from budget import Budget, OutOfTime  # noqa: E402,F401

RESULTS = HERE / "results"
LOGS = RESULTS / "logs"

MODEL = "Qwen/Qwen2.5-7B-Instruct"
SMALL_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_LEN = 131_072
BYTES_PER_TOKEN = 57_344          # bf16 cache: 2 x 28 layers x 4 KV heads x 128 x 2 bytes
SMALL_BYTES_PER_TOKEN = 28_672    # Qwen2.5-Coder-1.5B: 2 x 28 x 2 x 128 x 2
ANSWER = 180                      # the mini-session's answer length

VERSIONS = {"vllm": "0.30.0", "sglang": "0.5.20", "trtllm": "1.2.1"}

# Limits on every wait. The longest planned request is a cold 128k prompt and its answer,
# about 100 seconds; an engine start took about 3 minutes in chapters 5 and 6.
REQUEST_LIMIT_S, START_LIMIT_S, RESET_LIMIT_S, STOP_LIMIT_S = 300, 900, 60, 60
CARD_EMPTY_MIB = 1_000            # what the driver itself may hold with no engine running

clock, sleep = time.monotonic, time.sleep       # simulate.py replaces both
budget = Budget()                               # run.py replaces it; this one has no deadline

# SGLang 0.5.20 keeps 7,280 MiB of a 24 GB card back by default (arg_groups/memory_hook.py),
# which leaves about 120,000 tokens, less than one session. Its pool is the free memory
# after the weights less (1 - fraction) of the free memory before them
# (mem_cache/kv_cache_configurator.py, _profile_available_bytes). On 2026-12-24 the L4 had
# 21.80 GiB free before the weights and 13.37 after, so 0.895 gives about 207,000 tokens and leaves
# 2.29 GiB for everything else.
SGLANG_MEM_FRACTION = 0.895
# Out of that room come FlashInfer's 512 MiB workspace for Qwen2 (layers/attention/
# flashinfer_backend.py) and a table of one row for each request it may run and one 4-byte
# column for each token of the context. By default it plans for 2,048 requests, whatever the
# pool holds, and at 131,072 tokens that table takes 1.00 GiB. It left 0.58 GiB for a first
# pass of 4,096 tokens that needs 0.59, and the start on 2026-12-24 could not finish. This
# session runs one request at a time.
SGLANG_MAX_REQUESTS = 8
# What the smoke run tries, in order. The 50 prefill graphs take memory that no published
# number gives for this card, about 8 MiB each by SGLang's own estimate. If they do not fit,
# SGLang starts without them, and m01 and m04 use the start that worked.
SGLANG_ROOM = ([], ["--cuda-graph-backend-prefill", "disabled"])

# The YaRN setting Qwen's model card documents, for engines that read config.json. Chapter 6
# passes the same setting to vLLM 0.30.0 as rope_parameters (its engine.py, YARN_V030).
YARN_CONFIG = {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}


@dataclasses.dataclass
class Config:
    """One engine start. Every field the 3 adapters understand; each ignores what it lacks."""
    name: str
    engine: str = "vllm"
    model: str = MODEL
    max_len: int = MAX_LEN
    fp8_weights: bool = True
    pool_tokens: int | None = None        # pin the cache pool, as m04 does
    offload_gib: float | None = None      # vLLM's host tier
    tokenizer: str = "default"            # default | rust
    suffix: bool = False                  # chapter 5's suffix decoding
    suffix_isolated: bool = False         # its tree of earlier answers off, as chapter 5 timed it
    force_v1: bool = False                # VLLM_USE_V2_MODEL_RUNNER=0
    attention_backend: str | None = None  # CUSTOM for beneath.py's plugin
    lora: dict | None = None              # name -> path
    lora_rank: int = 16
    sleep_mode: bool = False
    profile_dir: str | None = None
    gpu_fraction: float | None = None
    cpus: str | None = None               # taskset list, set by run.py from the host
    extra: list = dataclasses.field(default_factory=list)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def quote(argv):
    return " ".join(shlex.quote(str(a)) for a in argv)


# ------------------------------------------------------------------ vLLM 0.30.0

class Vllm:
    name = "vllm"
    # Each checked in v0.30.0: vllm/engine/arg_utils.py, or for the server's own flags
    # vllm/entrypoints/launchers/cli_args.py (lora_modules, enable_prompt_tokens_details).
    FLAGS = {"--host", "--port", "--max-model-len", "--hf-overrides", "--generation-config",
             "--quantization", "--enable-prompt-tokens-details", "--kv-cache-memory-bytes",
             "--kv-offloading-size", "--speculative-config", "--attention-backend",
             "--enable-sleep-mode", "--enable-lora", "--max-loras", "--max-lora-rank",
             "--lora-modules", "--profiler-config", "--gpu-memory-utilization",
             "--max-num-seqs"}

    def __init__(self, version=VERSIONS["vllm"], bin_dir=None):
        self.version = version
        self.bin_dir = os.path.expanduser(bin_dir) if bin_dir else None

    def exe(self):
        if self.bin_dir:
            return str(pathlib.Path(self.bin_dir) / "vllm")
        return shutil.which("vllm") or "vllm"

    can_reset = True

    def command(self, c, port):
        f = [self.exe(), "serve", c.model, "--host", "127.0.0.1", "--port", str(port),
             "--max-model-len", str(c.max_len), "--generation-config", "vllm",
             "--enable-prompt-tokens-details"]
        if c.max_len > 32_768:
            f += ch06.yarn("v030")
        if c.fp8_weights:
            f += ["--quantization", "fp8_per_tensor"]
        if c.pool_tokens:
            f += ["--kv-cache-memory-bytes", str(c.pool_tokens * self.bytes_per_token(c))]
        if c.offload_gib:
            f += ["--kv-offloading-size", f"{c.offload_gib:g}"]
        if c.suffix:
            spec = {"method": "suffix", "num_speculative_tokens": 32}
            if c.suffix_isolated:        # vllm/config/speculative.py: 0 turns the tree off
                spec["suffix_decoding_max_cached_requests"] = 0
            f += ["--speculative-config", json.dumps(spec)]
        if c.attention_backend:
            f += ["--attention-backend", c.attention_backend]
        if c.sleep_mode:
            f += ["--enable-sleep-mode"]
        if c.lora:
            f += ["--enable-lora", "--max-loras", "1", "--max-lora-rank", str(c.lora_rank),
                  "--lora-modules"] + [f"{k}={v}" for k, v in c.lora.items()]
        if c.profile_dir:
            # vllm/config/profiler.py. Without ignore_frontend a second trace, with no card
            # kernels in it, lands beside the engine's.
            f += ["--profiler-config", json.dumps({
                "profiler": "torch", "torch_profiler_dir": c.profile_dir,
                "ignore_frontend": True, "torch_profiler_with_stack": False})]
        if c.gpu_fraction:
            f += ["--gpu-memory-utilization", str(c.gpu_fraction)]
        f += list(c.extra)
        # vllm/plugins/__init__.py loads every installed plugin unless VLLM_PLUGINS names the
        # ones to load, and section 8.5's plugin is installed beside all of these servers.
        env = {"VLLM_LOGGING_LEVEL": "INFO",
               "VLLM_PLUGINS": "beneath" if c.attention_backend == "CUSTOM" else "none"}
        if c.tokenizer == "rust":
            env["VLLM_USE_FASTOKENS"] = "1"          # vllm/envs.py, off by default
        if c.force_v1:
            env["VLLM_USE_V2_MODEL_RUNNER"] = "0"    # vllm/envs.py
        env["VLLM_SERVER_DEV_MODE"] = "1"            # /reset_prefix_cache, /sleep, /wake_up
        return f, env

    @staticmethod
    def bytes_per_token(c):
        return SMALL_BYTES_PER_TOKEN if c.model == SMALL_MODEL else BYTES_PER_TOKEN

    def parse(self, text):
        out = vlog.startup(text)
        cap = out.get("capacity") or {}
        fallback = re.search(r"Model Runner V2 does not yet support (.*?); using the V1 model "
                             r"runner instead", text)
        # The token limit of one step has no line of its own at INFO. The engine's config line has
        # it as the end of its last compile range (vllm/config/vllm.py, _set_compile_ranges).
        chunk = _int(r"'compile_ranges_endpoints': \[(?:\d+, )*(\d+)\]", text)
        out.update({
            "pool_tokens": cap.get("kv_cache_size_tokens"),
            "attention_backend": (out.get("backend") or {}).get("backend"),
            # vllm/v1/worker/gpu_worker.py logs "Using V2 Model Runner" (info_once);
            # vllm/config/vllm.py warns when a feature sends the server back to V1. A forced
            # V1 (VLLM_USE_V2_MODEL_RUNNER=0) prints neither line.
            "runner": ("V2" if "Using V2 Model Runner" in text else
                       "V1" if fallback else "V1 (no V2 line)"),
            "runner_fallback_reason": fallback.group(1) if fallback else None,
            # vllm/config/vllm.py turns overlap on by default without a word, and warns when a
            # feature turns it off. So a server that started and warned of nothing has it on.
            "async_scheduling": None if not cap else not re.search(
                r"Async scheduling (?:not supported with|will be disabled|is not compatible with|"
                r"is disabled for)", text),
            "max_num_batched_tokens": chunk,
            "chunked_prefill": _flag(r"enable_chunked_prefill=(True|False)", text),
            "prefill_chunk": chunk,
            "max_model_len": cap.get("max_model_len"),
        })
        return out

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        body = {"model": model_name or c.model, "prompt": list(ids), "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout, on_token)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        body = {"model": c.model, "prompt": text, "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout, on_token)

    def reset(self, url, external=False):
        """vllm/entrypoints/serve/dev/cache/api_router.py; needs VLLM_SERVER_DEV_MODE=1."""
        q = "?reset_external=true" if external else ""
        try:
            # {"success": false} while blocks are held, by a request or a host-tier copy
            return post(url + "/reset_prefix_cache" + q, {}).get("success") is True
        except OSError:
            return False

    def metrics(self, url):
        return vlog.prometheus(get(url + "/metrics"))


# ------------------------------------------------------------------ SGLang 0.5.20

class Sglang:
    name = "sglang"
    # Field names in python/sglang/srt/arg_groups/fields/*.py at v0.5.20, as flags.
    FLAGS = {"--model-path", "--host", "--port", "--context-length", "--quantization",
             "--max-total-tokens", "--chunked-prefill-size", "--tokenizer-backend",
             "--enable-cache-report", "--enable-lora", "--lora-paths", "--max-lora-rank",
             "--max-loras-per-batch", "--mem-fraction-static", "--attention-backend",
             "--log-level", "--cuda-graph-max-bs-decode", "--cuda-graph-backend-prefill",
             "--max-running-requests"}

    def __init__(self, version=VERSIONS["sglang"], bin_dir=None):
        self.version = version
        self.bin_dir = os.path.expanduser(bin_dir) if bin_dir else None

    can_reset = True

    def python(self):
        return str(pathlib.Path(self.bin_dir) / "python") if self.bin_dir else sys.executable

    def command(self, c, port):
        f = [self.python(), "-m", "sglang.launch_server", "--model-path", c.model,
             "--host", "127.0.0.1", "--port", str(port), "--context-length", str(c.max_len),
             "--enable-cache-report", "--log-level", "info"]
        if c.fp8_weights:
            f += ["--quantization", "fp8"]
        if c.pool_tokens:
            f += ["--max-total-tokens", str(c.pool_tokens)]
        if c.tokenizer == "rust":
            f += ["--tokenizer-backend", "fastokens"]
        if c.lora:
            f += ["--enable-lora", "--max-lora-rank", str(c.lora_rank), "--lora-paths"]
            f += [f"{k}={v}" for k, v in c.lora.items()]
        f += ["--mem-fraction-static", str(c.gpu_fraction or SGLANG_MEM_FRACTION),
              "--max-running-requests", str(SGLANG_MAX_REQUESTS),
              "--cuda-graph-max-bs-decode", str(SGLANG_MAX_REQUESTS)]    # of the default 48
        return f + list(c.extra), {}

    def parse(self, text):
        # scheduler.py, Scheduler.__init__: "max_total_num_tokens=..., chunked_prefill_size=...,
        # max_prefill_tokens=..., max_running_requests=..., context_len=..., available_gpu_mem=..."
        return {"pool_tokens": _int(r"max_total_num_tokens=(\d+)", text),
                "prefill_chunk": _int(r"chunked_prefill_size=(-?\d+)", text),
                "max_prefill_tokens": _int(r"max_prefill_tokens=(\d+)", text),
                "context_len": _int(r"context_len=(\d+)", text),
                # the server_args dump at start: attention_backend='flashinfer'
                "attention_backend": _str(r"attention_backend='?(\w+)'?", text),
                "schedule_policy": _str(r"schedule_policy='(\w+)'", text),
                "runner": None, "first_error_line": vlog.first_error_line(text)}

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        """POST /generate on input_ids, streamed (python/sglang/srt/entrypoints/http_server.py).

        meta_info carries prompt_tokens and cached_tokens (managers/tokenizer_manager.py).
        """
        body = {"input_ids": list(ids), "stream": True,
                "sampling_params": {"max_new_tokens": max_tokens, "min_new_tokens": max_tokens,
                                    "temperature": 0, "ignore_eos": True}}
        if model_name and c.lora and model_name in c.lora:
            body["lora_path"] = model_name
        return sglang_stream(url + "/generate", body, timeout, on_token)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        body = {"text": text, "stream": True,
                "sampling_params": {"max_new_tokens": max_tokens, "min_new_tokens": max_tokens,
                                    "temperature": 0, "ignore_eos": True}}
        return sglang_stream(url + "/generate", body, timeout, on_token)

    def reset(self, url, external=False):
        """POST /flush_cache (http_server.py): 200 when flushed, 400 when it refused because
        a request still runs; ?timeout= makes it wait for the engine to go idle."""
        try:
            post(url + "/flush_cache?timeout=30", {})
            return True
        except OSError:
            return False

    def metrics(self, url):
        return {}


# ------------------------------------------------------------------ TensorRT-LLM 1.2.1

class Trtllm:
    name = "trtllm"
    # tensorrt_llm/commands/serve.py at v1.2.1, click options.
    FLAGS = {"--host", "--port", "--backend", "--max_seq_len", "--max_num_tokens",
             "--enable_chunked_prefill", "--kv_cache_free_gpu_memory_fraction",
             "--extra_llm_api_options", "--max_batch_size"}

    can_reset = False                      # no reset route in serve/openai_server.py: restart

    def __init__(self, version=VERSIONS["trtllm"], bin_dir=None):
        self.version = version
        self.bin_dir = os.path.expanduser(bin_dir) if bin_dir else None

    def exe(self):
        return str(pathlib.Path(self.bin_dir) / "trtllm-serve") if self.bin_dir else "trtllm-serve"

    def command(self, c, port):
        """The PyTorch backend, chunked prefill on (off by default in llm_args.py), and a
        token limit per step of 8,192, the default; a 128k prompt runs in chunks of it."""
        f = [self.exe(), c.model, "--host", "127.0.0.1", "--port", str(port),
             "--backend", "pytorch", "--max_seq_len", str(c.max_len),
             "--max_num_tokens", "8192", "--max_batch_size", "8", "--enable_chunked_prefill"]
        options = {"kv_cache_config": {"enable_block_reuse": True, "dtype": "auto"}}
        if c.pool_tokens:
            options["kv_cache_config"]["max_tokens"] = c.pool_tokens
        if c.gpu_fraction:
            f += ["--kv_cache_free_gpu_memory_fraction", str(c.gpu_fraction)]
        f += ["--extra_llm_api_options", str(self.options_path(c))]
        self.options = options
        return f + list(c.extra), {}

    @staticmethod
    def options_path(c):
        return LOGS / f"{c.name}.llm_api_options.json"     # YAML is a superset of JSON

    def files(self, c):
        """Written by serving() just before the start, never by a dry run."""
        LOGS.mkdir(parents=True, exist_ok=True)
        self.options_path(c).write_text(json.dumps(self.options, indent=2) + "\n",
                                        encoding="utf-8")

    def parse(self, text):
        # cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp:
        #   "Number of tokens per block: %d."
        #   "[MemUsageChange] Allocated %0.2f GiB for max tokens in paged KV cache (%d)."
        m = re.search(r"Allocated ([\d.]+) GiB for max tokens in paged KV cache \((\d+)\)", text)
        return {"pool_tokens": int(m.group(2)) if m else None,
                "pool_gib": float(m.group(1)) if m else None,
                "tokens_per_block": _int(r"Number of tokens per block: (\d+)", text),
                "attention_backend": _str(r"attn_backend='?(\w+)'?", text),
                "prefill_chunk": 8192, "runner": None,
                "first_error_line": vlog.first_error_line(text)}

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        """/v1/completions takes a list of token ids (serve/openai_protocol.py,
        CompletionRequest.prompt) and has min_tokens and ignore_eos."""
        body = {"model": c.model, "prompt": list(ids), "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout, on_token)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=REQUEST_LIMIT_S,
                on_token=None):
        body = {"model": c.model, "prompt": text, "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout, on_token)

    def reset(self, url, external=False):
        return False

    def metrics(self, url):
        return {}


ADAPTERS = {"vllm": Vllm, "sglang": Sglang, "trtllm": Trtllm}


def adapter(name, versions=None, bins=None):
    versions, bins = versions or {}, bins or {}
    return ADAPTERS[name](versions.get(name, VERSIONS[name]), bins.get(name))


# ------------------------------------------------------------------ HTTP

class RequestFailed(Exception):
    """The engine refused, stalled past the limit or broke off. The pass that sent it ends."""


class BadReply(Exception):
    """The engine answered something other than what was asked: a length does not match."""


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def post(url, body, timeout=REQUEST_LIMIT_S):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=max(1, min(timeout, budget.left()))) as r:
        raw = r.read().decode("utf-8", errors="replace")
    try:
        out = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return {"raw": raw}
    return out if isinstance(out, dict) else {"raw": out}


def _sse(url, body, limit):
    """Yield (seconds since the send, event) for one streamed request.

    The whole request gets `limit` seconds, the 5 minutes of REQUEST_LIMIT_S or what is left
    of the session. The socket's timeout shrinks with it, so a stream that trickles cannot
    outlast it.
    """
    limit = min(limit, budget.left())
    if limit <= 0:
        raise OutOfTime("no time left for a request")
    data = json.dumps(body).encode()
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=limit)
    t0 = time.monotonic()
    try:
        conn.connect()
        sock = conn.sock
        conn.request("POST", u.path + (f"?{u.query}" if u.query else ""), data,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RequestFailed(f"HTTP {r.status}: {r.read(600).decode('utf-8', 'replace')}")
        while True:
            spare = limit - (time.monotonic() - t0)
            if spare <= 0:
                raise TimeoutError
            sock.settimeout(spare)
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            msg = json.loads(payload)
            if msg.get("error"):
                raise RequestFailed(f"the engine reported: {str(msg['error'])[:600]}")
            yield time.monotonic() - t0, msg
    except TimeoutError:
        if budget.left() <= 0:
            raise OutOfTime("the session's time ran out inside a request") from None
        raise RequestFailed(f"no complete answer within {limit:.0f} s") from None
    except (OSError, http.client.HTTPException) as e:
        raise RequestFailed(f"the connection broke: {e!r}") from e
    finally:
        conn.close()


def openai_stream(url, body, timeout, on_token=None):
    """A streamed /v1/completions: time to the first token, time per token, and the
    usage block's prompt_tokens and prompt_tokens_details.cached_tokens."""
    first = last = None
    n, usage, gaps, prev, text = 0, {}, [], None, []
    for t, msg in _sse(url, body, timeout):
        usage = msg.get("usage") or usage
        for ch in msg.get("choices") or []:
            text.append(ch.get("text") or "")
            if ch.get("text") or ch.get("token_ids"):
                first = t if first is None else first
                if prev is not None:
                    gaps.append(t - prev)
                prev = last = t
                n += 1
                if on_token:
                    on_token(n)
    if first is None:
        raise RequestFailed("the endpoint streamed no tokens")
    details = usage.get("prompt_tokens_details") or {}
    k = usage.get("completion_tokens") or n
    return {"ttft_s": round(first, 4),
            "tpot_ms": round((last - first) * 1000 / (k - 1), 3) if k > 1 else None,
            "completion_tokens": k, "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "gaps_ms": [round(g * 1000, 2) for g in gaps], "text": "".join(text)}


def sglang_stream(url, body, timeout, on_token=None):
    """A streamed /generate: each event carries the text so far and meta_info."""
    first = last = None
    meta, seen, text = {}, 0, ""
    for t, msg in _sse(url, body, timeout):
        meta = msg.get("meta_info") or meta
        text = msg.get("text", text)
        done = meta.get("completion_tokens") or 0
        if done > seen:
            first = t if first is None else first
            last, seen = t, done
    if first is None:
        raise RequestFailed("the endpoint streamed no tokens")
    k = meta.get("completion_tokens") or seen
    return {"ttft_s": round(first, 4),
            "tpot_ms": round((last - first) * 1000 / (k - 1), 3) if k > 1 else None,
            "completion_tokens": k, "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "gaps_ms": [], "text": text}


def send(ad, url, c, ids=None, text=None, expect=None, max_tokens=ANSWER, model_name=None,
         on_token=None):
    """One request, checked. The engine has to report the prompt length that was sent and
    the answer length that was asked, or the reply is refused: a prompt cut short or an
    answer that stopped early would give a number that looks right."""
    budget.check("a request", need=1)
    if ids is not None:
        r = ad.request(url, ids, c, model_name=model_name, max_tokens=max_tokens,
                       on_token=on_token)
        expect = len(ids)
    else:
        r = ad.text_request(url, text, c, max_tokens=max_tokens)
    if r["prompt_tokens"] != expect:
        raise BadReply(f"sent {expect:,} prompt tokens, the engine reports {r['prompt_tokens']}")
    if r["completion_tokens"] != max_tokens:
        raise BadReply(f"asked for {max_tokens} tokens, the engine wrote {r['completion_tokens']}")
    return r


def empty_cache(ad, url, external=False):
    """Ask for an empty cache until the engine says yes, for up to RESET_LIMIT_S.

    vLLM refuses while a request or a host-tier copy still holds blocks, and SGLang while
    anything runs. False means it never agreed, and the caller restarts the server.
    """
    if not ad.can_reset:
        return False
    end = clock() + RESET_LIMIT_S
    while True:
        if ad.reset(url, external=external):
            return True
        if clock() >= end:
            return False
        budget.check("a cache reset")
        sleep(1)


# ------------------------------------------------------------------ starting a server

class StartFailed(Exception):
    def __init__(self, info):
        super().__init__(info.get("first_error_line") or "the server did not start")
        self.info = info


class NotInstalled(StartFailed):
    """The engine's command is not on this machine. Recorded as that, never as the card's limit."""


def cpu_list(n, siblings=None, allowed=None):
    """The first `n` logical processors this process may use, a core's 2 threads together.

    `allowed` is os.sched_getaffinity's set: a container can be limited to some of the
    host's processors, and taskset fails on the others. Returns None when there are fewer
    than `n`, which drops that arm.
    """
    if siblings is None:
        siblings = [p.read_text().strip() for p in sorted(pathlib.Path(
            "/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list"))]
    if allowed is None and hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
    groups = []
    for s in siblings:
        ids = []
        for part in s.split(","):
            a, _, b = part.partition("-")
            ids += list(range(int(a), int(b or a) + 1))
        ids = [i for i in sorted(ids) if allowed is None or i in allowed]
        if ids and ids not in groups:
            groups.append(ids)
    out = []
    for g in groups:
        if len(out) + len(g) <= n:
            out += g
    return ",".join(map(str, sorted(out))) if len(out) == n else None


def search_path(ad):
    """The engine's own bin/ first. The engines are started by full path, and FlashInfer
    compiles kernels at startup with the `ninja` that is installed beside them: with that
    folder off the path, vLLM 0.30.0 loads its weights and then exits (seen on the L4)."""
    here = os.environ.get("PATH", os.defpath)
    return f"{ad.bin_dir}{os.pathsep}{here}" if ad.bin_dir else here


def processes():
    """Every live process as {pid: (parent, group, start time)}; the dead ones left out."""
    out = {}
    if pathlib.Path("/proc/self/stat").exists():
        for p in pathlib.Path("/proc").glob("[0-9]*/stat"):
            try:
                f = p.read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if f[0] not in "ZX":
                out[int(p.parent.name)] = (int(f[1]), int(f[2]), f[19])
        return out
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,stat=,lstart="], capture_output=True,
                          text=True).stdout.splitlines()
    for row in rows:
        f = row.split(None, 4)
        if len(f) == 5 and not f[3].startswith("Z"):
            out[int(f[0])] = (int(f[1]), int(f[2]), f[4])
    return out


def family(pid):
    """The process `pid`, its group and everything below it, as {(pid, start time)}.

    TensorRT-LLM starts its worker through MPI, outside the server's own group, so the
    group alone is not enough.
    """
    procs = processes()
    mine = {p for p, (_, group, _) in procs.items() if group == pid or p == pid}
    while True:
        more = {p for p, (parent, _, _) in procs.items() if parent in mine} - mine
        if not more:
            return {(p, procs[p][2]) for p in mine}
        mine |= more


def card_used_mib():
    """Memory in use on the card, or None with no nvidia-smi (a laptop)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=30)
        return int(r.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def wait_for_empty_card(name):
    """A worker left behind makes the next engine refuse to start, so look before starting."""
    end = clock() + STOP_LIMIT_S
    while True:
        used = card_used_mib()
        if used is None or used < CARD_EMPTY_MIB:
            return
        if clock() >= end:
            raise StartFailed({"first_error_line": f"the card still holds {used:,} MiB before "
                                                   f"{name}: an earlier engine is still on it"})
        sleep(2)


@contextlib.contextmanager
def serving(ad, c, runlog, beside=False, health="/health"):
    """Start the server for config `c`; yield (url, log path); stop it however the block ends.

    `beside` marks a second engine that shares the card on purpose. A start that exits
    first raises StartFailed with what the log says, so a refused start is data. Only the
    processes this server started are stopped.
    """
    budget.check(f"the start of {c.name}", need=60)
    if not beside:
        wait_for_empty_card(c.name)
    LOGS.mkdir(parents=True, exist_ok=True)
    port = free_port()
    argv, env_add = ad.command(c, port)
    if not (os.path.sep in argv[0] and pathlib.Path(argv[0]).exists()) and not shutil.which(argv[0]):
        raise NotInstalled({"first_error_line": f"not installed: {argv[0]}", "not_installed": True})
    if hasattr(ad, "files"):
        ad.files(c)
    if c.cpus:
        argv = ["taskset", "-c", c.cpus] + argv
    runlog.command(argv, env_add, note=c.name)
    log_path = LOGS / f"{c.name}.log"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **env_add, "PATH": search_path(ad)})
    url = f"http://127.0.0.1:{port}"
    seen = set()
    try:
        end = clock() + min(START_LIMIT_S, budget.left())
        while True:
            if proc.poll() is not None:
                log.flush()
                text = log_path.read_text(encoding="utf-8", errors="replace")
                info = ad.parse(text)
                info.update({"returncode": proc.returncode, "log": log_path.name,
                             "log_tail": text.splitlines()[-40:]})
                raise StartFailed(info)
            seen |= family(proc.pid)
            try:
                with urllib.request.urlopen(url + health, timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if clock() > end:
                budget.check(f"the start of {c.name}")
                raise StartFailed({"first_error_line": f"no {health} within "
                                                       f"{START_LIMIT_S // 60} minutes",
                                   "log": log_path.name})
            sleep(2)
        yield url, log_path
    finally:
        stop(proc, log, seen)


def stop(proc, log, seen=()):
    """Stop this server and every process it started, and wait until all of them are gone.

    SIGTERM first, SIGKILL for whatever is left after a minute. A process counts as this
    server's only by its pid and start time together, so a reused pid is never touched.
    """
    mine = set(seen) | (family(proc.pid) if proc.poll() is None else
                        {(p, s) for p, (_, g, s) in processes().items() if g == proc.pid})
    for sig, wait_s in ((signal.SIGTERM, STOP_LIMIT_S), (signal.SIGKILL, 15)):
        end = time.monotonic() + wait_s
        live = _live(mine)
        for pid in live:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)
        while live and time.monotonic() < end:
            proc.poll()                         # reaps the server itself
            time.sleep(0.2)
            live = _live(mine)
        if not live:
            break
    proc.poll()
    log.close()


def _live(mine):
    now = processes()
    return [pid for pid, start in mine if pid in now and now[pid][2] == start]


def ran_out_of_memory(name):
    """Whether the last server started as `name` said the card had no memory left."""
    path = LOGS / f"{name}.log"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return bool(re.search(r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory|"
                          r"CUDA_ERROR_OUT_OF_MEMORY", text))


def parsed_log(ad, log_path):
    return ad.parse(pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace"))


# ------------------------------------------------------------------ small parsers

def _int(pattern, text):
    m = None
    for m in re.finditer(pattern, text):
        pass
    return int(m.group(1)) if m else None


def _str(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def _flag(pattern, text):
    m = None
    for m in re.finditer(pattern, text):
        pass
    return (m.group(1) == "True") if m else None
