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
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CH06 = HERE.parents[2] / "ch06-kv-cache" / "01_main-chapter-code" / "measure"
sys.path.append(str(CH06))
import engine as ch06  # noqa: E402  chapter 6's YaRN override and helpers
import vlog  # noqa: E402

RESULTS = HERE / "results"
LOGS = RESULTS / "logs"

MODEL = "Qwen/Qwen2.5-7B-Instruct"
SMALL_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_LEN = 131_072
BYTES_PER_TOKEN = 57_344          # bf16 cache: 2 x 28 layers x 4 KV heads x 128 x 2 bytes
SMALL_BYTES_PER_TOKEN = 28_672    # Qwen2.5-Coder-1.5B: 2 x 28 x 2 x 128 x 2
ANSWER = 180                      # the mini-session's answer length

VERSIONS = {"vllm": "0.30.0", "sglang": "0.5.20", "trtllm": "1.2.1"}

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
        self.version, self.bin_dir = version, bin_dir

    def exe(self):
        if self.bin_dir:
            return str(pathlib.Path(self.bin_dir) / "vllm")
        return shutil.which("vllm") or "vllm"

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
            f += ["--speculative-config", json.dumps({"method": "suffix",
                                                      "num_speculative_tokens": 32})]
        if c.attention_backend:
            f += ["--attention-backend", c.attention_backend]
        if c.sleep_mode:
            f += ["--enable-sleep-mode"]
        if c.lora:
            f += ["--enable-lora", "--max-loras", "1", "--max-lora-rank", str(c.lora_rank),
                  "--lora-modules"] + [f"{k}={v}" for k, v in c.lora.items()]
        if c.profile_dir:
            f += ["--profiler-config", json.dumps({"profiler": "torch",
                                                   "torch_profiler_dir": c.profile_dir})]
        if c.gpu_fraction:
            f += ["--gpu-memory-utilization", str(c.gpu_fraction)]
        f += list(c.extra)
        env = {"VLLM_LOGGING_LEVEL": "INFO"}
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
        out.update({
            "pool_tokens": cap.get("kv_cache_size_tokens"),
            "attention_backend": (out.get("backend") or {}).get("backend"),
            # vllm/v1/worker/gpu_worker.py logs "Using V2 Model Runner" (info_once);
            # vllm/config/vllm.py warns when a feature sends the server back to V1. A forced
            # V1 (VLLM_USE_V2_MODEL_RUNNER=0) prints neither line.
            "runner": ("V2" if "Using V2 Model Runner" in text else
                       "V1" if fallback else "V1 (no V2 line)"),
            "runner_fallback_reason": fallback.group(1) if fallback else None,
            "async_scheduling": _flag(r"async_scheduling=(True|False)", text),
            "max_num_batched_tokens": _int(r"max_num_batched_tokens=(\d+)", text),
            "chunked_prefill": _flag(r"enable_chunked_prefill=(True|False)", text),
            "prefill_chunk": _int(r"max_num_batched_tokens=(\d+)", text),
            "max_model_len": cap.get("max_model_len"),
        })
        return out

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=3600):
        body = {"model": model_name or c.model, "prompt": list(ids), "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=3600):
        body = {"model": c.model, "prompt": text, "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout)

    def reset(self, url, external=False):
        """vllm/entrypoints/serve/dev/cache/api_router.py; needs VLLM_SERVER_DEV_MODE=1."""
        q = "?reset_external=true" if external else ""
        try:
            r = post(url + "/reset_prefix_cache" + q, {})
            return bool(r.get("success", True)) if isinstance(r, dict) else True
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
             "--log-level"}

    def __init__(self, version=VERSIONS["sglang"], bin_dir=None):
        self.version, self.bin_dir = version, bin_dir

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
        if c.gpu_fraction:
            f += ["--mem-fraction-static", str(c.gpu_fraction)]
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

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=3600):
        """POST /generate on input_ids, streamed (python/sglang/srt/entrypoints/http_server.py).

        meta_info carries prompt_tokens and cached_tokens (managers/tokenizer_manager.py).
        """
        body = {"input_ids": list(ids), "stream": True,
                "sampling_params": {"max_new_tokens": max_tokens, "min_new_tokens": max_tokens,
                                    "temperature": 0, "ignore_eos": True}}
        if model_name and c.lora and model_name in c.lora:
            body["lora_path"] = model_name
        return sglang_stream(url + "/generate", body, timeout)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=3600):
        body = {"text": text, "stream": True,
                "sampling_params": {"max_new_tokens": max_tokens, "min_new_tokens": max_tokens,
                                    "temperature": 0, "ignore_eos": True}}
        return sglang_stream(url + "/generate", body, timeout)

    def reset(self, url, external=False):
        """POST /flush_cache (http_server.py); refuses while requests run."""
        try:
            post(url + "/flush_cache", {})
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
             "--extra_llm_api_options"}

    def __init__(self, version=VERSIONS["trtllm"], bin_dir=None):
        self.version, self.bin_dir = version, bin_dir

    def exe(self):
        return str(pathlib.Path(self.bin_dir) / "trtllm-serve") if self.bin_dir else "trtllm-serve"

    def command(self, c, port):
        """The PyTorch backend, chunked prefill on (off by default in llm_args.py), and a
        token limit per step of 8,192, the default; a 128k prompt runs in chunks of it."""
        f = [self.exe(), c.model, "--host", "127.0.0.1", "--port", str(port),
             "--backend", "pytorch", "--max_seq_len", str(c.max_len),
             "--max_num_tokens", "8192", "--enable_chunked_prefill"]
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

    def request(self, url, ids, c, model_name=None, max_tokens=ANSWER, timeout=3600):
        """/v1/completions takes a list of token ids (serve/openai_protocol.py,
        CompletionRequest.prompt) and has min_tokens and ignore_eos."""
        body = {"model": c.model, "prompt": list(ids), "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout)

    def text_request(self, url, text, c, max_tokens=ANSWER, timeout=3600):
        body = {"model": c.model, "prompt": text, "max_tokens": max_tokens,
                "min_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        return openai_stream(url + "/v1/completions", body, timeout)

    def reset(self, url, external=False):
        return False                       # no reset route in serve/openai_server.py: restart

    def metrics(self, url):
        return {}


ADAPTERS = {"vllm": Vllm, "sglang": Sglang, "trtllm": Trtllm}


def adapter(name, versions=None, bins=None):
    versions, bins = versions or {}, bins or {}
    return ADAPTERS[name](versions.get(name, VERSIONS[name]), bins.get(name))


# ------------------------------------------------------------------ HTTP

def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    try:
        return json.loads(raw) if raw.strip() else {}
    except ValueError:
        return {"raw": raw}


def _sse(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            yield time.monotonic() - t0, json.loads(data)


def openai_stream(url, body, timeout):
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
    if first is None:
        raise RuntimeError("the endpoint streamed no tokens")
    details = usage.get("prompt_tokens_details") or {}
    k = usage.get("completion_tokens") or n
    return {"ttft_s": round(first, 4),
            "tpot_ms": round((last - first) * 1000 / (k - 1), 3) if k > 1 else None,
            "completion_tokens": k, "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "max_gap_ms": round(max(gaps) * 1000, 2) if gaps else None, "text": "".join(text)}


def sglang_stream(url, body, timeout):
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
        raise RuntimeError("the endpoint streamed no tokens")
    k = meta.get("completion_tokens") or seen
    return {"ttft_s": round(first, 4),
            "tpot_ms": round((last - first) * 1000 / (k - 1), 3) if k > 1 else None,
            "completion_tokens": k, "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "max_gap_ms": None, "text": text}


# ------------------------------------------------------------------ starting a server

class StartFailed(Exception):
    def __init__(self, info):
        super().__init__(info.get("first_error_line") or "the server did not start")
        self.info = info


def cpu_list(n, siblings=None):
    """The first `n` logical processors, keeping a core's 2 threads together.

    Reads /sys/devices/system/cpu/cpu*/topology/thread_siblings_list. Returns None when
    the host has fewer than `n`, which drops that arm.
    """
    if siblings is None:
        siblings = []
        for p in sorted(pathlib.Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/"
                                                                       "thread_siblings_list")):
            siblings.append(p.read_text().strip())
    groups, seen = [], set()
    for s in siblings:
        ids = []
        for part in s.split(","):
            a, _, b = part.partition("-")
            ids += list(range(int(a), int(b or a) + 1))
        key = tuple(sorted(ids))
        if key not in seen:
            seen.add(key)
            groups.append(list(key))
    out = []
    for g in groups:
        if len(out) + len(g) <= n:
            out += g
    return ",".join(map(str, sorted(out))) if len(out) == n else None


@contextlib.contextmanager
def serving(ad, c, runlog, timeout=2400, health="/health"):
    """Start the server for config `c`; yield (url, log path); stop it however the block ends.

    A start that exits first raises StartFailed with what the log says, so a refused start
    is data. The server's process group is stopped at the end; nothing else is touched.
    """
    LOGS.mkdir(parents=True, exist_ok=True)
    port = free_port()
    argv, env_add = ad.command(c, port)
    if hasattr(ad, "files"):
        ad.files(c)
    if c.cpus:
        argv = ["taskset", "-c", c.cpus] + argv
    runlog.command(argv, env_add, note=c.name)
    log_path = LOGS / f"{c.name}.log"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **env_add})
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + timeout
        while True:
            if proc.poll() is not None:
                log.flush()
                text = log_path.read_text(encoding="utf-8", errors="replace")
                info = ad.parse(text)
                info.update({"returncode": proc.returncode, "log": str(log_path.relative_to(HERE)),
                             "log_tail": text.splitlines()[-40:]})
                raise StartFailed(info)
            try:
                with urllib.request.urlopen(url + health, timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise StartFailed({"first_error_line": f"no {health} within {timeout} s",
                                   "log": str(log_path.relative_to(HERE))})
            time.sleep(2)
        yield url, log_path
    finally:
        stop(proc, log)


def stop(proc, log):
    """Stop this server's own process group: SIGTERM, then SIGKILL after 60 s."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    log.close()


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
