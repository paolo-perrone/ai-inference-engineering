#!/usr/bin/env python3
"""Chapter 7's measurements on one NVIDIA L4, as the chapter 7 plan of 2026-12-23 lists them.

One subcommand per run or sweep. Each starts its own `vllm serve` (Qwen2.5-7B with FP8
weights and the KV cache in bf16, chapter 5's pick), measures, stops the engine and writes
results/<id>.json: the numbers under named fields (median of the runs, the spread, every
run's value), the exact server and client commands, the card, driver, CUDA, vLLM and
PyTorch versions, and every input the plan leaves undefined.

  python run.py --list                 every subcommand id, in the order to run them
  python run.py runA                   one measurement
  python run.py runA --dry-run         commands, schedule and checks; no GPU, no network
  python run.py all                    every subcommand in order (stops if sweepshort
                                       disagrees with chapter 5 by more than 10 percent)
  python run.py summary                the computed numbers: operating point, multiples, cost
  python run.py report                 the two numbers the reader keeps, into baseline.json

predictions.md maps every prediction in the plan to a subcommand and a result field.
"""
import argparse
import datetime
import json
import os
import pathlib
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MINI = REPO_ROOT / "examples" / "mini-session"
sys.path.insert(0, str(MINI))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import measure as ms  # noqa: E402  chapter 1's fixture: the prompt, the engine helpers
import ch7lib as lib  # noqa: E402
import batcher  # noqa: E402  the chapter's own batcher, checked against vLLM in the summary

RESULTS = HERE / "results"
LOGS = HERE / "runs"
TRAFFIC = json.loads((HERE / "traffic.json").read_text(encoding="utf-8"))

ORDER = ["launches", "sweepshort", "sweep32k", "sweepshared", "static",
         "runA", "runA-mid", "runB", "runB-mid", "runC", "cascade", "summary"]
EXTRA = ["report"]          # writes baseline.json; measures nothing

# Every server flag this file passes, with where vLLM 0.30.0 defines it. --dry-run refuses
# a flag that is not here, so a flag typed from memory fails on the laptop, not the card.
FLAGS_FROM_SOURCE = {
    "--revision": "vllm/engine/arg_utils.py:894, ModelConfig.revision",
    "--tokenizer-revision": "vllm/engine/arg_utils.py:897, ModelConfig.tokenizer_revision",
    "--quantization": "vllm/engine/arg_utils.py:900; 'fp8_per_tensor' is an online shorthand "
                      "(model_executor/layers/quantization/__init__.py:43)",
    "--generation-config": "vllm/engine/arg_utils.py:946; 'vllm' loads no generation file, so greedy "
                           "requests carry no repetition penalty, as in chapter 5's bench runs "
                           "(benchmarks/lib/endpoint_request_func.py:183 sends 1.0)",
    "--kv-cache-memory-bytes": "vllm/engine/arg_utils.py:1273, CacheConfig.kv_cache_memory_bytes, "
                               "bytes; gpu_worker.py:542 skips profiling",
    "--max-model-len": "vllm/engine/arg_utils.py:899",
    "--hf-overrides": "vllm/engine/arg_utils.py:940",
    "--max-num-seqs": "vllm/engine/arg_utils.py:1595",
    "--long-prefill-token-threshold": "vllm/engine/arg_utils.py:1609, default 0 (config/scheduler.py:70)",
    "--no-disable-cascade-attn": "vllm/engine/arg_utils.py:927, ModelConfig.disable_cascade_attn "
                                 "(config/model.py:284, default True); a bool field gets "
                                 "BooleanOptionalAction (arg_utils.py:361), hence --no-",
    "--enable-per-request-metrics": "vllm/entrypoints/launchers/cli_args.py:134",
    "--enable-prompt-tokens-details": "vllm/entrypoints/launchers/cli_args.py:132",
    "--host": "vllm serve", "--port": "vllm serve",
}


def val(key):
    return TRAFFIC[key]["value"]


MODEL = val("model")
RUNS_DEFAULT = int(val("runs"))
BLOCK = int(val("block_tokens"))
# Every server: FP8 weights, the cache in bf16 (no --kv-cache-dtype), the 128k context with
# YaRN, prompt_tokens_details on so every request reports how many of its tokens were cached.
BASE = ["--revision", val("revision"), "--tokenizer-revision", val("revision"),
        "--quantization", val("quantization"),
        "--generation-config", "vllm",     # no 1.05 repetition penalty from Qwen's own file
        "--max-model-len", "131072", "--hf-overrides", json.dumps(val("yarn_override")),
        "--enable-prompt-tokens-details"]
SERVER_ONLY = ("--enable-prompt-tokens-details", "--enable-per-request-metrics")
POOL_BYTES = int(val("pool_blocks")) * BLOCK * int(val("bytes_per_token"))
PINNED = ["--kv-cache-memory-bytes", str(POOL_BYTES)]
THRESHOLD = ["--long-prefill-token-threshold", str(val("threshold_tokens"))]
CASCADE_ON = ["--no-disable-cascade-attn"]
REPLAY = {"A": BASE + PINNED, "B": BASE + PINNED + THRESHOLD}

# The traffic.json keys each subcommand reads, so its result names only its own inputs.
REPLAY_KEYS = ["sessions", "prefix_tokens", "tail_tokens", "followup_new_tokens",
               "completion_tokens", "paste_tokens", "paste_max_tokens", "followup_offsets_s",
               "paste_at_s", "pool_blocks"]
USES = {
    "launches": ["profiled_pool_tokens"],
    "sweepshort": ["sweepshort_points", "sweepshort_prompt_tokens", "late_tokens", "ch5_late_gap_ms"],
    "sweep32k": ["sweep32k_points", "sweep32k_prompt_tokens", "late_tokens"],
    "sweepshared": ["sweepshared_points", "prefix_tokens", "tail_tokens", "followup_new_tokens",
                    "late_tokens"],
    "static": ["static_answer_lengths", "static_batch", "static_prompt_tokens", "send_stagger_s"],
    "runA": REPLAY_KEYS, "runB": REPLAY_KEYS + ["threshold_tokens"],
    "runC": REPLAY_KEYS + ["threshold_tokens", "runC_cap_fallback"],
    "runA-mid": REPLAY_KEYS + ["mid_lead_s"], "runB-mid": REPLAY_KEYS + ["mid_lead_s", "threshold_tokens"],
    "cascade": ["cascade_sessions", "cascade_tail_tokens", "cascade_cliff_sessions", "prefix_tokens",
                "outside_prompt_tokens", "outside_after_s", "late_tokens", "pool_blocks"],
    "summary": ["price_per_hour_usd", "tpot_target_p99_ms"],
    "report": [],
}


def provisional(keys):
    return {k: TRAFFIC[k] for k in keys if str(TRAFFIC[k]["source"]).startswith("UNDEFINED")}


def rel(path):
    """A path relative to this folder when it is inside it, else absolute."""
    try:
        return str(path.relative_to(HERE))
    except ValueError:
        return str(path)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------

class LaunchFailed(Exception):
    def __init__(self, info):
        super().__init__(info.get("reason", "launch failed"))
        self.info = info


class Engine:
    """`vllm serve` with prefix caching left at its default (on), per-request metrics on.

    Chapter 1's start_engine turns prefix caching off, which chapter 7 needs on, so this
    keeps its port and stop helpers and records a failed launch instead of exiting: an
    out-of-memory launch is a result the chapter can print.
    """

    def __init__(self, name, flags, env_extra=None, timeout=2400):
        self.name, self.flags, self.env_extra, self.timeout = name, list(flags), env_extra or {}, timeout
        self.exe = shutil.which("vllm") or "vllm"
        self.proc = self.log = self.url = None
        self.log_path = LOGS / f"{stamp()}-{name}-server.log"

    def command(self, port="<port>"):
        return [self.exe, "serve", MODEL, "--host", "127.0.0.1", "--port", str(port),
                "--enable-per-request-metrics"] + self.flags

    def log_text(self):
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def __enter__(self):
        import urllib.request
        if not shutil.which("vllm"):
            raise SystemExit("vllm is not on PATH; pip install vllm==0.30.0")
        LOGS.mkdir(exist_ok=True)
        port = ms._free_port()
        self.cmd = self.command(port)
        self.log = open(self.log_path, "w", encoding="utf-8")
        env = dict(os.environ, **self.env_extra)
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env)
        self.url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.log.close()
                raise LaunchFailed(self._failure(f"vllm serve exited with code {self.proc.returncode}"))
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except OSError:
                pass
            time.sleep(2)
        ms.stop_engine(self.proc, self.log)
        raise LaunchFailed(self._failure(f"no /health within {self.timeout} s"))

    def _failure(self, reason):
        text = self.log_text()
        return {"reason": reason, "server_command": self.cmd, "server_log": str(self.log_path),
                "parsed": lib.parse_startup_log(text), "log_tail": text.splitlines()[-60:]}

    def __exit__(self, *a):
        ms.stop_engine(self.proc, self.log)


def environment(engine):
    """Chapter 1's run log (card, driver, CUDA, vLLM) plus PyTorch, read in vLLM's interpreter."""
    env = ms.environment(engine.url, engine.exe)
    py = ms._interpreter(engine.exe) or sys.executable
    out = ms._output([py, "-c", "import torch; print(torch.__version__)"]).splitlines()
    env["torch"] = out[-1] if out else None
    env["sources"]["torch"] = "torch.__version__ in vLLM's interpreter"
    return env


PROBE = r"""
import json, sys
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.usage.usage_lib import UsageContext
a = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(sys.argv[1:])
cfg = AsyncEngineArgs.from_cli_args(a).create_engine_config(UsageContext.OPENAI_API_SERVER)
s = cfg.scheduler_config
print("CH7PROBE " + json.dumps({"max_num_seqs": s.max_num_seqs,
    "max_num_batched_tokens": s.max_num_batched_tokens, "async_scheduling": s.async_scheduling,
    "enable_chunked_prefill": s.enable_chunked_prefill,
    "long_prefill_token_threshold": s.long_prefill_token_threshold, "policy": s.policy,
    "scheduler_reserve_full_isl": s.scheduler_reserve_full_isl,
    "kv_cache_dtype": cfg.cache_config.cache_dtype,
    "enable_prefix_caching": cfg.cache_config.enable_prefix_caching,
    "disable_cascade_attn": cfg.model_config.disable_cascade_attn,
    "quantization": cfg.model_config.quantization,
    "kv_cache_memory_bytes": cfg.cache_config.kv_cache_memory_bytes}))
"""


def probe_config(flags):
    """The scheduler values vLLM resolves for these flags, read from its own config objects.

    vLLM 0.30.0 logs max_num_batched_tokens at INFO (scheduler.py:288), max_num_seqs only at
    DEBUG (arg_utils.py:2989) and async_scheduling never when it turns it on by default
    (vllm.py:1438), so the resolved values come from create_engine_config() with the usage
    context `vllm serve` uses, run in vLLM's own interpreter before the server starts.
    """
    exe = shutil.which("vllm")
    py = (ms._interpreter(exe) if exe else None) or sys.executable
    # the engine's parser does not know the two flags the HTTP server owns (launchers/cli_args.py)
    engine_flags = [x for x in flags if x not in SERVER_ONLY]
    cmd = [py, "-c", PROBE, "--model", MODEL] + engine_flags
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e), "command": cmd}
    for line in (p.stdout or "").splitlines():
        if line.startswith("CH7PROBE "):
            return {**json.loads(line[len("CH7PROBE "):]),
                    "source": "create_engine_config(UsageContext.OPENAI_API_SERVER)"}
    return {"error": (p.stderr or "")[-2000:], "returncode": p.returncode}


class Tokens:
    """Exact-length prompts as token ids, built from the mini-session's own text.

    The server's /tokenize turns chapter 1's prompt (the repo plus the task) into ids once;
    every prompt here is that text tiled to an exact length behind a short header. Headers
    make prompts differ from their first block, so prefix caching shares exactly what it
    should and nothing more.
    """

    def __init__(self, url):
        self.url = url
        self.base = self.ids(ms.build_prompt())
        self._h = {}

    def ids(self, text):
        r = lib.post_json(self.url + "/tokenize", {"model": MODEL, "prompt": text,
                                                   "add_special_tokens": False})
        return r["tokens"]

    def h(self, text):
        if text not in self._h:
            self._h[text] = self.ids(text)
        return self._h[text]

    def make(self, n, header, rotate=0):
        return lib.tile(self.base, n, rotate=rotate, header=self.h(header))

    def with_facts(self, n, header, facts, rotate=0):
        """Exactly n ids: a header, the mini-session text tiled, and each fact's sentence
        planted at its depth (a share of the way through), for the planted-fact check."""
        lines = [self.h(f"\n# NOTE: the rollback code for region {k} is {v}.\n") for k, v, _ in facts]
        head = self.h(header)
        room = n - len(head) - sum(len(x) for x in lines)
        if room < len(lines):
            raise ValueError(f"{n} tokens cannot hold {len(facts)} facts")
        body = lib.tile(self.base, room, rotate=rotate)
        out, at = list(head), 0
        for (k, v, depth), ids in sorted(zip(facts, lines), key=lambda x: x[0][2]):
            cut = int(room * depth)
            out += body[at:cut] + ids
            at = cut
        out += body[at:]
        assert len(out) == n, (len(out), n)
        return out


def scrape(url):
    return lib.parse_prometheus(lib.get_text(url + "/metrics"))


def wait_idle(url, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        p = scrape(url)
        if not lib.metric_value(p, lib.M_RUNNING) and not lib.metric_value(p, lib.M_WAITING):
            return True
        time.sleep(0.5)
    return False


def counter_delta(before, after, name):
    a, b = lib.metric_value(after, name), lib.metric_value(before, name)
    return None if a is None or b is None else a - b


def concurrent(jobs):
    """Run (callable) jobs in threads at once; return their results in order."""
    out = [None] * len(jobs)

    def go(i, f):
        out[i] = f()
    ts = [threading.Thread(target=go, args=(i, f)) for i, f in enumerate(jobs)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def slim(rec):
    """A request as the result file keeps it: numbers, not every chunk's timestamp."""
    n = lib.request_numbers(rec)
    sm = rec.get("server_metrics") or {}
    return {"tag": rec.get("tag"), "prompt_tokens_sent": rec["prompt_tokens_sent"],
            "engine_prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens"),
            "tokens": rec["tokens"], "ttft_s": n["ttft"], "e2e_s": n["e2e"],
            "cached_tokens": rec.get("cached_tokens"),
            "late_gap_ms": ms_(lib.late_gap(rec, int(val("late_tokens")))),
            "tpot_ms": None if n["tpot"] is None else n["tpot"] * 1000,
            "server_queue_time_ms": sm.get("queue_time_ms"),
            "server_ttft_after_scheduling_ms": sm.get("time_to_first_token_ms"),
            "error": rec.get("error")}


def server_queue_s(rec):
    """The server's own queue time for one request, in seconds, or None if it sent none."""
    q = (rec.get("server_metrics") or {}).get("queue_time_ms")
    return None if q is None else q / 1000


def ms_(x):
    return None if x is None else x * 1000


# ---------------------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------------------

def new_result(name):
    return {"subcommand": name, "status": "running", "started_utc": stamp(),
            "client_command": [sys.executable, str(pathlib.Path(__file__).name)] + sys.argv[1:],
            "server_commands": [], "server_logs": [], "environment": None,
            "provisional_inputs": provisional(USES.get(name, [])),
            "fields": {}, "per_run": [], "failures": [], "notes": []}


def write_result(res):
    res["finished_utc"] = stamp()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{res['subcommand']}.json"
    path.write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {rel(path)} ({res['status']})")
    return 0 if res["status"] == "ok" else 1


def attach(res, eng):
    res["server_commands"].append(eng.cmd)
    res["server_logs"].append(rel(eng.log_path))
    if res["environment"] is None:
        res["environment"] = environment(eng)


def banner(name):
    p = provisional(USES.get(name, []))
    if p:
        print(f"[{name}] PROVISIONAL INPUTS, not defined by the plan (see traffic.json):")
        for k, v in p.items():
            print(f"  {k} = {json.dumps(v['value'])}  ({v['source'][len('UNDEFINED: '):]})")


# ---------------------------------------------------------------------------------------
# Shared pieces: retries, rejections, per-index medians
# ---------------------------------------------------------------------------------------

def timed_runs(runs, one):
    """Call one(r) for a discarded warm-up, then until `runs` runs pass, at most runs + 2 tries.

    A run whose row carries `rejected` (an evicted tail, a paste the cache had seen) is kept
    in the result and left out of every median.
    """
    one(-1)
    kept, tried = [], 0
    while len([x for x in kept if not x.get("rejected")]) < runs and tried < runs + 2:
        kept.append(one(tried))
        tried += 1
    return kept


def good(rows):
    return [x for x in rows if not x.get("rejected")]


def per_index(rows, key):
    """{index: across_runs} for a list field: the median of follow-up 1, of follow-up 2, ..."""
    n = max((len(x[key]) for x in rows), default=0)
    return {str(i): lib.across_runs([x[key][i] for x in rows if i < len(x[key])]) for i in range(n)}


def check_cached(recs, shared):
    """Reasons to reject a run: any request reporting fewer cached tokens than its warm part."""
    want = lib.min_cached(shared, BLOCK)
    bad = [f"{x['tag']}: {x.get('cached_tokens')} cached, want at least {want:,}"
           for x in recs if x.get("cached_tokens") is None or x["cached_tokens"] < want]
    return bad


def stagger_send(eng, jobs, t0):
    """Send each (seconds after t0, kwargs) at its moment, in its own thread; wait for all."""
    recs, threads = [None] * len(jobs), []

    def go(k, kw):
        recs[k] = lib.stream_request(eng.url, MODEL, **kw)
    for k, (t, kw) in enumerate(jobs):
        time.sleep(max(0.0, t0 + t - time.monotonic()))
        th = threading.Thread(target=go, args=(k, kw))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    return recs


# ---------------------------------------------------------------------------------------
# launches: the pool, started twice, as chapter 6 reads it
# ---------------------------------------------------------------------------------------

def cmd_launches(dry):
    if dry:
        for k in (1, 2):
            print(f"[launches start {k}] " + shlex.join(Engine(f"launch-{k}", BASE).command()))
        print("[launches] probe: create_engine_config with the same flags; the second start's pool "
              f"is the one the chapter prints (prediction {val('profiled_pool_tokens'):,} tokens)")
        return 0
    res = new_result("launches")
    res["fields"]["config_probe"] = probe_config(BASE)
    starts = []
    for k in (1, 2):
        eng = Engine(f"launch-{k}", BASE)
        try:
            with eng:
                attach(res, eng)
                info = {**lib.parse_startup_log(eng.log_text()), "launched": True}
        except LaunchFailed as e:
            info = {"launched": False, **e.info}
            res["server_commands"].append(e.info["server_command"])
        starts.append(info)
    f = res["fields"]
    f["first_start"], f["second_start"] = starts
    f["kv_cache_tokens"] = starts[1].get("kv_cache_tokens")
    f["max_concurrency_x"] = starts[1].get("max_concurrency_x")
    f["attention_backend"] = starts[1].get("attention_backend")
    f["pinned_pool_tokens"] = int(val("pool_blocks")) * BLOCK
    f["pinned_pool_fits"] = (f["kv_cache_tokens"] or 0) >= f["pinned_pool_tokens"]
    if not f["pinned_pool_fits"]:
        res["notes"].append("the second start's pool is smaller than the pool the replays pin; "
                            "lower pool_blocks in traffic.json before running them")
    res["status"] = "ok" if all(s["launched"] for s in starts) else "failed"
    return write_result(res)


# ---------------------------------------------------------------------------------------
# Sweeps: N sessions sent together to one server, warm, no cap set
# ---------------------------------------------------------------------------------------

SWEEPS = {"sweepshort": "sweepshort_points", "sweep32k": "sweep32k_points",
          "sweepshared": "sweepshared_points"}


def sweep_prompts(name, tok, n_max):
    """(warm prompts, a function giving run r's prompts for n sessions, the warm length)."""
    if name == "sweepshared":
        P, T, F = int(val("prefix_tokens")), int(val("tail_tokens")), int(val("followup_new_tokens"))
        prefix = tok.make(P, "Shared repository context:\n", 0)
        warm = [prefix + tok.make(T, f"Session {s} working notes:\n", 97 * (s + 1)) for s in range(n_max)]
        return (warm, lambda n, r: [warm[s] + tok.make(F, f"Follow-up {r}.{s}:\n", 31 * s + r + 2)
                                    for s in range(n)], P + T)
    L = int(val(f"{name}_prompt_tokens"))
    warm = [tok.make(L, f"Request {i}:\n", 101 * i) for i in range(n_max)]
    return warm, (lambda n, r: warm[:n]), L


def cmd_sweep(name, dry, runs):
    points = [int(x) for x in val(SWEEPS[name])]
    C = int(val("completion_tokens"))
    if dry:
        print(f"[{name}] " + shlex.join(Engine(name, BASE).command()))
        print(f"[{name}] warm {max(points)} prompts once (max_tokens 1); then per point 1 discarded run "
              f"and {runs} runs of N sessions sent together, {C}-token answers, points {points}")
        print(f"[{name}] a run is rejected when a session reports fewer cached tokens than its warm "
              "part's whole blocks less one")
        return 0
    res = new_result(name)
    price = float(val("price_per_hour_usd"))
    ok = True
    try:
        with Engine(name, BASE) as eng:
            attach(res, eng)
            res["fields"]["startup"] = lib.parse_startup_log(eng.log_text())
            tok = Tokens(eng.url)
            warm, prompts_for, shared = sweep_prompts(name, tok, max(points))
            lib.stream_request(eng.url, MODEL, warm[0], 1, tag="warm-0")
            concurrent([lambda p=p, i=i: lib.stream_request(eng.url, MODEL, p, 1, tag=f"warm-{i}")
                        for i, p in enumerate(warm[1:], 1)])
            for n in points:
                rows = timed_runs(runs, lambda r, n=n: sweep_once(eng, prompts_for(n, r), C, r, shared))
                kept = good(rows)
                agg = {k: lib.across_runs([x[k] for x in kept]) for k in
                       ("late_gap_ms", "tpot_p50_ms", "tpot_p99_ms", "tokens_per_s",
                        "decode_tokens_per_s", "answers_per_s", "ttft_p50_s", "running_batch_max",
                        "max_kv_cache_usage", "preemptions")}
                agg["dollars_per_million_output_tokens"] = lib.dollars_per_million(
                    price, agg["tokens_per_s"]["median"])
                agg["price_basis"] = "decode only, warm sessions"
                agg["rejected_runs"] = [x["rejected"] for x in rows if x.get("rejected")]
                res["fields"][str(n)] = agg
                res["per_run"].append({"sessions": n, "runs": rows})
                ok = ok and len(kept) == runs
    except LaunchFailed as e:
        res["failures"].append(e.info)
        ok = False
    if name == "sweepshort":
        res["fields"]["matches_chapter_5"] = matches_chapter_5(res["fields"])
    res["status"] = "ok" if ok else "failed"
    return write_result(res)


def matches_chapter_5(fields):
    """Plan, surprise 5: sweepshort's steps at 1, 4 and 16 within 10 percent of chapter 5's."""
    tol, out = float(val("ch5_stop_tolerance")), {}
    for k, ref in val("ch5_late_gap_ms").items():
        got = ((fields.get(k) or {}).get("late_gap_ms") or {}).get("median")
        out[k] = {"chapter_5_ms": ref, "measured_ms": got,
                  "within": got is not None and abs(got - ref) <= tol * ref}
    out["all_within"] = all(v["within"] for v in out.values() if isinstance(v, dict))
    return out


def sweep_once(eng, prompts, C, r, shared):
    wait_idle(eng.url)
    before = scrape(eng.url)
    with lib.Poller(eng.url) as poll:
        t0 = time.monotonic()
        recs = concurrent([lambda p=p, i=i: lib.stream_request(eng.url, MODEL, p, C, tag=f"s{i}")
                           for i, p in enumerate(prompts)])
        t1 = time.monotonic()
    after = scrape(eng.url)
    ok = [x for x in recs if not x["error"] and x["chunk_times"]]
    nums = [lib.request_numbers(x) for x in ok]
    late = [lib.late_gap(x, int(val("late_tokens"))) for x in ok]
    late_med = statistics.median([g for g in late if g is not None]) if ok else None
    st = lib.steady_window_throughput(ok)
    running = poll.between(t0, t1, "running")
    last = max((x["chunk_times"][-1] for x in ok), default=None)
    bad = check_cached(recs, shared) + [x["error"] for x in recs if x["error"]]
    return {"run": r, "sessions": len(prompts),
            "late_gap_ms": ms_(late_med),
            "decode_tokens_per_s": len(ok) / late_med if late_med else None,
            "tpot_p50_ms": ms_(lib.percentile([n["tpot"] for n in nums], 50)),
            "tpot_p99_ms": ms_(lib.percentile([n["tpot"] for n in nums], 99)),
            "ttft_p50_s": lib.percentile([n["ttft"] for n in nums], 50),
            "tokens_per_s": st["tokens_per_s"], "throughput_method": st["method"],
            "answers_per_s": len(ok) / (last - t0) if last else None,
            "running_batch_max": max(running, default=None),
            "max_kv_cache_usage": max(poll.between(t0, t1, "kv_usage"), default=None),
            "preemptions": counter_delta(before, after, lib.M_PREEMPT),
            "rejected": "; ".join(bad) if bad and r >= 0 else None,
            "requests": [slim(x) for x in recs]}


# ---------------------------------------------------------------------------------------
# static: client-side static batches of four against vLLM's continuous batching
# ---------------------------------------------------------------------------------------

def cmd_static(dry, runs):
    lengths = [int(x) for x in val("static_answer_lengths")]
    b = int(val("static_batch"))
    flags = BASE + ["--max-num-seqs", str(b)]
    gap = float(val("send_stagger_s"))
    if dry:
        print("[static] " + shlex.join(Engine("static", flags).command()))
        groups = [lengths[i:i + b] for i in range(0, len(lengths), b)]
        print(f"[static] static: batches {groups}, the next only after the slowest of the last ends")
        print(f"[static] continuous: all {len(lengths)} sent {gap} s apart in index order; "
              f"batcher.py predicts finish order {batcher.finish_order(lengths, b, prompt=1)}")
        print(f"[static] {runs} runs of each, order alternating")
        return 0
    res = new_result("static")
    L = int(val("static_prompt_tokens"))
    try:
        with Engine("static", flags) as eng:
            attach(res, eng)
            tok = Tokens(eng.url)
            ps = [tok.make(L, f"Static request {i}:\n", 7 * i) for i in range(len(lengths))]
            concurrent([lambda p=p: lib.stream_request(eng.url, MODEL, p, 1, tag="warm") for p in ps])

            def one(mode, r):
                wait_idle(eng.url)
                t0 = time.monotonic()
                if mode == "static":
                    recs = []
                    for i in range(0, len(ps), b):
                        recs += concurrent([lambda p=p, n=n, k=k: lib.stream_request(
                            eng.url, MODEL, p, n, tag=f"{mode}-{k}")
                            for k, (p, n) in enumerate(zip(ps[i:i + b], lengths[i:i + b]), i)])
                else:
                    jobs = [(k * gap, dict(prompt_ids=p, max_tokens=n, tag=f"{mode}-{k}"))
                            for k, (p, n) in enumerate(zip(ps, lengths))]
                    recs = stagger_send(eng, jobs, t0)
                end = max(x["chunk_times"][-1] for x in recs if x["chunk_times"])
                toks = sum(x["tokens"] for x in recs)
                order = [int(x["tag"].split("-")[1]) for x in
                         sorted(recs, key=lambda x: x["chunk_times"][-1] if x["chunk_times"] else 1e18)]
                return {"mode": mode, "run": r, "completion_time_s": end - t0, "tokens": toks,
                        "tokens_per_s": toks / (end - t0), "finish_order": order,
                        "errors": [x["error"] for x in recs if x["error"]],
                        "requests": [slim(x) for x in recs]}

            for r in [-1] + list(range(runs)):
                for mode in (("static", "continuous") if r % 2 == 0 else ("continuous", "static")):
                    row = one(mode, r)
                    if r >= 0:
                        res["per_run"].append(row)
        for mode in ("static", "continuous"):
            rows = [p for p in res["per_run"] if p["mode"] == mode]
            res["fields"][f"{mode}_completion_time_s"] = lib.across_runs([p["completion_time_s"] for p in rows])
            res["fields"][f"{mode}_tokens_per_s"] = lib.across_runs([p["tokens_per_s"] for p in rows])
        st, co = (res["fields"][f"{m}_completion_time_s"]["median"] for m in ("static", "continuous"))
        res["fields"]["continuous_speedup"] = st / co if st and co else None
        # the 8 prompts are warm, so each needs one uncached token: the batcher's prompt is 1
        res["fields"]["batcher_finish_order"] = batcher.finish_order(lengths, b, prompt=1)
        res["fields"]["continuous_finish_orders"] = [p["finish_order"] for p in res["per_run"]
                                                     if p["mode"] == "continuous"]
        res["status"] = "ok" if not any(p["errors"] for p in res["per_run"]) else "failed"
    except LaunchFailed as e:
        res["failures"].append(e.info)
        res["status"] = "failed"
    return write_result(res)


# ---------------------------------------------------------------------------------------
# The replays: runA, runB, runC, and the mid-answer pair
# ---------------------------------------------------------------------------------------

def replay_flags(name, cap=None):
    if name in ("runA", "runA-mid"):
        return REPLAY["A"]
    if name in ("runB", "runB-mid"):
        return REPLAY["B"]
    return REPLAY["B"] + ["--max-num-seqs", str(cap)]


def operating_point_from_results():
    sw = load("sweepshared")
    if not sw:
        return None
    return operating_point(sw.get("fields", {}), float(val("tpot_target_p99_ms")))


def replay_jobs(kind, tok, prefix, tails, r):
    """(seconds after the run starts, request kwargs) for one paste, control or mid run."""
    F, C = int(val("followup_new_tokens")), int(val("completion_tokens"))
    paste_at, offsets = float(val("paste_at_s")), list(val("followup_offsets_s"))

    def followup(s):
        return dict(prompt_ids=prefix + tails[s] + tok.make(F, f"Follow-up {kind} {r}.{s}:\n", 31 * s + r + 2),
                    max_tokens=C, tag=f"followup-{s}")
    paste = dict(prompt_ids=tok.make(int(val("paste_tokens")), f"Pasted files, {kind} run {r}:\n", 13 * r + 5),
                 max_tokens=int(val("paste_max_tokens")), cache_salt=uuid.uuid4().hex, tag="paste")
    if kind == "mid":
        return [(0.0, followup(0)), (float(val("mid_lead_s")), paste)]
    sched = lib.replay_schedule(paste_at, offsets, with_paste=(kind == "paste"))
    return [(t, paste if k == "paste" else followup(s)) for t, k, s in sched]


def replay_once(eng, tok, prefix, tails, kind, r):
    wait_idle(eng.url)
    jobs = replay_jobs(kind, tok, prefix, tails, r)
    before = scrape(eng.url)
    with lib.Poller(eng.url) as poll:
        t0 = time.monotonic() + 0.2
        recs = stagger_send(eng, jobs, t0)
        t1 = time.monotonic()
    after = scrape(eng.url)
    fus = sorted((x for x in recs if x["tag"].startswith("followup")), key=lambda x: x["tag"])
    paste = next((x for x in recs if x["tag"] == "paste"), None)
    nums = [lib.request_numbers(x) for x in fus]
    shared = int(val("prefix_tokens")) + int(val("tail_tokens"))
    bad = check_cached(fus, shared) + [x["error"] for x in recs if x["error"]]
    row = {"kind": kind, "run": r,
           "followup_ttft_s": [n["ttft"] for n in nums],
           "followup_last_s": [n["e2e"] for n in nums],
           "followup_queue_s": [server_queue_s(x) for x in fus],
           "followup_itl_p99_ms": ms_(lib.percentile([g for n in nums for g in n["itl"]], 99)),
           "preemptions": counter_delta(before, after, lib.M_PREEMPT),
           "max_waiting": max(poll.between(t0, t1, "waiting"), default=None),
           "max_kv_cache_usage": max(poll.between(t0, t1, "kv_usage"), default=None),
           "requests": [slim(x) for x in recs]}
    if paste is not None:
        pn = lib.request_numbers(paste)
        read_end = paste["chunk_times"][0] if paste["chunk_times"] else t1
        window = [g for x in fus for g in lib.gaps_between(x, paste["send_t"], read_end)]
        ends = [x["chunk_times"][-1] for x in recs if x["chunk_times"]]
        if (paste.get("cached_tokens") or 0) > BLOCK:
            bad.append(f"paste: {paste['cached_tokens']} cached tokens, so the cache had seen it")
        row.update({"paste_ttft_s": pn["ttft"], "paste_cached_tokens": paste.get("cached_tokens"),
                    "burst_end_s": max(ends) - paste["send_t"] if ends else None,
                    "gap_during_paste_p50_ms": ms_(lib.percentile(window, 50)),
                    "gap_during_paste_max_ms": ms_(max(window, default=None)),
                    "gaps_during_paste_n": len(window)})
        if kind == "mid":
            mid = fus[0]
            row["mid_gap_during_paste_ms"] = ms_(lib.percentile(
                lib.gaps_between(mid, paste["send_t"], read_end), 50))
            row["mid_gap_before_paste_ms"] = ms_(lib.percentile(
                lib.gaps_between(mid, mid["send_t"], paste["send_t"]), 50))
    row["rejected"] = "; ".join(bad) if bad and r >= 0 else None
    return row


def cmd_replay(name, dry, runs, cap=None):
    mid = name.endswith("-mid")
    if name == "runC":
        cap = cap or operating_point_from_results() or (int(val("runC_cap_fallback")) if dry else None)
        if cap is None:
            res = new_result(name)
            res["status"] = "failed"
            res["failures"].append({"reason": "no operating point: run sweepshared first, or pass --cap"})
            return write_result(res)
    flags = replay_flags(name, cap)
    sessions = 1 if mid else int(val("sessions"))
    if dry:
        print(f"[{name}] " + shlex.join(Engine(name, flags).command()))
        print(f"[{name}] KV-cache pool pinned at {POOL_BYTES:,} bytes, {val('pool_blocks'):,} blocks")
        print(f"[{name}] warm {sessions} session(s): prefix {val('prefix_tokens'):,} + tail "
              f"{val('tail_tokens'):,} tokens, max_tokens 1")
        if mid:
            print(f"[{name}] each run: session 0 starts its answer at 0 s, the paste lands at "
                  f"{val('mid_lead_s')} s, no follow-ups; 1 discarded run, then {runs}")
        else:
            print(f"[{name}] each run: a control run (the follow-ups, no paste), then a paste run; "
                  f"1 discarded paste run first, then {runs}")
            for t, kind, s in lib.replay_schedule(float(val("paste_at_s")), val("followup_offsets_s")):
                print(f"    t={t:6.2f}s  {kind}" + ("" if s is None else f" from session {s}"))
        print(f"[{name}] rejected: a follow-up with fewer than "
              f"{lib.min_cached(int(val('prefix_tokens')) + int(val('tail_tokens')), BLOCK):,} cached "
              f"tokens, or a paste with any cached past its first block")
        return 0
    res = new_result(name)
    if cap:
        res["fields"]["max_num_seqs"] = cap
    try:
        if name == "runA":
            res["fields"]["resolved_scheduler"] = probe_config(flags)
        with Engine(name, flags) as eng:
            attach(res, eng)
            res["fields"]["kv_pool"] = kv_pool(eng.log_text())
            if not res["fields"]["kv_pool"]["pinned"]:
                res["failures"].append({"reason": "the start's log has no pinned-pool line, so its "
                                        "pool is not the one traffic.json pins; nothing was measured"})
                res["status"] = "failed"
                return write_result(res)
            tok = Tokens(eng.url)
            P, T = int(val("prefix_tokens")), int(val("tail_tokens"))
            prefix = tok.make(P, "Shared repository context:\n", 0)
            tails = [tok.make(T, f"Session {s} working notes:\n", 97 * (s + 1)) for s in range(sessions)]
            res["fields"]["warm_ttft_s"] = [lib.request_numbers(lib.stream_request(
                eng.url, MODEL, prefix + tails[s], 1, tag=f"warm-{s}"))["ttft"] for s in range(sessions)]
            controls = []

            def one(r):
                if mid:
                    return replay_once(eng, tok, prefix, tails, "mid", r)
                if r >= 0:
                    controls.append(replay_once(eng, tok, prefix, tails, "control", r))
                return replay_once(eng, tok, prefix, tails, "paste", r)
            rows = timed_runs(runs, one)
        kept = good(rows)
        f = res["fields"]
        f["followup_ttft_s"] = per_index(kept, "followup_ttft_s")
        f["followup_last_s"] = per_index(kept, "followup_last_s")
        f["followup_queue_s"] = per_index(kept, "followup_queue_s")
        for key in ("paste_ttft_s", "burst_end_s", "gap_during_paste_p50_ms", "gap_during_paste_max_ms",
                    "followup_itl_p99_ms", "preemptions", "max_waiting", "max_kv_cache_usage",
                    "mid_gap_during_paste_ms", "mid_gap_before_paste_ms"):
            if any(key in x for x in kept):
                f[key] = lib.across_runs([x.get(key) for x in kept])
        if controls:
            f["control_followup_ttft_s"] = per_index(good(controls), "followup_ttft_s")
            f["control_followup_last_s"] = per_index(good(controls), "followup_last_s")
        f["rejected_runs"] = [x["rejected"] for x in rows + controls if x.get("rejected")]
        res["per_run"] = rows
        res["controls"] = controls
        res["status"] = "ok" if len(kept) == runs else "failed"
    except LaunchFailed as e:
        res["failures"].append(e.info)
        res["status"] = "failed"
    return write_result(res)


def kv_pool(log):
    """The pool this start got, from its own log: vLLM prints 'reserved X GiB' for a pinned pool
    (gpu_worker.py:549) and 'Available KV cache memory' only for a profiled one (:641)."""
    info = lib.parse_startup_log(log)
    want = round(POOL_BYTES / 2**30, 2)        # format_gib's rounding
    return {"requested_bytes": POOL_BYTES, "reserved_kv_cache_gib": info["reserved_kv_cache_gib"],
            "available_kv_cache_gib": info["available_kv_cache_gib"],
            "kv_cache_tokens": info["kv_cache_tokens"], "capacity_line": info["capacity_line"],
            "attention_backend": info["attention_backend"],
            "pinned": info["reserved_kv_cache_gib"] == want and info["available_kv_cache_gib"] is None}


# ---------------------------------------------------------------------------------------
# cascade: 16 sessions on one shared prefix, cascade attention off then on
# ---------------------------------------------------------------------------------------

CHAT_HEAD = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
             "assistant.<|im_end|>\n<|im_start|>user\nShared repository context:\n")


def planted_facts(n, seed=7):
    """n (key, 7-digit value, depth) facts, deterministic; session s is asked for fact s."""
    import random
    rng = random.Random(seed)
    words = ["amber", "basalt", "cobalt", "delta", "ember", "fjord", "garnet", "harbor"]
    return [(f"{words[k % len(words)]}-{10 + k}", str(rng.randint(1_000_000, 9_999_999)),
             round((k + 0.5) / n, 4)) for k in range(n)]


def question(key):
    return (f"\n\nWhat is the rollback code for region {key}? Answer with the number only."
            "<|im_end|>\n<|im_start|>assistant\n")


def cascade_once(eng, prompts, facts, C, r, shared, outside=None):
    """One run of len(prompts) sessions; with `outside`, a request that shares nothing joins."""
    wait_idle(eng.url)
    t0 = time.monotonic() + 0.1
    jobs = [(0.0, dict(prompt_ids=p, max_tokens=C, tag=f"s{i}")) for i, p in enumerate(prompts)]
    if outside is not None:
        jobs.append((float(val("outside_after_s")), dict(prompt_ids=outside, max_tokens=C,
                                                          cache_salt=uuid.uuid4().hex, tag="outside")))
    recs = stagger_send(eng, jobs, t0)
    ss = [x for x in recs if x["tag"] != "outside"]
    late = [lib.late_gap(x, int(val("late_tokens"))) for x in ss if x["chunk_times"]]
    nums = [lib.request_numbers(x) for x in ss]
    row = {"run": r, "sessions": len(ss),
           "late_gap_ms": ms_(statistics.median(late)) if late else None,
           "tpot_p99_ms": ms_(lib.percentile([n["tpot"] for n in nums], 99)),
           "recovered": sum(lib.recovered(x["text"], facts[i][1]) for i, x in enumerate(ss)),
           "answers": [x["text"][:40] for x in ss]}
    bad = check_cached(ss, shared) + [x["error"] for x in recs if x["error"]]
    if outside is not None:
        o = next(x for x in recs if x["tag"] == "outside")
        if o["chunk_times"]:
            all_started = max(x["chunk_times"][0] for x in ss if x["chunk_times"])
            during = [g for x in ss for g in lib.gaps_between(x, o["chunk_times"][0], o["chunk_times"][-1])]
            before = [g for x in ss for g in lib.gaps_between(x, all_started, o["send_t"])]
            row["gap_with_outside_ms"] = ms_(lib.percentile(during, 50))
            row["gap_before_outside_ms"] = ms_(lib.percentile(before, 50))
            row["outside_cached_tokens"] = o.get("cached_tokens")
    row["rejected"] = "; ".join(bad) if bad and r >= 0 else None
    row["requests"] = [slim(x) for x in recs]
    return row


def cmd_cascade(dry, runs):
    n, T = int(val("cascade_sessions")), int(val("cascade_tail_tokens"))
    P, C, cliff = int(val("prefix_tokens")), int(val("completion_tokens")), int(val("cascade_cliff_sessions"))
    servers = [("off", BASE + PINNED), ("on", BASE + PINNED + CASCADE_ON)]
    if dry:
        for tag, flags in servers:
            print(f"[cascade {tag}] " + shlex.join(Engine(f"cascade-{tag}", flags).command()))
        print(f"[cascade] {n} sessions: a {P:,}-token chat-wrapped prefix with {n} planted facts, "
              f"{T:,}-token tails, each asks for its fact; 1 discarded run, then {runs} on each server")
        print(f"[cascade on] then one run with a {val('outside_prompt_tokens'):,}-token request that "
              f"shares nothing, sent {val('outside_after_s')} s in, and one run of {cliff} sessions")
        return 0
    res = new_result("cascade")
    facts = planted_facts(n)
    res["fields"]["facts"] = [{"key": k, "value": v, "depth": d} for k, v, d in facts]
    ok = True
    for tag, flags in servers:
        out = {"config_probe": probe_config(flags)}     # before the start: the card is empty
        try:
            with Engine(f"cascade-{tag}", flags) as eng:
                attach(res, eng)
                out["kv_pool"] = kv_pool(eng.log_text())
                if not out["kv_pool"]["pinned"]:
                    raise LaunchFailed({"reason": "no pinned-pool line in the start's log",
                                        "server_command": eng.cmd})
                tok = Tokens(eng.url)
                prefix = tok.with_facts(P, CHAT_HEAD, facts)
                prompts = [prefix + tok.make(T, f"Session {s} working notes:\n", 97 * (s + 1))
                           + tok.h(question(facts[s][0])) for s in range(n)]
                lib.stream_request(eng.url, MODEL, prompts[0], 1, tag="warm-0")
                concurrent([lambda p=p: lib.stream_request(eng.url, MODEL, p, 1, tag="warm")
                            for p in prompts[1:]])
                rows = timed_runs(runs, lambda r: cascade_once(eng, prompts, facts, C, r, P + T))
                kept = good(rows)
                out.update({k: lib.across_runs([x[k] for x in kept])
                            for k in ("late_gap_ms", "tpot_p99_ms", "recovered")})
                out["runs"] = rows
                ok = ok and len(kept) == runs
                if tag == "on":
                    outside = tok.make(int(val("outside_prompt_tokens")), "Unrelated request:\n", 5)
                    out["with_outside"] = cascade_once(eng, prompts, facts, C, 0, P + T, outside=outside)
                    out["cliff"] = cascade_once(eng, prompts[:cliff], facts, C, 0, P + T)
        except LaunchFailed as e:
            res["failures"].append(e.info)
            ok = False
        res["fields"][tag] = out
    on, off = res["fields"].get("on", {}), res["fields"].get("off", {})
    res["fields"]["step_off_ms"] = (off.get("late_gap_ms") or {}).get("median")
    res["fields"]["step_on_ms"] = (on.get("late_gap_ms") or {}).get("median")
    res["fields"]["step_with_outside_ms"] = (on.get("with_outside") or {}).get("gap_with_outside_ms")
    res["fields"]["step_at_cliff_ms"] = (on.get("cliff") or {}).get("late_gap_ms")
    res["notes"].append("vLLM 0.30.0 logs nothing when a step uses cascade attention; the step time "
                        "and the planted facts are the evidence. The outside and cliff runs are single runs.")
    res["status"] = "ok" if ok else "failed"
    return write_result(res)


# ---------------------------------------------------------------------------------------
# summary and report: computed from the result files, nothing measured here
# ---------------------------------------------------------------------------------------

def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def median_of(res, *path):
    x = res
    for k in path:
        if not isinstance(x, dict) or k not in x:
            return None
        x = x[k]
    return x.get("median") if isinstance(x, dict) else x


def operating_point(sweep_fields, target_ms):
    """The largest number of sessions whose TPOT p99 (median of the runs) holds the target."""
    best = None
    for k in sorted((k for k in sweep_fields if k.isdigit()), key=int):
        p99 = median_of(sweep_fields, k, "tpot_p99_ms")
        if p99 is not None and p99 <= target_ms:
            best = int(k)
    return best


def multiple_inside_target(fields, target_ms):
    """Decode throughput at the largest point inside the target over throughput at 1 session."""
    op = operating_point(fields, target_ms)
    one, top = median_of(fields, "1", "decode_tokens_per_s"), median_of(fields, str(op), "decode_tokens_per_s")
    return {"sessions": op, "multiple": top / one if op and one and top else None}


WEIGHT_BYTES = 7.6e9          # the FP8 weights a step streams (chapter 5, 5.1.1)


def bandwidth_reading(fields, context_tokens):
    """Bytes a step reads (weights once, each session's cache) over the measured step, in GB/s."""
    out = {}
    for k, v in fields.items():
        if k.isdigit() and median_of(fields, k, "late_gap_ms"):
            step = median_of(fields, k, "late_gap_ms") / 1000
            out[k] = round((WEIGHT_BYTES + int(k) * context_tokens * int(val("bytes_per_token"))) / step / 1e9, 1)
    return out


def shared_prefix_readings(fields):
    """Which of the plan's two rate readings the shared-prefix sweep follows: mean error in ms."""
    cache = (int(val("prefix_tokens")) + int(val("tail_tokens"))) * int(val("bytes_per_token"))
    pts = [(int(k), median_of(fields, k, "late_gap_ms")) for k in fields if k.isdigit()]
    pts = [(n, s) for n, s in pts if s]
    one = [abs((WEIGHT_BYTES + n * cache) / 237e9 * 1e3 - s) for n, s in pts]
    two = [abs((WEIGHT_BYTES / 222e9 + n * cache / 254e9) * 1e3 - s) for n, s in pts]
    return {"mean_error_ms_237": statistics.mean(one) if one else None,
            "mean_error_ms_222_and_254": statistics.mean(two) if two else None}


def cmd_summary(dry):
    names = [n for n in ORDER if n != "summary"]
    if dry:
        print("[summary] reads " + ", ".join(f"results/{n}.json" for n in names) + "; no GPU")
        return 0
    rs = {n: r for n in names if (r := load(n))}
    price, target = float(val("price_per_hour_usd")), float(val("tpot_target_p99_ms"))
    res = new_result("summary")
    f = res["fields"]
    fl = {n: (rs.get(n) or {}).get("fields", {}) for n in names}
    op = operating_point(fl["sweepshared"], target)
    f["operating_point_sessions"] = op
    f["short_prompt_multiple"] = multiple_inside_target(fl["sweepshort"], target)
    f["shared_prefix_multiple"] = multiple_inside_target(fl["sweepshared"], target)
    f["dollars_per_million"] = {n: {k: v.get("dollars_per_million_output_tokens")
                                    for k, v in fl[n].items() if k.isdigit()}
                                for n in ("sweepshort", "sweep32k", "sweepshared")}
    f["dollars_per_million_at_operating_point"] = (f["dollars_per_million"]["sweepshared"].get(str(op))
                                                   if op else None)
    dop = f["dollars_per_million_at_operating_point"]
    f["dollars_per_million_card_idle_half_the_day"] = 2 * dop if dop else None
    paste_s = median_of(fl["runA"], "paste_ttft_s")
    f["paste_card_dollars"] = price * paste_s / 3600 if paste_s else None
    f["price_basis"] = "decode only, warm sessions; the paste's card time priced beside it"
    f["bandwidth_gb_s"] = {
        "sweepshort": bandwidth_reading(fl["sweepshort"], int(val("sweepshort_prompt_tokens")) + 90),
        "sweep32k": bandwidth_reading(fl["sweep32k"], 32768 - 90),
        "sweepshared": bandwidth_reading(fl["sweepshared"], int(val("prefix_tokens")) + int(val("tail_tokens")) + 140)}
    f["shared_prefix_rate_readings"] = shared_prefix_readings(fl["sweepshared"])
    f["replay"] = {n: {"first_token_s": {k: v.get("median") for k, v in fl[n].get("followup_ttft_s", {}).items()},
                       "last_token_s": {k: v.get("median") for k, v in fl[n].get("followup_last_s", {}).items()},
                       "burst_end_s": median_of(fl[n], "burst_end_s"),
                       "paste_ttft_s": median_of(fl[n], "paste_ttft_s"),
                       "gap_during_paste_p50_ms": median_of(fl[n], "gap_during_paste_p50_ms")}
                   for n in ("runA", "runB", "runC")}
    f["mid_gap_during_paste_ms"] = {n: median_of(fl[n], "mid_gap_during_paste_ms") for n in ("runA-mid", "runB-mid")}
    f["cascade"] = {k: fl["cascade"].get(k) for k in ("step_off_ms", "step_on_ms", "step_with_outside_ms",
                                                      "step_at_cliff_ms")}
    f["cascade"]["recovered_off"] = median_of(fl["cascade"], "off", "recovered")
    f["cascade"]["recovered_on"] = median_of(fl["cascade"], "on", "recovered")
    st = fl["static"]
    f["batcher_check"] = {"predicted": st.get("batcher_finish_order"),
                          "measured": st.get("continuous_finish_orders"),
                          "consistent": batcher_consistent(st)}
    f["matches_chapter_5"] = fl["sweepshort"].get("matches_chapter_5")
    f["baseline_fields"] = baseline_fields(fl, dop, op)
    res["environment"] = {n: r.get("environment") for n, r in rs.items()}
    missing = [n for n in names if n not in rs]
    if missing:
        res["notes"].append("missing results: " + ", ".join(missing))
    res["status"] = "ok" if rs else "failed"
    return write_result(res)


def batcher_consistent(static_fields):
    """True when every measured continuous run finishes answers in an order the batcher allows:
    an answer the batcher finishes strictly earlier must not finish later on the card."""
    lengths = [int(x) for x in val("static_answer_lengths")]
    reqs = [batcher.Request(str(i), 1, n) for i, n in enumerate(lengths)]   # warm prompts
    batcher.run(reqs, max_seqs=int(val("static_batch")))
    last = {int(r.name): r.last_step for r in reqs}
    orders = static_fields.get("continuous_finish_orders") or []
    if not orders:
        return None
    for order in orders:
        pos = {k: i for i, k in enumerate(order)}
        for a in last:
            for b in last:
                if last[a] < last[b] and pos[a] > pos[b]:
                    return False
    return True


def baseline_fields(fl, dop, op):
    return {"followup_ttft_s_threshold_off": median_of(fl["runA"], "followup_ttft_s", "0"),
            "followup_ttft_s_threshold_on": median_of(fl["runB"], "followup_ttft_s", "0"),
            "followup_sent_after_paste_s": val("followup_offsets_s")[0],
            "operating_point_sessions": op,
            "dollars_per_million_output_tokens_at_operating_point": dop}


def cmd_report(dry):
    if dry:
        print("[report] reads results/summary.json, prints the two numbers, writes key chapter_7 "
              f"into {rel(ms.BASELINE)}")
        return 0
    s = load("summary")
    if not s or s.get("status") != "ok":
        print("results/summary.json is missing or not ok; run `python run.py summary` first")
        return 1
    b = s["fields"]["baseline_fields"]
    print(f"follow-up sent {b['followup_sent_after_paste_s']} s after a 32k paste, time to first token:")
    print(f"  threshold off  {b['followup_ttft_s_threshold_off']} s")
    print(f"  threshold on   {b['followup_ttft_s_threshold_on']} s")
    print(f"operating point: {b['operating_point_sessions']} sessions, "
          f"${b['dollars_per_million_output_tokens_at_operating_point']} per million output tokens")
    ms.write_baseline({"chapter_7": {**b, "run": s.get("started_utc")}})
    return 0


# ---------------------------------------------------------------------------------------
# Validation and the entry point
# ---------------------------------------------------------------------------------------

def check_layout():
    """Every block count the plan relies on, checked against the pinned pool."""
    b = lambda n: lib.blocks(n, BLOCK)  # noqa: E731
    P, T, F, C = (int(val(k)) for k in ("prefix_tokens", "tail_tokens", "followup_new_tokens",
                                        "completion_tokens"))
    pool, problems = int(val("pool_blocks")), []
    replay = b(P) + int(val("sessions")) * b(T + F + C) + b(int(val("paste_tokens")) + int(val("paste_max_tokens")))
    cascade = b(P) + int(val("cascade_sessions")) * b(int(val("cascade_tail_tokens")) + F + C)
    for what, need, cap in [
            ("replay: prefix, 4 sessions and the paste", replay, pool),
            ("cascade: prefix, 16 sessions and the outside request",
             cascade + b(int(val("outside_prompt_tokens")) + C), pool),
            ("sweepshared at its largest point",
             b(P) + max(val("sweepshared_points")) * b(T + F + C), int(val("profiled_pool_tokens")) // BLOCK),
            ("sweep32k at its largest point",
             max(val("sweep32k_points")) * b(int(val("sweep32k_prompt_tokens")) + C),
             int(val("profiled_pool_tokens")) // BLOCK),
            ("sweepshort at its largest point",
             max(val("sweepshort_points")) * b(int(val("sweepshort_prompt_tokens")) + C),
             int(val("profiled_pool_tokens")) // BLOCK),
            ("the pinned pool", pool, int(val("profiled_pool_tokens")) // BLOCK)]:
        if need > cap:
            problems.append(f"{what}: {need:,} blocks against {cap:,}")
    for what, n in [("follow-up", P + T + F + C), ("paste", int(val("paste_tokens")) + int(val("paste_max_tokens"))),
                    ("32k sweep", int(val("sweep32k_prompt_tokens")) + C)]:
        if n > 131072:
            problems.append(f"{what}: {n:,} tokens with its answer exceeds --max-model-len 131,072")
    return problems


def validate():
    """Config checks that need no GPU: blocks fit, lengths fit, flags exist in vLLM 0.30.0."""
    problems = check_layout()
    for flags in [*REPLAY.values(), BASE + PINNED + CASCADE_ON, ["--max-num-seqs", "1"]]:
        for fl in flags:
            if fl.startswith("--") and fl not in FLAGS_FROM_SOURCE:
                problems.append(f"flag {fl} is not in FLAGS_FROM_SOURCE")
    for k in SWEEPS.values():
        pts = val(k)
        if pts != sorted(pts) or not all(isinstance(x, int) and x > 0 for x in pts) or pts[0] != 1:
            problems.append(f"{k} must be increasing positive integers starting at 1")
    if int(val("runs")) < 1:
        problems.append("runs must be at least 1")
    return problems


def dispatch(name, dry, runs, cap=None):
    if name == "launches":
        return cmd_launches(dry)
    if name in SWEEPS:
        return cmd_sweep(name, dry, runs)
    if name == "static":
        return cmd_static(dry, runs)
    if name.startswith("run"):
        return cmd_replay(name, dry, runs, cap)
    if name == "cascade":
        return cmd_cascade(dry, runs)
    if name == "summary":
        return cmd_summary(dry)
    if name == "report":
        return cmd_report(dry)
    raise SystemExit(f"unknown subcommand {name}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--list" in argv:
        print("\n".join(ORDER))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("subcommand", choices=ORDER + EXTRA + ["all"])
    ap.add_argument("--dry-run", action="store_true", help="print commands and checks; no GPU")
    ap.add_argument("--runs", type=int, default=RUNS_DEFAULT, help="timed runs (default: traffic.json)")
    ap.add_argument("--cap", type=int, help="runC's --max-num-seqs; default: the operating point "
                    "results/sweepshared.json gives")
    a = ap.parse_args(argv)
    problems = validate()
    if problems:
        for p in problems:
            print("CONFIG ERROR:", p)
        return 2
    names = ORDER if a.subcommand == "all" else [a.subcommand]
    worst = 0
    for name in names:
        banner(name)
        try:
            rc = dispatch(name, a.dry_run, a.runs, a.cap)
        except Exception as e:  # noqa: BLE001 - one failed measurement must not stop the rest
            rc = 1
            if not a.dry_run:
                res = new_result(name)
                res["status"] = "failed"
                res["failures"].append({"reason": f"{type(e).__name__}: {e}"})
                write_result(res)
            else:
                print(f"[{name}] dry run failed: {type(e).__name__}: {e}")
        worst = max(worst, rc)
        if name == "sweepshort" and a.subcommand == "all" and not a.dry_run:
            m = ((load("sweepshort") or {}).get("fields") or {}).get("matches_chapter_5") or {}
            if not m.get("all_within"):
                print("STOP: sweepshort is more than 10 percent off chapter 5's steps at 1, 4 or 16 "
                      "(plan, surprise 5). Find out why before running anything else.")
                return 3
    if a.dry_run:
        print("config checks: OK (blocks and lengths fit, every flag is in vLLM 0.30.0's source)")
    return worst


if __name__ == "__main__":
    sys.exit(main())
