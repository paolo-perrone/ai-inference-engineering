#!/usr/bin/env python3
"""Chapter 8's measurements, one subcommand each, run on one L4 before the chapter is drafted.

  python run.py --list              the ids in the order to run them; m01 first and alone
  python run.py m04 --dry-run       every command and prompt size, no GPU, no engine needed
  python run.py m01                 one measurement; writes results/m01.json
  python run.py report              predicted beside measured, and the win into baseline.json

Pinned by default and changeable by flag: vLLM 0.30.0, SGLang 0.5.20, TensorRT-LLM 1.2.1,
Qwen/Qwen2.5-7B-Instruct with FP8 weights and the cache in bf16 at 131,072 tokens. Every
timing is the median of 5 runs, with the spread beside it. m01 decides the rest: m04 reads
its pools, how each engine takes token ids, reports cached tokens and empties its cache.
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import engines as E  # noqa: E402
from engines import Config  # noqa: E402
import prompts  # noqa: E402  chapter 6's corpus and needle helpers
import radix  # noqa: E402
import session as S  # noqa: E402

ORDER = ["m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08"]
TITLES = {
    "m01": "each engine's start at 131,072: pool, backend, runner, chunk, ids, cache report, reset",
    "m02": "agent A's warm turn by stage: 50 and 875 new tokens, tokenizers, 4 and 8 vCPUs",
    "m03": "chapter 5's server with suffix decoding on, off, and off with V1 forced",
    "m04": "the 6-turn session on each engine at one pool, then vLLM with a 14 GiB host tier",
    "m05": "one warm 128k decode step and a 2,048-token prefill slice by kernel; the plugin",
    "m06": "adapters: the pool, the cache key, TPOT with and without",
    "m07": "sleep and wake at level 1: host memory held and the first turn after the wake",
    "m08": "the 7B beside Qwen2.5-Coder-1.5B on one card: both starts and both steps",
}
# The plan's L4 minutes, with its arithmetic in plan.md, "Measurements the draft needs".
MINUTES = {"m01": 60, "m02": 34, "m03": 35, "m04": 128, "m05": 15, "m06": 47, "m07": 13,
           "m08": 21}
# The plan's predictions, written before the run; report prints each beside its measure.
PREDICTIONS = {
    "m01": "vLLM 206,704 tokens, FLASH_ATTN, V2; SGLang starts, flashinfer, 4,096-token "
           "chunks; TensorRT-LLM not predicted",
    "m02": "tokenizer about 0.37 s at both lengths, hashing 0.01; the card 0.15 to 0.3 s for "
           "50 new tokens and about 1.0 s for 875; Rust tokenizer about 0.02 s",
    "m03": "on: V1, no overlap, pool 195,632; off: V2, overlap, 206,704; V1 forced: TPOT "
           "within 3 percent of V2 at a batch of 1",
    "m04": "vLLM cached 0, 128,048, 2,048, 80,512, 80,048, 80,288 (48.2%), waits 85, 0.3, "
           "85, 47, 47, 47 s, 311 in all; SGLang 0, 128,050, 2,048, 77,824, 79,872, 77,824 "
           "(47.5%); 14 GiB tier: turns 4 to 6 about 1 s, 173 in all",
    "m05": "decode step at 79 percent of its 50.3 ms floor; cold 128k prefill 2.5 times its "
           "35.6 s floor; the plugin starts, stays on V2 and holds the step",
    "m06": "a rank-16 slot under 1 percent of the pool; adapter A first 0 cached, again warm, "
           "B 0, A after B about 78,000; TPOT 3 to 10 percent longer",
    "m07": "level 1 wake under 1 s, 8.7 to about 15 GB of host memory; the next 128k turn "
           "cold, 85 to 90 s",
    "m08": "both start with about 1 GB to spare; the 7B keeps its session; each step "
           "lengthens while the other decodes",
}
RUNS = 5
HOST_TIER_GIB = 14
HOST_TIER_NEEDS_GIB = 32
SMALL_INSTANCE_GIB = 16                 # g6.xlarge and g2-standard-4
LENGTHS = (50, 875)
EXPECTED_VLLM = [0, 128_048, 2_048, 80_512, 80_048, 80_288]
EXPECTED_SGLANG = [0, 128_050, 2_048, 77_824, 79_872, 77_824]


# ------------------------------------------------------------------ results and the run log

def write_result(name, result):
    E.RESULTS.mkdir(parents=True, exist_ok=True)
    path = E.RESULTS / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_result(name):
    path = E.RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def host():
    """The host beside the card: processor, vCPUs, memory. Read from /proc on Linux."""
    out = {"vcpus": os.cpu_count(), "cpu_model": None, "mem_total_gib": None}
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                out["cpu_model"] = line.split(":", 1)[1].strip()
                break
        out["mem_total_gib"] = round(meminfo("MemTotal") / 2**30, 2)
    except OSError:
        pass
    return out


def meminfo(key):
    for line in open("/proc/meminfo", encoding="utf-8"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return None


class Log:
    """What every result carries: the commands run, the host, the card, the versions."""

    def __init__(self, sub, a):
        self.data = {"subcommand": sub, "argv": sys.argv, "started_utc": E.stamp(),
                     "versions": versions(a), "commands": []}

    def command(self, argv, env=None, note=None):
        self.data["commands"].append({"argv": argv, "env": env or {}, "note": note,
                                      "shell": E.quote(argv)})

    def finish(self):
        self.data["finished_utc"] = E.stamp()
        self.data["host"] = host()
        try:
            self.data["environment"] = E.ch06.environment()
        except Exception as e:  # noqa: BLE001  no card on this machine
            self.data["environment"] = {"error": repr(e)}
        return self.data


def versions(a):
    return {"vllm": a.vllm, "sglang": a.sglang, "trtllm": a.trtllm}


def med(values):
    return E.ch06.median_spread(values)


# ------------------------------------------------------------------ configurations

def model_for(engine, a):
    """vLLM takes YaRN as an override; SGLang and TensorRT-LLM read it from config.json,
    so they serve the copy `prepare` writes, and TensorRT-LLM the FP8 checkpoint of it."""
    if engine == "vllm":
        return E.MODEL
    if engine == "sglang":
        return str(a.yarn_dir)
    return str(a.trtllm_dir)


def adapters(a):
    bins = {"vllm": a.vllm_bin, "sglang": a.sglang_bin, "trtllm": a.trtllm_bin}
    return {name: E.adapter(name, versions(a), bins) for name in E.ADAPTERS}


def show(ad, c):
    argv, env = ad.command(c, 8000)
    if c.cpus:
        argv = ["taskset", "-c", c.cpus] + argv
    pre = " ".join(f"{k}={v}" for k, v in env.items())
    print(f"  [{c.name}] {pre + ' ' if pre else ''}{E.quote(argv)}")


def two_starts(ad, c, log, a, body):
    """Control 4: every server starts twice; the second start is the one measured.
    `body(url, log_path)` runs inside the second start and returns what it measured."""
    if a.dry_run:
        show(ad, c)
        return None
    first = Config(**{**c.__dict__, "name": c.name + "-first"})
    try:
        with E.serving(ad, first, log):
            pass
    except E.StartFailed as e:
        return {"started": False, "parsed": e.info}
    try:
        with E.serving(ad, c, log) as (url, log_path):
            out = body(url, log_path) or {}
            out["parsed"] = E.parsed_log(ad, log_path)
            out["started"] = True
            return out
    except E.StartFailed as e:
        return {"started": False, "parsed": e.info}


def tokens(a):
    tok = prompts.Tokens(E.MODEL, allow_estimate=a.dry_run)
    root = prompts.vllm_source_root(a.corpus_root)
    if (root is None or not root.exists()) and not a.dry_run:
        raise SystemExit("cannot find the installed vllm package's source; pass --corpus-root")
    return tok, root


def turns_or_shape(a):
    tok, root = tokens(a)
    if tok.exact and root is not None:
        return S.build(tok, root), tok, root
    return S.build(prompts.Tokens(None), None), tok, root


# ------------------------------------------------------------------ m01, the probe

def m01(a):
    log = Log("m01", a)
    out = {"engines": {}}
    tok, root = tokens(a)
    for name in a.engines:
        ad = adapters(a)[name]
        c = Config(f"m01-{name}", engine=name, model=model_for(name, a))

        def checks(url, log_path, ad=ad, c=c):
            r = {}
            short = list(range(1000, 3048))           # 2,048 ids, any real token ids
            if tok.exact:
                short = prompts.filler(tok, root, 2_048)
            try:
                one = ad.request(url, short, c, max_tokens=8)
                r["takes_token_ids"] = one.get("prompt_tokens") in (len(short), None)
                r["prompt_tokens_reported"] = one.get("prompt_tokens")
                two = ad.request(url, short, c, max_tokens=8)
                r["reports_cached_tokens"] = two.get("cached_tokens") is not None
                r["cached_on_repeat"] = two.get("cached_tokens")
                r["reset_call"] = ad.reset(url)
                three = ad.request(url, short, c, max_tokens=8)
                r["cached_after_reset"] = three.get("cached_tokens")
                r["reset_empties_cache"] = bool(r["reset_call"]) and three.get("cached_tokens") == 0
            except Exception as e:  # noqa: BLE001  an engine that refuses ids is a result
                r["request_error"] = repr(e)
                r["takes_token_ids"] = False
            if tok.exact:
                trial = prompts.needle_trials(tok, root, E.MAX_LEN, 1)[0]
                got = ad.request(url, trial["prompt"], c, max_tokens=prompts.NEEDLE_ANSWER_TOKENS)
                r["planted_fact"] = {"recovered": prompts.recovered(got["text"], trial["value"]),
                                     "prompt_tokens": trial["prompt_tokens"],
                                     "answer": got["text"][:120]}
            return r

        res = two_starts(ad, c, log, a, checks)
        if res is not None:
            p = res.get("parsed") or {}
            res["summary"] = {k: p.get(k) for k in ("pool_tokens", "attention_backend",
                                                     "runner", "prefill_chunk",
                                                     "first_error_line")}
            out["engines"][name] = res
    if a.dry_run:
        return {"dry_run": True}
    pools = [e["summary"]["pool_tokens"] for e in out["engines"].values()
             if e.get("started") and e["summary"].get("pool_tokens")]
    out["m04_pool_tokens"] = min(pools) if pools else None
    out["run_log"] = log.finish()
    return out


def m01_engine(name):
    r = (read_result("m01") or {}).get("engines", {}).get(name) or {}
    return r


# ------------------------------------------------------------------ m02, the warm turn

def host_stages(turn_ids, tok, cpus):
    """The tokenizer and the block hashing, timed on this host with the engine's own code.

    Pinned to `cpus` like the server. The tokenizer is Hugging Face's fast tokenizer, then
    fastokens if installed. Hashing is vLLM 0.30.0's own hash_block_tokens with sha256 over
    16-token blocks (vllm/v1/core/kv_cache_utils.py, vllm/utils/hashing.py).
    """
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(x) for x in cpus.split(",")})
    text = tok.tok.decode(turn_ids)
    out = {"characters": len(text)}
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        tok.tok.encode(text, add_special_tokens=False)
        times.append(time.perf_counter() - t0)
    out["tokenizer_s"] = med(times)
    try:
        import fastokens  # noqa: F401
        from fastokens import Tokenizer as Fast   # fastokens 0.3: a drop-in BPE
        fast = Fast.from_pretrained(E.MODEL)
        times = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            fast.encode(text)
            times.append(time.perf_counter() - t0)
        out["rust_tokenizer_s"] = med(times)
    except Exception as e:  # noqa: BLE001
        out["rust_tokenizer_s"] = {"error": repr(e)}
    try:
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import hash_block_tokens
        times = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            parent = None
            for i in range(0, len(turn_ids) - 15, 16):
                parent = hash_block_tokens(sha256, parent, turn_ids[i:i + 16])
            times.append(time.perf_counter() - t0)
        out["hashing_s"] = med(times)
    except Exception as e:  # noqa: BLE001
        out["hashing_s"] = {"error": repr(e)}
    return out


class Streams:
    """4 streaming sessions decoding beside the measured turn; their token gaps are kept."""

    def __init__(self, ad, url, c, ids, n=4):
        self.ad, self.url, self.c, self.ids, self.n = ad, url, c, ids, n
        self.stop, self.gaps, self.threads = False, [], []

    def __enter__(self):
        def loop():
            while not self.stop:
                r = self.ad.request(self.url, self.ids, self.c, max_tokens=400)
                self.gaps.append(r.get("max_gap_ms"))
        self.threads = [threading.Thread(target=loop, daemon=True) for _ in range(self.n)]
        for t in self.threads:
            t.start()
        time.sleep(5)
        return self

    def __exit__(self, *exc):
        self.stop = True
        for t in self.threads:
            t.join(timeout=600)


def m02(a):
    log = Log("m02", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    out = {"servers": {}, "prompt_characters": None}
    servers = []
    for vcpus in (4, 8):
        cpus = E.cpu_list(vcpus) if not a.dry_run else f"<{vcpus} logical processors>"
        for tokz in ("default", "rust"):
            servers.append(Config(f"m02-{tokz}-{vcpus}vcpu", tokenizer=tokz, cpus=cpus))
    servers.append(Config("m02-ch05-suffix", suffix=True, cpus=E.cpu_list(8) if not a.dry_run
                          else "<8 logical processors>"))
    for c in servers:
        if c.cpus is None:
            out["servers"][c.name] = {"skipped": "the host has too few logical processors"}
            continue

        def body(url, log_path, c=c):
            r = {"cold_A1": ad.request(url, turns[0]["ids"], c)}
            for n in LENGTHS:
                if c.suffix and n != 50:
                    continue
                for mode in (("ids",) if c.suffix else
                             (("text",) if c.tokenizer == "rust" else ("ids", "text"))):
                    for load in (("alone",) if c.suffix else ("alone", "streams")):
                        key = f"{n}-{mode}-{load}"
                        r[key] = warm_turns(ad, url, c, turns, tok, root, n, mode, load)
            if tok.exact:
                r["host_stages"] = {n: host_stages(S.warm_turn(turns, tok, root, n), tok, c.cpus)
                                    for n in LENGTHS}
            return r

        if a.dry_run:
            show(ad, c)
            continue
        out["servers"][c.name] = two_starts(ad, c, log, a, body)
    if a.dry_run:
        for n in LENGTHS:
            print(f"  warm turn: A1's {turns[0]['tokens']:,} tokens cached, {n} new")
        return {"dry_run": True}
    out["run_log"] = log.finish()
    return out


def warm_turns(ad, url, c, turns, tok, root, n, mode, load):
    """One discarded warm-up and RUNS measured warm turns, each with its own new tokens.

    Each repeat's new tokens are a fresh slice, so no repeat finds an earlier one's. The
    engine's queue and prefill seconds are read from /metrics around each request.
    """
    rows = []
    with (Streams(ad, url, c, prompts.filler(tok, root, 4_096) if tok.exact
                  else list(range(4096))) if load == "streams" else _null()) as streams:
        for k in range(RUNS + 1):
            ids = fresh_turn(turns, tok, root, n, k)
            before = ad.metrics(url)
            if mode == "ids":
                r = ad.request(url, ids, c)
            else:
                r = ad.text_request(url, tok.tok.decode(ids), c)
            after = ad.metrics(url)
            for m in ("vllm:request_queue_time_seconds_sum", "vllm:request_prefill_time_seconds_sum"):
                b, x = E.vlog.metric(before, m), E.vlog.metric(after, m)
                r[m.split(":")[1]] = None if b is None or x is None else round(x - b, 4)
            if k:
                rows.append(r)
    res = {"ttft_s": med([r["ttft_s"] for r in rows]), "rows": rows}
    if load == "streams":
        res["stream_max_gap_ms"] = med(streams.gaps)
    return res


def fresh_turn(turns, tok, root, n, k):
    """A1's prompt and `n` new tokens; repeat `k` takes its own slice, 1,000 tokens apart,
    past everything session.build used, so no repeat finds another's new tokens."""
    start = 20_000 + k * 1_000
    src = S.Source(tok, root, "entrypoints", start + n)
    return turns[0]["ids"] + src.ids[start:start + n]


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# ------------------------------------------------------------------ m03, the fallback

def m03(a):
    log = Log("m03", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    mini = prompts.mini_prompt_ids(tok) if tok.exact else list(range(1_457))
    out = {}
    for c in (Config("m03-suffix-on", suffix=True), Config("m03-suffix-off"),
              Config("m03-suffix-off-v1", force_v1=True)):
        def body(url, log_path, c=c):
            r = {}
            for batch in (1, 2):
                rows = []
                for _ in range(RUNS):
                    rows += concurrent(ad, url, c, mini, batch)
                r[f"batch{batch}"] = {"tpot_ms": med([x["tpot_ms"] for x in rows]),
                                      "ttft_s": med([x["ttft_s"] for x in rows])}
            ad.request(url, turns[0]["ids"], c)
            r["warm_128k"] = ad.request(url, turns[1]["ids"], c)
            return r
        res = two_starts(ad, c, log, a, body)
        if res is not None:
            if c.force_v1:
                res["parsed"]["runner"] = "V1 (forced)"
            out[c.name] = res
    if a.dry_run:
        return {"dry_run": True}
    out["run_log"] = log.finish()
    return out


def concurrent(ad, url, c, ids, n):
    rows, threads = [], []
    for _ in range(n):
        t = threading.Thread(target=lambda: rows.append(ad.request(url, ids, c)))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    return rows


# ------------------------------------------------------------------ m04, the session

def m04(a):
    log = Log("m04", a)
    turns, tok, root = turns_or_shape(a)
    m01r = read_result("m01") or {}
    pool = a.pool or m01r.get("m04_pool_tokens") or radix.POOL
    out = {"pool_tokens": pool, "pool_source": "--pool" if a.pool else
           ("results/m01.json" if m01r.get("m04_pool_tokens") else "the plan's 206,704"),
           "prompt_sha": [t["sha"] for t in turns], "engines": {}}
    for name in a.engines:
        probe = m01_engine(name)
        if probe and not probe.get("started"):
            out["engines"][name] = {"skipped": "did not start in m01",
                                    "why": (probe.get("summary") or {}).get("first_error_line")}
            continue
        ad = adapters(a)[name]
        c = Config(f"m04-{name}", engine=name, model=model_for(name, a), pool_tokens=pool)
        res = session_runs(ad, c, log, a, turns, probe)
        if res is not None:
            out["engines"][name] = res
    if "vllm" in a.engines:
        c = Config("m04-vllm-tier14", pool_tokens=pool, offload_gib=HOST_TIER_GIB)
        mem = host().get("mem_total_gib")
        if not a.dry_run and mem is not None and mem < HOST_TIER_NEEDS_GIB:
            out["vllm_host_tier"] = {"skipped": f"the host has {mem} GiB; the 14 GiB tier needs "
                                                f"{HOST_TIER_NEEDS_GIB} or more"}
        else:
            res = session_runs(adapters(a)["vllm"], c, log, a, turns, m01_engine("vllm"),
                               external=True)
            if res is not None:
                out["vllm_host_tier"] = res
    if a.dry_run:
        print(f"  pool {pool:,} tokens ({out['pool_source']}); turns "
              + ", ".join(f"{t['turn']} {t['tokens']:,}" for t in turns))
        return {"dry_run": True}
    out["run_log"] = log.finish()
    return out


def session_runs(ad, c, log, a, turns, probe, external=False):
    """RUNS passes of the 6 turns. Between passes the cache is emptied by the engine's own
    reset when m01 showed it works (control 7), and by a restart when it did not."""
    resets = bool((probe or {}).get("reset_empties_cache"))

    def one_pass(url):
        rows = []
        for t in turns:
            r = ad.request(url, t["ids"], c)
            rows.append({"turn": t["turn"], "prompt_tokens": t["tokens"],
                         "reported_prompt_tokens": r.get("prompt_tokens"),
                         "cached_tokens": r.get("cached_tokens"), "ttft_s": r["ttft_s"],
                         "tpot_ms": r.get("tpot_ms"), "completion_tokens": r.get("completion_tokens")})
        return rows

    def body(url, log_path):
        passes = []
        for k in range(RUNS):
            if k and resets:
                ad.reset(url, external=external)
            passes.append(one_pass(url))
            if not resets and k < RUNS - 1:
                break                       # restarts handled below
        return {"passes": passes, "emptied_by": "reset" if resets else "restart"}

    if a.dry_run:
        show(ad, c)
        return None
    res = two_starts(ad, c, log, a, body)
    while res.get("started") and len(res["passes"]) < RUNS:
        with E.serving(ad, Config(**{**c.__dict__, "name": f"{c.name}-r{len(res['passes'])}"}),
                       log) as (url, _):
            res["passes"].append(one_pass(url))
    if res.get("started"):
        res["summary"] = summarize_session(res["passes"])
    return res


def summarize_session(passes):
    turns = [p["turn"] for p in passes[0]]
    per = {}
    for i, t in enumerate(turns):
        per[t] = {"cached_tokens": med([p[i]["cached_tokens"] for p in passes]),
                  "ttft_s": med([p[i]["ttft_s"] for p in passes]),
                  "prompt_tokens": passes[0][i]["prompt_tokens"]}
    cached = [per[t]["cached_tokens"]["median"] for t in turns]
    prompt = sum(per[t]["prompt_tokens"] for t in turns)
    waits = [per[t]["ttft_s"]["median"] for t in turns]
    out = {"turns": per,
           "hit_rate": round(sum(c or 0 for c in cached) / prompt, 4) if None not in cached
           else None,
           "total_wait_s": round(sum(waits), 2),
           "fit": fit_prefill([(per[t]["prompt_tokens"] - (per[t]["cached_tokens"]["median"] or 0),
                                per[t]["cached_tokens"]["median"] or 0, per[t]["ttft_s"]["median"])
                               for t in turns])}
    return out


def fit_prefill(points):
    """Least squares for wait = a * new/1000 + b * ((depth + new)^2 - depth^2) / 1e6.

    The plan's 2-term curve: a linear-layer term and an attention term. vLLM 0.30.0
    exports no per-chunk time, so each turn is one point: its new tokens, the depth they
    start at, and its time to first token.
    """
    rows = [(n / 1000, ((d + n) ** 2 - d ** 2) / 1e6, w) for n, d, w in points if w is not None]
    if len(rows) < 2:
        return None
    sxx = sum(x * x for x, _, _ in rows)
    sxy = sum(x * y for x, y, _ in rows)
    syy = sum(y * y for _, y, _ in rows)
    sxw = sum(x * w for x, _, w in rows)
    syw = sum(y * w for _, y, w in rows)
    det = sxx * syy - sxy * sxy
    if not det:
        return None
    lin, sq = (sxw * syy - syw * sxy) / det, (syw * sxx - sxw * sxy) / det
    return {"linear_s_per_1k": round(lin, 4), "squared_s_per_1k2": round(sq * 1000, 6),
            "at_131072_cold_s": round(lin * 131.072 + sq * 131.072 ** 2, 1)}


# ------------------------------------------------------------------ m05, beneath the engine

def m05(a):
    log = Log("m05", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    trace_dir = E.RESULTS / "m05-trace"
    out = {}

    def profiled(url, log_path):
        ad.request(url, turns[0]["ids"], Config("x"))           # cache A1, unprofiled
        extra = (prompts.filler(tok, root, 2_048) if tok.exact else list(range(2_048)))
        E.post(url + "/start_profile", {})
        r = ad.request(url, turns[0]["ids"] + extra, Config("x"), max_tokens=8)
        E.post(url + "/stop_profile", {})
        time.sleep(20)                                           # the trace is written after stop
        return {"slice_and_steps": r, "kernels": kernel_table(trace_dir)}

    c = Config("m05-profile", profile_dir=str(trace_dir))
    out["profile"] = two_starts(ad, c, log, a, profiled)
    mini = prompts.mini_prompt_ids(tok) if tok.exact else list(range(1_457))

    def steps(url, log_path):
        ad.request(url, turns[0]["ids"], Config("x"))
        return {"warm_128k_step": ad.request(url, turns[1]["ids"], Config("x")),
                "mini": med([ad.request(url, mini, Config("x"))["tpot_ms"] for _ in range(RUNS)])}

    if a.dry_run:
        print(f"  pip install -e {HERE.parent / 'beneath'}   # the plugin, once")
    out["plugin"] = two_starts(ad, Config("m05-plugin", attention_backend="CUSTOM"), log, a, steps)
    if a.dry_run:
        return {"dry_run": True}
    out["floors"] = {"decode_step_ms": round(15.1e9 / 300e9 * 1000, 1),
                     "cold_prefill_s": round(3448 / 121 + 1712 / 242, 1),
                     "source": "the plan's operation counts: chapter 2's division"}
    out["run_log"] = log.finish()
    return out


def kernel_table(trace_dir, top=15):
    """Sum GPU kernel time by name from the newest torch profiler trace in `trace_dir`."""
    import gzip
    files = sorted(pathlib.Path(trace_dir).rglob("*.json*"), key=lambda p: p.stat().st_mtime)
    if not files:
        return {"error": f"no trace in {trace_dir}"}
    path = files[-1]
    raw = gzip.open(path, "rt") if path.suffix == ".gz" else open(path, encoding="utf-8")
    with raw as f:
        events = json.load(f).get("traceEvents", [])
    total = {}
    for e in events:
        if e.get("cat") == "kernel" and "dur" in e:
            total[e["name"]] = total.get(e["name"], 0) + e["dur"]
    rows = sorted(total.items(), key=lambda kv: -kv[1])[:top]
    return {"trace": str(path.relative_to(E.HERE)) if path.is_relative_to(E.HERE) else str(path),
            "top_kernels_ms": [[n, round(d / 1000, 3)] for n, d in rows],
            "kernel_ms_total": round(sum(total.values()) / 1000, 3)}


# ------------------------------------------------------------------ m06, adapters

def make_adapter(path, rank=16, seed=0):
    """A rank-16 LoRA adapter on q, k, v and o of all 28 layers, with random weights.

    The chapter needs the adapter's cost and its cache key, never its answers, so no
    training is needed. Shapes from Qwen2.5-7B's config.json: hidden 3,584, 4 KV heads of
    128. Written in the PEFT layout vLLM loads (adapter_config.json, adapter_model.safetensors).
    """
    import torch
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    shapes = {"q_proj": (3584, 3584), "k_proj": (3584, 512), "v_proj": (3584, 512),
              "o_proj": (3584, 3584)}
    tensors = {}
    for layer in range(28):
        for mod, (fan_in, fan_out) in shapes.items():
            base = f"base_model.model.model.layers.{layer}.self_attn.{mod}"
            tensors[f"{base}.lora_A.weight"] = (torch.randn(rank, fan_in, generator=g) * 0.01
                                                ).to(torch.bfloat16)
            tensors[f"{base}.lora_B.weight"] = (torch.randn(fan_out, rank, generator=g) * 0.01
                                                ).to(torch.bfloat16)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "base_model_name_or_path": E.MODEL, "r": rank, "lora_alpha": 32,
        "lora_dropout": 0.0, "bias": "none", "task_type": "CAUSAL_LM",
        "target_modules": list(shapes)}, indent=2) + "\n", encoding="utf-8")


def m06(a):
    log = Log("m06", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    paths = {"adapter-a": E.RESULTS / "adapters" / "a", "adapter-b": E.RESULTS / "adapters" / "b"}
    if not a.dry_run:
        for i, p in enumerate(paths.values()):
            if not (p / "adapter_model.safetensors").exists():
                make_adapter(p, seed=i)
    order = [("base", None), ("A first", "adapter-a"), ("A again", "adapter-a"),
             ("B", "adapter-b"), ("A after B", "adapter-a")]
    mini = prompts.mini_prompt_ids(tok) if tok.exact else list(range(1_457))
    c = Config("m06-lora", lora={k: str(v) for k, v in paths.items()})

    def body(url, log_path):
        passes = []
        for k in range(RUNS):
            if k:
                ad.reset(url)
            rows = []
            for label, model in order:
                r = ad.request(url, turns[0]["ids"], c, model_name=model or E.MODEL)
                rows.append({"turn": label, "cached_tokens": r.get("cached_tokens"),
                             "ttft_s": r["ttft_s"]})
            passes.append(rows)
        tpot = {m: med([ad.request(url, mini, c, model_name=m)["tpot_ms"] for _ in range(RUNS)])
                for m in (E.MODEL, "adapter-a")}
        return {"passes": passes, "tpot_ms": tpot}

    out = {"lora": two_starts(ad, c, log, a, body),
           "no_lora": two_starts(ad, Config("m06-no-lora"), log, a, lambda u, p: {})}
    if a.dry_run:
        print("  order on A1's prompt: " + ", ".join(lbl for lbl, _ in order))
        return {"dry_run": True}
    out["run_log"] = log.finish()
    return out


# ------------------------------------------------------------------ m07, sleep and wake

def group_rss(pgid):
    """Resident memory of every process in the server's process group, in bytes."""
    total = 0
    for p in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            if os.getpgid(int(p.name)) != pgid:
                continue
            for line in open(p / "status", encoding="utf-8"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except (OSError, ProcessLookupError):
            continue
    return total


def m07(a):
    log = Log("m07", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    c = Config("m07-sleep", sleep_mode=True)

    def body(url, log_path):
        ad.request(url, turns[0]["ids"], c)
        rounds = []
        for _ in range(RUNS):
            avail0 = meminfo("MemAvailable")
            t0 = time.monotonic()
            E.post(url + "/sleep?level=1", {})
            slept = time.monotonic() - t0
            held = avail0 - meminfo("MemAvailable")
            t0 = time.monotonic()
            E.post(url + "/wake_up", {})
            woke = time.monotonic() - t0
            after = ad.request(url, turns[0]["ids"], c)
            rounds.append({"sleep_s": round(slept, 3), "wake_s": round(woke, 3),
                           "host_bytes_held": held,
                           "fits_16_gib_instance": held < SMALL_INSTANCE_GIB * 2**30 - 6 * 2**30,
                           "first_turn_after": {"cached_tokens": after.get("cached_tokens"),
                                                "ttft_s": after["ttft_s"]}})
        return {"rounds": rounds, "wake_s": med([r["wake_s"] for r in rounds]),
                "host_gib_held": round(max(r["host_bytes_held"] for r in rounds) / 2**30, 2)}

    out = {"level1": two_starts(ad, c, log, a, body),
           "note": "fits_16_gib_instance leaves 6 GiB for the system and the server's own "
                   "process, by this fixture's choice; the plan's surprise 8 runs level 2 "
                   "when level 1 does not fit"}
    if a.dry_run:
        return {"dry_run": True}
    out["run_log"] = log.finish()
    return out


# ------------------------------------------------------------------ m08, 2 engines

def m08(a):
    log = Log("m08", a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    big = Config("m08-7b", pool_tokens=E.MAX_LEN)
    # vllm/v1/worker/utils.py, request_memory: a start needs free memory of at least
    # gpu_memory_utilization times the card's total, pinned pool or not. The 7B beside its
    # one 128k session holds about 16.7 GiB of the L4's 22.5 (8.2 of weights, 7.0 of cache,
    # about 1.5 of working space and context, by this fixture's arithmetic), so the 1.5B
    # asks for 0.24 of the card, 5.4 GiB: its 2.9 GiB of bf16 weights, 0.875 of cache and
    # its working space. A refused second start is a result (the plan's surprise 7).
    small = Config("m08-1.5b", model=E.SMALL_MODEL, max_len=32_768, fp8_weights=False,
                   pool_tokens=32_768, gpu_fraction=0.24)
    mini = prompts.mini_prompt_ids(tok) if tok.exact else list(range(1_457))
    if a.dry_run:
        show(ad, big)
        show(ad, small)
        print("  each started twice; the 7B first, then the 1.5B beside it")
        return {"dry_run": True}
    out = {}
    for c in (big, small):          # control 4: first starts, alone
        try:
            with E.serving(ad, Config(**{**c.__dict__, "name": c.name + "-first"}), log):
                pass
        except E.StartFailed as e:
            out[c.name] = {"started": False, "parsed": e.info}
            out["run_log"] = log.finish()
            return out
    try:
        with E.serving(ad, big, log) as (u7, l7):
            alone7 = med([ad.request(u7, mini, big)["tpot_ms"] for _ in range(RUNS)])
            with E.serving(ad, small, log) as (u1, l1):
                alone1 = med([ad.request(u1, mini, small)["tpot_ms"] for _ in range(RUNS)])
                together = []
                for _ in range(RUNS):
                    rows = {}
                    t = threading.Thread(target=lambda: rows.update(
                        small=ad.request(u1, mini, small, max_tokens=400)))
                    t.start()
                    rows["big"] = ad.request(u7, mini, big)
                    t.join()
                    together.append(rows)
                ad.request(u7, turns[0]["ids"], big)
                warm = ad.request(u7, turns[1]["ids"], big)
                out.update({"parsed_7b": E.parsed_log(ad, l7), "parsed_1_5b": E.parsed_log(ad, l1),
                            "tpot_ms_alone": {"7b": alone7, "1.5b": alone1},
                            "tpot_ms_together": {"7b": med([r["big"]["tpot_ms"] for r in together]),
                                                 "1.5b": med([r["small"]["tpot_ms"]
                                                              for r in together])},
                            "warm_A2_beside": {"cached_tokens": warm.get("cached_tokens"),
                                               "ttft_s": warm["ttft_s"]}})
    except E.StartFailed as e:
        out["start_failed"] = e.info
    out["run_log"] = log.finish()
    return out


# ------------------------------------------------------------------ prepare and report

def prepare(a):
    """Download the model and write the YaRN copy SGLang and TensorRT-LLM read.

    The copy holds symlinks to the downloaded weights and a config.json with the
    rope_scaling block from Qwen's model card. TensorRT-LLM's FP8 checkpoint is made from
    it by quantize_fp8.py, in TensorRT-LLM's environment (README, step 3).
    """
    if a.dry_run:
        print(f"  snapshot_download({E.MODEL!r}) -> {a.yarn_dir} with rope_scaling "
              f"{json.dumps(E.YARN_CONFIG)}")
        print(f"  {a.trtllm_bin or '<trtllm venv>/bin'}/python {HERE / 'quantize_fp8.py'} "
              f"{a.yarn_dir} {a.trtllm_dir}")
        return {"dry_run": True}
    from huggingface_hub import snapshot_download
    src = pathlib.Path(snapshot_download(E.MODEL))
    write_yarn_copy(src, pathlib.Path(a.yarn_dir))
    return {"source": str(src), "yarn_dir": str(a.yarn_dir)}


def write_yarn_copy(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == "config.json":
            continue
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["rope_scaling"] = dict(E.YARN_CONFIG)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return dst


def report(a):
    rows = []
    for i in ORDER:
        r = read_result(i)
        rows.append((i, "measured" if r and r.get("ok") else ("failed" if r else "not run")))
    print(f"{'id':4} {'state':9} prediction")
    for i, state in rows:
        print(f"{i:4} {state:9} {PREDICTIONS[i]}")
    m04r, m02r = read_result("m04"), read_result("m02")
    if not (m04r and m04r.get("ok")):
        print("\nthe win needs m04's result")
        return {"ok": False}
    print("\nthe 6-turn session, cached tokens by turn (prediction beside)")
    for name, want in (("vllm", EXPECTED_VLLM), ("sglang", EXPECTED_SGLANG), ("trtllm", None)):
        eng = (m04r["engines"].get(name) or {}).get("summary")
        if not eng:
            continue
        got = [eng["turns"][t]["cached_tokens"]["median"] for t in eng["turns"]]
        print(f"  {name:7} {got}  hit {eng['hit_rate']}  wait {eng['total_wait_s']} s"
              + (f"  predicted {want}" if want else ""))
    tier = (m04r.get("vllm_host_tier") or {}).get("summary")
    default = (m04r["engines"].get("vllm") or {}).get("summary")
    tok = rust = None
    if m02r and m02r.get("ok"):
        st = ((m02r["servers"].get("m02-default-8vcpu") or {}).get("host_stages") or {})
        stage = st.get("50") or st.get(50) or {}
        tok = (stage.get("tokenizer_s") or {}).get("median")
        rust = (stage.get("rust_tokenizer_s") or {}).get("median") \
            if isinstance(stage.get("rust_tokenizer_s"), dict) else None
    win = {}
    if default:
        win["ch08_session_wait_default_s"] = round(default["total_wait_s"] + 6 * (tok or 0), 2)
        win["ch08_hit_rate_default"] = default["hit_rate"]
    if tier:
        win["ch08_session_wait_tier14_rust_s"] = round(tier["total_wait_s"] + 6 * (rust or 0), 2)
        win["ch08_hit_rate_tier14"] = tier["hit_rate"]
    if tok is None:
        win["ch08_tokenizer_note"] = "m02 missing: the tokenizer's time is not added"
    print("\nthe win: " + json.dumps(win))
    if not a.dry_run and win:
        sys.path.insert(0, str(HERE.parents[2] / "examples" / "mini-session"))
        import measure
        measure.write_baseline(win)
    return {"ok": True, "win": win}


SUBS = {"m01": m01, "m02": m02, "m03": m03, "m04": m04, "m05": m05, "m06": m06, "m07": m07,
        "m08": m08}


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("id", nargs="?", choices=ORDER + ["all", "prepare", "report"])
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--engines", default="vllm,sglang,trtllm",
                   help="comma list for m01 and m04")
    p.add_argument("--vllm", default=E.VERSIONS["vllm"])
    p.add_argument("--sglang", default=E.VERSIONS["sglang"])
    p.add_argument("--trtllm", default=E.VERSIONS["trtllm"])
    p.add_argument("--vllm-bin", help="the bin/ folder of vLLM's environment")
    p.add_argument("--sglang-bin", help="the bin/ folder of SGLang's environment")
    p.add_argument("--trtllm-bin", help="the bin/ folder of TensorRT-LLM's environment")
    p.add_argument("--yarn-dir", default=str(HERE / "models" / "qwen2.5-7b-yarn"))
    p.add_argument("--trtllm-dir", default=str(HERE / "models" / "qwen2.5-7b-yarn-fp8"))
    p.add_argument("--pool", type=int, help="m04's pool in tokens; default from m01")
    p.add_argument("--corpus-root", help="vLLM's source folder, when vllm is not importable")
    return p


def run_one(i, a):
    if a.skip_existing and (read_result(i) or {}).get("ok"):
        print(f"{i}: already measured, skipped")
        return
    print(f"{i}: {TITLES[i]}  (planned {MINUTES[i]} L4 minutes)")
    try:
        res = SUBS[i](a)
        if res.get("dry_run"):
            return
        res.setdefault("ok", True)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001  a failed measurement is a result; the next one runs
        res = {"ok": False, "error": traceback.format_exc()}
    res["prediction"] = PREDICTIONS[i]
    print(f"  wrote {write_result(i, res).relative_to(HERE)}")


def main(argv=None):
    a = parser().parse_args(argv)
    a.engines = [e for e in a.engines.split(",") if e]
    if a.list:
        print("\n".join(ORDER))
        return
    if a.id is None:
        parser().error("give an id, all, prepare or report")
    if a.id == "prepare":
        print(json.dumps(prepare(a), indent=2))
    elif a.id == "report":
        report(a)
    elif a.id == "all":
        for i in ORDER:
            run_one(i, a)
    else:
        run_one(a.id, a)


if __name__ == "__main__":
    main()
