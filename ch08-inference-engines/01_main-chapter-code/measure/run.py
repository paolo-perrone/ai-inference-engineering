#!/usr/bin/env python3
"""Chapter 8's measurements, one subcommand each, run on one L4 before the chapter is drafted.

  python run.py --list              the ids in the order to run them
  python run.py m04 --dry-run       every command and prompt size, no GPU, no engine needed
  python run.py smoke               the first 12 minutes: every way a session has to fail early
  python run.py all                 smoke, then m01 to m08; stops when smoke fails
  python run.py report              predicted beside measured, and the win into baseline.json

Pinned by default and changeable by flag: vLLM 0.30.0, SGLang 0.5.20, TensorRT-LLM 1.2.1,
Qwen/Qwen2.5-7B-Instruct with FP8 weights and the cache in bf16 at 131,072 tokens. Every
timing is the median of 5 runs, with the spread beside it.

What is finished is on disk. Each result file holds arms, one for each engine or server,
and each arm is written as it goes: a failure keeps every arm and every pass before it, and
a second run does only what is missing. `ok` is true only when every arm has its numbers.
The session's clock (budget.py) is read before every start, pass and request.
"""
import argparse
import contextlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import budget as B  # noqa: E402
import engines as E  # noqa: E402
from engines import Config  # noqa: E402
import prompts  # noqa: E402  chapter 6's corpus and needle helpers
import radix  # noqa: E402
import session as S  # noqa: E402

ORDER = ["smoke", "m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08"]
TITLES = {
    "smoke": "the host, the installs, one start and 3 requests on each engine, SGLang's longest",
    "m01": "each engine's start at 131,072: pool, backend, runner, chunk, ids, cache report, reset",
    "m02": "agent A's warm turn by stage: 50 and 875 new tokens, tokenizers, 4 and 8 vCPUs",
    "m03": "chapter 5's server with suffix decoding on, off, and off with V1 forced",
    "m04": "the 6-turn session on each engine at one pool, and on vLLM with a 14 GiB host tier",
    "m05": "a 2,048-token prefill slice and the decode steps at 128k by kernel; the plugin",
    "m06": "adapters: the pool, the cache key, TPOT with and without",
    "m07": "sleep and wake: host memory held and the first turn after the wake",
    "m08": "the 7B beside Qwen2.5-Coder-1.5B on one card: both starts and both steps",
}
# L4 minutes as coded, printed by `python simulate.py`, which test_run.py compares with these.
MINUTES = {"smoke": 12, "m01": 27, "m02": 27, "m03": 21, "m04": 141, "m05": 10, "m06": 33,
           "m07": 12, "m08": 14}
SETUP_MINUTES = 22        # installs and downloads before smoke: the review's 20, plus the copy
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
SHORT = 8                               # answer tokens where only the first one is timed
HOST_TIER_GIB = 14
HOST_TIER_NEEDS_GIB = 32
SMALL_INSTANCE_GIB = 16                 # g6.xlarge and g2-standard-4
SMOKE_TOKENS = 40_000                   # past 32,768, so an answer proves the length limit
LONG_SPARE = 8                          # tokens m01's long prompt and its answer leave unused
POOL_FLOOR = 0.97                       # an engine's pool may miss vLLM's by this much
COLD_FLOOR_S = 30                       # a cold 128k prefill cannot beat the L4's 35.6 s floor
LENGTHS = (50, 875)
EXPECTED_VLLM = [0, 128_048, 2_048, 80_512, 80_048, 80_288]
EXPECTED_SGLANG = [0, 128_050, 2_048, 77_824, 79_872, 77_824]


# ------------------------------------------------------------------ results, arm by arm

def read_result(name):
    path = E.RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def arm(name, key):
    """A finished arm of an earlier result, or None."""
    entry = ((read_result(name) or {}).get("arms") or {}).get(key) or {}
    return entry if entry.get("ok") else None


class Result:
    """One results/<id>.json, rewritten after every arm and every pass."""

    def __init__(self, name, a, wanted):
        self.name, self.a, self.wanted = name, a, list(wanted)
        old = read_result(name)
        # The smoke run answers for one machine: a new session start asks it again.
        moved = name == "smoke" and old and old.get("session_started") != E.budget.started
        if old and (a.fresh or moved or old.get("versions") != versions(a)):
            keep = E.RESULTS / "earlier"
            keep.mkdir(parents=True, exist_ok=True)
            (E.RESULTS / f"{name}.json").rename(keep / f"{name}-{int(time.time())}.json")
            old = None
        self.data = old or {"id": name, "title": TITLES[name], "versions": versions(a),
                            "prediction": PREDICTIONS.get(name), "arms": {}, "commands": [],
                            "session_started": E.budget.started, "runs": []}
        self.run = {"argv": sys.argv, "started_utc": E.stamp(), "host": host(),
                    "card": card(), "installed": installed(a)}
        self.data["runs"].append(self.run)
        for w in self.data["arms"]:
            if w not in self.wanted:
                self.wanted.append(w)

    def command(self, argv, env=None, note=None):
        self.data["commands"].append({"shell": E.quote(argv), "env": env or {}, "note": note,
                                      "utc": E.stamp()})

    def save(self):
        self.data["ok"] = all((self.data["arms"].get(w) or {}).get("ok") for w in self.wanted)
        self.run["saved_utc"] = E.stamp()
        self.run["session"] = E.budget.line()
        E.RESULTS.mkdir(parents=True, exist_ok=True)
        path = E.RESULTS / f"{self.name}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def arm(self, key, fn):
        """Run one arm, unless it is finished. Any failure is recorded in it and the next
        arm runs; only the end of the session's time goes further up."""
        entry = self.data["arms"].setdefault(key, {})
        if entry.get("ok"):
            print(f"  {key}: finished earlier, kept")
            return entry
        for k in ("error", "traceback", "start", "not_installed"):
            entry.pop(k, None)
        entry.update(ok=False, started_utc=E.stamp())
        self.save()
        try:
            fn(entry)
            entry["ok"] = True
        except B.OutOfTime as e:
            entry["error"] = f"stopped: {e}"
            raise
        except E.StartFailed as e:
            entry.update(error=str(e), start=e.info,
                         not_installed=isinstance(e, E.NotInstalled))
        except Exception as e:  # noqa: BLE001  a failed arm is a result; the next one runs
            entry.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        finally:
            entry["finished_utc"] = E.stamp()
            self.save()
            print(f"  {key}: {'ok' if entry['ok'] else 'FAILED, ' + str(entry.get('error'))[:300]}"
                  f"  ({E.budget.line()})", flush=True)
        return entry


def versions(a):
    return {"vllm": a.vllm, "sglang": a.sglang, "trtllm": a.trtllm}


def med(values):
    return E.ch06.median_spread(values)


# ------------------------------------------------------------------ the host

def _read(path):
    try:
        return pathlib.Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def meminfo(key):
    m = re.search(rf"^{key}:\s+(\d+)", _read("/proc/meminfo"), re.M)
    return int(m.group(1)) * 1024 if m else None


def memory_limit():
    """Bytes this container may use: its own limit, or the machine's memory if it has none.

    /proc/meminfo shows the whole host inside a container, neighbours included.
    """
    limits = [int(v) for v in (_read("/sys/fs/cgroup/memory.max"),
                               _read("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
              if v.isdigit()]
    return min(limits + [x for x in (meminfo("MemTotal"),) if x], default=None)


def memory_in_use():
    """Bytes this container's programs hold, or None outside one.

    Its anonymous and shared memory, from memory.stat. The container's total also counts
    cached files, which the system gives back when a program asks, and hours of loading
    15 GB of weights fill it with them.
    """
    if _read("/sys/fs/cgroup/memory.current"):          # absent on the machine's own root
        stat, names = _read("/sys/fs/cgroup/memory.stat"), ("anon", "shmem")
    else:
        stat, names = _read("/sys/fs/cgroup/memory/memory.stat"), ("total_rss", "total_shmem")
    held = dict(line.split() for line in stat.splitlines() if len(line.split()) == 2)
    return sum(int(held.get(n, 0)) for n in names) if names[0] in held else None


def processors():
    """Logical processors this process may run on, and the container's time limit if any."""
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    limit = int(quota[0]) / int(quota[1]) if len(quota) == 2 and quota[0].isdigit() else None
    return {"allowed": allowed, "quota": limit,
            "usable": int(min(allowed, limit)) if limit else allowed}


def host():
    m = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.M)
    limit = memory_limit()
    return {"cpu_model": m.group(1) if m else None, "processors": processors(),
            "memory_gib": round(limit / 2**30, 2) if limit else None}


def card():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        name, driver, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "driver": driver, "memory": mem}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


_INSTALLED = {}


def python_of(engine, a):
    b = {"vllm": a.vllm_bin, "sglang": a.sglang_bin, "trtllm": a.trtllm_bin}[engine]
    return str(pathlib.Path(os.path.expanduser(b)) / "python") if b else sys.executable


def installed(a):
    """The versions really installed, read once in each engine's own environment."""
    if a.dry_run or _INSTALLED:
        return dict(_INSTALLED)
    code = ("import importlib.metadata as m, json\nout = {}\nfor p in ('vllm', 'sglang', "
            "'tensorrt_llm', 'torch', 'transformers', 'fastokens', 'arctic-inference'):\n"
            "    try: out[p] = m.version(p)\n    except Exception: pass\nprint(json.dumps(out))")
    for engine in E.ADAPTERS:
        try:
            r = subprocess.run([python_of(engine, a), "-c", code], capture_output=True, text=True,
                               timeout=60)
            _INSTALLED[engine] = json.loads(r.stdout.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as e:
            _INSTALLED[engine] = {"error": repr(e)}
    return dict(_INSTALLED)


# ------------------------------------------------------------------ configurations and prompts

def model_for(engine, a):
    """vLLM takes YaRN as an override; SGLang and TensorRT-LLM read it from config.json,
    so they serve the copy `prepare` writes, and TensorRT-LLM the FP8 checkpoint of it."""
    return {"vllm": E.MODEL, "sglang": str(a.yarn_dir), "trtllm": str(a.trtllm_dir)}[engine]


def adapters(a):
    bins = {"vllm": a.vllm_bin, "sglang": a.sglang_bin, "trtllm": a.trtllm_bin}
    return {name: E.adapter(name, versions(a), bins) for name in E.ADAPTERS}


def room_for(engine):
    """The extra flags SGLang's smoke run needed to fit on the card, for every later start."""
    return ((arm("smoke", engine) or {}).get("extra") or []) if engine == "sglang" else []


def show(ad, c, note=""):
    argv, env = ad.command(c, 8000)
    if c.cpus:
        argv = ["taskset", "-c", c.cpus] + argv
    pre = "".join(f"{k}={v} " for k, v in env.items())
    print(f"  [{c.name}]{note} {pre}{E.quote(argv)}")


def renamed(c, name):
    return Config(**{**c.__dict__, "name": name})


@contextlib.contextmanager
def started(ad, c, res, entry, twice=False, beside=False):
    """One server for one arm. `twice` starts it once and stops it first: vLLM compiles a
    configuration on its first start and takes that memory from the pool (chapter 6), so a
    pool is read from a second start (control 4). The compiled graphs stay on disk, so an
    arm that is run again does not repeat it."""
    if twice and not entry.get("first_start"):
        with E.serving(ad, renamed(c, c.name + "-first"), res, beside=beside):
            pass
        entry["first_start"] = E.stamp()
        res.save()
    with E.serving(ad, c, res, beside=beside) as (url, log_path):
        entry["parsed"] = E.parsed_log(ad, log_path)
        res.save()
        yield url, log_path


def tokens(a):
    tok = prompts.Tokens(E.MODEL, allow_estimate=a.dry_run)
    root = prompts.vllm_source_root(os.path.expanduser(a.corpus_root) if a.corpus_root else None)
    if (root is None or not root.exists()) and not a.dry_run:
        raise SystemExit("cannot find the installed vllm package's source; pass --corpus-root")
    return tok, root


def turns_or_shape(a):
    tok, root = tokens(a)
    if tok.exact and root is not None:
        return S.build(tok, root), tok, root
    return S.build(prompts.Tokens(None), None), tok, root


def long_prompt(tok, root):
    """The planted-fact prompt that, with its 32-token answer, fills the context but for 8 tokens.

    SGLang 0.5.20 keeps 2 tokens of the context for itself and shortens the answer to what is
    left, without an error (managers/tp_worker.py, get_worker_info: the context less 1;
    managers/scheduler.py, init_req_max_new_tokens: less 1 again). With a prompt that filled
    the context it would write 30 tokens of the 32, and `send` would refuse the reply.
    """
    return prompts.needle_trials(tok, root, E.MAX_LEN - LONG_SPARE, 1)[0]


def planted_fact(ad, url, c, needle):
    r = E.send(ad, url, c, ids=needle["prompt"], max_tokens=prompts.NEEDLE_ANSWER_TOKENS)
    return {"recovered": prompts.recovered(r["text"], needle["value"]),
            "prompt_tokens": needle["prompt_tokens"], "ttft_s": r["ttft_s"],
            "answer": r["text"][:120]}


def mini(tok):
    return prompts.mini_prompt_ids(tok) if tok.exact else list(range(1_457))


# ------------------------------------------------------------------ smoke, the first 12 minutes

class SmokeFailed(Exception):
    pass


def require(entry, name, value, passed, want):
    entry.setdefault("checks", {})[name] = {"value": value, "passes": bool(passed), "want": want}
    if not passed:
        raise SmokeFailed(f"{name} is {value}, needs {want}")


def smoke(a):
    """What has to hold before a session is worth its rent, cheapest first. The host, vLLM
    and SGLang stop the session when they fail. TensorRT-LLM does not: the plan's surprise
    1 keeps the chapter without its run, and the arms that need it are left out. A failed
    host stops it at once; the engines are all tried first, so one start shows every fault."""
    turns, tok, root = turns_or_shape(a)
    ads = adapters(a)
    ids = turns[0]["ids"][:SMOKE_TOKENS]
    tiered = Config("smoke-vllm", pool_tokens=radix.POOL, offload_gib=HOST_TIER_GIB,
                    tokenizer="rust")
    sgls = [Config("smoke-sglang" + "-no-prefill-graphs" * bool(extra), engine="sglang",
                   model=model_for("sglang", a), extra=extra) for extra in E.SGLANG_ROOM]
    # The bf16 copy: its answer to a 40,000-token prompt proves the length limit is gone
    # before 10 minutes go into the FP8 checkpoint.
    trt = Config("smoke-trtllm", engine="trtllm", model=str(a.yarn_dir), fp8_weights=False)
    if a.dry_run:
        for c in (tiered, *sgls, trt):
            show(ads[c.engine], c, " if the one before runs out of memory" if c.extra else "")
        print(f"  {len(ids):,} tokens twice, a reset the moment the stream closes, once more; then "
              f"SGLang gets m01's prompt of {E.MAX_LEN - LONG_SPARE - prompts.NEEDLE_ANSWER_TOKENS:,}")
        return
    res = Result("smoke", a, ["host", "vllm", "sglang"])

    def the_host(entry):
        h, c = host(), card()
        entry.update(host=h, card=c)
        free = B.free_gb(HERE)
        require(entry, "memory_gib", h["memory_gib"], (h["memory_gib"] or 0) >= HOST_TIER_NEEDS_GIB,
                f"{HOST_TIER_NEEDS_GIB} or more in this container")
        require(entry, "processors", h["processors"], h["processors"]["usable"] >= 8, "8 or more")
        require(entry, "driver", (c or {}).get("driver"),
                c and int(c["driver"].split(".")[0]) >= 580, "580 or newer, for CUDA 13")
        require(entry, "disk_free_gb", round(free), free >= 5, "5 GB for results")
        for engine in ("vllm", "sglang"):
            ninja = shutil.which("ninja", path=E.search_path(ads[engine]))
            require(entry, f"ninja_{engine}", ninja, ninja, "a ninja the engine can start")
        for engine, mods in (("vllm", "vllm, transformers, fastokens, "
                              "arctic_inference.suffix_decoding, beneath"),
                             ("sglang", "sglang")):
            r = subprocess.run([python_of(engine, a), "-c", f"import {mods}"], timeout=300,
                               capture_output=True, text=True)
            require(entry, f"imports_{engine}", r.stderr[-400:] if r.returncode else "clean",
                    r.returncode == 0, f"import {mods}")

    def three_requests(entry, ad, c, low, external=False, needle=None):
        """The same prompt twice, then once more after a reset sent the moment the stream closes.
        `needle` is one more request, as long as the longest that m01 sends."""
        with started(ad, c, res, entry) as (url, _):
            got = entry["cached_tokens"] = []
            one = E.send(ad, url, c, ids=ids, max_tokens=SHORT)
            got.append(one["cached_tokens"])
            require(entry, "first", got[0], (got[0] or 0) == 0, "0 cached tokens")
            got.append(E.send(ad, url, c, ids=ids, max_tokens=SHORT)["cached_tokens"])
            # vLLM's host tier gives back the last block too, so all 40,000 can be cached.
            require(entry, "again", got[1], low <= (got[1] or 0) <= SMOKE_TOKENS,
                    f"{low:,} cached tokens or a few more")
            if ad.can_reset:
                emptied = E.empty_cache(ad, url, external=external)
                require(entry, "reset", emptied, emptied, "accepted within a minute")
                got.append(E.send(ad, url, c, ids=ids, max_tokens=SHORT)["cached_tokens"])
                require(entry, "after_reset", got[2], got[2] == 0, "0 cached tokens")
            pool = entry["parsed"].get("pool_tokens")
            if c.engine != "trtllm":
                require(entry, "pool_tokens", pool, (pool or 0) >= POOL_FLOOR * radix.POOL,
                        f"{int(POOL_FLOOR * radix.POOL):,} or more")
            entry["ttft_s"] = one["ttft_s"]
            if needle:
                entry["planted_fact"] = planted_fact(ad, url, c, needle)

    def sglang(entry):
        """A start or a request that ran out of the card's memory is tried again with more room.
        Any other failure is not: more room would not change it. m01's longest request is sent
        here too, because SGLang cuts an answer that does not fit and m04 needs m01's probe."""
        needle = long_prompt(tok, root)
        for c in sgls:
            try:
                three_requests(entry, ads["sglang"], c, SMOKE_TOKENS - 64, needle=needle)
                entry["extra"] = c.extra
                return
            except (E.StartFailed, E.RequestFailed) as e:
                if c is sgls[-1] or not E.ran_out_of_memory(c.name):
                    raise
                entry.setdefault("out_of_memory", {})[c.name] = str(e)
                res.save()

    def trtllm(entry):
        if not os.path.exists(python_of("trtllm", a)):
            raise E.NotInstalled({"first_error_line": "TensorRT-LLM is not installed here",
                                  "not_installed": True})
        r = subprocess.run([python_of("trtllm", a), "-c", "import tensorrt_llm"], timeout=300,
                           capture_output=True, text=True)
        # Many of its dependencies carry no version, so an import that worked last month can
        # fail today, and the whole reason is worth keeping.
        E.LOGS.mkdir(parents=True, exist_ok=True)
        (E.LOGS / "smoke-trtllm.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        require(entry, "imports_trtllm", r.stderr[-400:] if r.returncode else "clean",
                r.returncode == 0, "import tensorrt_llm")
        three_requests(entry, ads["trtllm"], trt, SMOKE_TOKENS - 64)
        E.wait_for_empty_card("the next engine")

    steps = [("host", the_host),
             ("vllm", lambda e: three_requests(e, ads["vllm"], tiered, 39_984, external=True)),
             ("sglang", sglang), ("trtllm", trtllm)]
    failed = []
    for key, fn in steps:
        if key in ("sglang", "trtllm") and key not in a.engines:
            continue
        if not res.arm(key, fn)["ok"] and key != "trtllm":
            failed.append(key)
            if key == "host":
                break
    if failed:
        raise SystemExit(f"smoke failed at {' and '.join(failed)}: stop the machine here")


# ------------------------------------------------------------------ m01, the probe

def need_m01(a):
    """m02 to m08 read the pool vLLM took in m01, and m04 what m01 found on each engine."""
    if a.dry_run:
        return radix.POOL
    v = arm("m01", "vllm")
    if not v or not (v.get("parsed") or {}).get("pool_tokens"):
        raise SystemExit("results/m01.json has no finished vLLM arm: run m01 first")
    return v["parsed"]["pool_tokens"]


def m01(a):
    tok, root = tokens(a)
    ads = adapters(a)
    configs = {n: Config(f"m01-{n}", engine=n, model=model_for(n, a), extra=room_for(n))
               for n in a.engines}
    if a.dry_run:
        for n, c in configs.items():
            show(ads[n], c, " twice" if n == "vllm" else "")
        return
    res = Result("m01", a, a.engines)
    short = prompts.filler(tok, root, 2_048)
    needle = long_prompt(tok, root)

    def probe(entry, name):
        ad, c = ads[name], configs[name]
        if name != "vllm":
            smoked = ((read_result("smoke") or {}).get("arms") or {}).get(name)
            if smoked and not smoked.get("ok"):
                raise RuntimeError(f"left out: it failed the smoke run ({smoked.get('error')})")
        if name == "trtllm":
            fp8_checkpoint(a)
        with started(ad, c, res, entry, twice=name == "vllm") as (url, _):
            checks = entry["checks"] = {}
            for key, fn in (
                    ("ids", lambda: E.send(ad, url, c, ids=short, max_tokens=SHORT)),
                    ("repeat", lambda: E.send(ad, url, c, ids=short, max_tokens=SHORT)),
                    ("reset", lambda: {"accepted": E.empty_cache(ad, url)}),
                    ("after_reset", lambda: E.send(ad, url, c, ids=short, max_tokens=SHORT))):
                try:
                    r = fn()
                    checks[key] = {k: r.get(k) for k in ("accepted", "cached_tokens",
                                                         "prompt_tokens") if k in r}
                except (E.RequestFailed, E.BadReply) as e:
                    checks[key] = {"error": str(e)}
                res.save()
            entry["takes_token_ids"] = "error" not in checks["ids"]
            entry["reports_cached_tokens"] = checks["repeat"].get("cached_tokens") is not None
            entry["reset_empties_cache"] = bool(checks["reset"].get("accepted")) and \
                checks["after_reset"].get("cached_tokens") == 0
            res.save()
            entry["planted_fact"] = planted_fact(ad, url, c, needle)
        if not entry["takes_token_ids"]:
            raise RuntimeError(f"it takes no token ids: {checks['ids']['error']}")
        if not entry["parsed"].get("pool_tokens"):
            raise RuntimeError("the start log names no pool")

    for name in a.engines:
        res.arm(name, lambda e, n=name: probe(e, n))


def fp8_checkpoint(a):
    """TensorRT-LLM's FP8 checkpoint, made once by quantize_fp8.py in its own environment."""
    out = pathlib.Path(a.trtllm_dir)
    if (out / "done").exists():
        return
    E.budget.check("the FP8 checkpoint", need=300)
    E.wait_for_empty_card("the FP8 checkpoint")
    r = subprocess.run([python_of("trtllm", a), str(HERE / "quantize_fp8.py"), str(a.yarn_dir),
                        str(out)], capture_output=True, text=True,
                       timeout=min(1_200, E.budget.left()))
    if r.returncode:
        raise RuntimeError(f"quantize_fp8.py failed: {r.stderr[-800:]}")
    (out / "done").write_text(E.stamp() + "\n", encoding="utf-8")


# ------------------------------------------------------------------ m02, the warm turn

class Streams:
    """4 sessions decoding beside the measured turns; the gaps between their tokens are kept."""

    def __init__(self, ad, url, c, ids, n=4):
        self.ad, self.url, self.c, self.ids, self.n = ad, url, c, ids, n
        self.over, self.gaps, self.errors, self.threads = False, [], [], []

    def __enter__(self):
        def loop():
            while not self.over:
                try:
                    self.gaps += E.send(self.ad, self.url, self.c, ids=self.ids,
                                        max_tokens=200)["gaps_ms"]
                except (Exception, B.OutOfTime) as e:  # noqa: BLE001  kept, then raised below
                    self.errors.append(repr(e))
                    return
        self.threads = [threading.Thread(target=loop, daemon=True) for _ in range(self.n)]
        for t in self.threads:
            t.start()
        E.sleep(8)                      # past the streams' own first prefills
        return self

    def __exit__(self, *exc):
        self.over = True
        for t in self.threads:
            t.join(timeout=E.REQUEST_LIMIT_S)

    def summary(self):
        g = sorted(self.gaps)
        return {"tokens": len(g), "median_ms": g[len(g) // 2] if g else None,
                "p99_ms": g[int(len(g) * 0.99)] if g else None, "max_ms": g[-1] if g else None,
                "errors": self.errors}


def m02(a):
    need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    usable = processors()["usable"]
    servers = []
    for n in (4, 8):
        cpus = f"<{n} logical processors>" if a.dry_run else (E.cpu_list(n) if n <= usable else None)
        servers += [(n, Config(f"m02-{t}-{n}vcpu", tokenizer=t, cpus=cpus))
                    for t in ("default", "rust")]
    servers.append((8, Config("m02-ch05-suffix", suffix=True, cpus=servers[-1][1].cpus)))

    def conditions(c):
        """(new tokens, how the prompt is sent, load). Text and ids share one cached prefix."""
        if c.suffix:
            return [(50, "ids", "alone")]
        modes = ("text",) if c.tokenizer == "rust" else ("ids", "text")
        return [(n, m, load) for load in ("alone", "streams") for n in LENGTHS for m in modes]

    if a.dry_run:
        for _, c in servers:
            show(ad, c)
            print(f"    {len(conditions(c))} conditions of {RUNS + 1} turns, {SHORT}-token answers")
        for n in LENGTHS:
            print(f"  warm turn: A1's {turns[0]['tokens']:,} tokens cached, {n} new")
        return
    res = Result("m02", a, [c.name for _, c in servers] + ["host_stages"])
    warm = S.WarmTurns(tok, root, turns[0]["ids"])
    # Built once, before a server starts. Each server starts empty, so all of them can use
    # the same turns, and inside one server no 2 turns share their new tokens.
    built = {(n, m, load): [warm.next(n) for _ in range(RUNS + 1)]
             for load in ("alone", "streams") for n in LENGTHS for m in ("ids", "text")}
    stream_ids = prompts.filler(tok, root, 4_096)

    def one(url, c, t, mode, load):
        """The engine's queue and prefill seconds are read only when nothing else runs,
        because its counters add up every request that finishes in the window."""
        names = {"queue_s": "vllm:request_queue_time_seconds_sum",
                 "prefill_s": "vllm:request_prefill_time_seconds_sum"}
        before = ad.metrics(url) if load == "alone" else None
        r = E.send(ad, url, c, max_tokens=SHORT,
                   **({"ids": t["ids"]} if mode == "ids" else
                      {"text": t["text"], "expect": len(t["ids"])}))
        row = {"new_tokens": t["new"], "ttft_s": r["ttft_s"], "cached_tokens": r["cached_tokens"]}
        if before is not None:
            after = ad.metrics(url)
            for k, m in names.items():
                x, y = E.vlog.metric(before, m), E.vlog.metric(after, m)
                row[k] = None if x is None or y is None else round(y - x, 4)
        return row

    def measure(entry, url, c, cond):
        n, mode, load = cond
        rows = [one(url, c, t, mode, load) for t in built[cond]][1:]
        entry["conditions"][f"{n}-{mode}-{load}"] = {
            k: med([r.get(k) for r in rows]) for k in ("ttft_s", "queue_s", "prefill_s")
        } | {"rows": rows}
        short_of = min(r["cached_tokens"] or 0 for r in rows)
        res.save()
        if short_of < len(warm.base) - 32:
            raise RuntimeError(f"{cond}: a warm turn found {short_of:,} cached tokens, not the "
                               f"whole prompt before it")

    def server(entry, n, c):
        if c.cpus is None:
            entry["skipped"] = f"this container may use {usable} processors, not {n}"
            return
        entry["conditions"] = {}
        with started(ad, c, res, entry) as (url, _):
            entry["cold"] = E.send(ad, url, c, ids=warm.base, max_tokens=SHORT)["ttft_s"]
            for cond in [x for x in conditions(c) if x[2] == "alone"]:
                measure(entry, url, c, cond)
            loaded = [x for x in conditions(c) if x[2] == "streams"]
            if loaded:
                with Streams(ad, url, c, stream_ids) as streams:
                    for cond in loaded:
                        measure(entry, url, c, cond)
                entry["streams"] = streams.summary()
                if streams.errors:
                    raise RuntimeError(f"a stream failed: {streams.errors[0]}")

    for n, c in servers:
        res.arm(c.name, lambda e, n=n, c=c: server(e, n, c))
    res.arm("host_stages", lambda e: host_stages(e, a, {
        str(n): built[(n, "text", "alone")] for n in LENGTHS}))


def host_stages(entry, a, turns):
    """host_stages.py in its own process, on 8 pinned processors, with no server running."""
    path = E.RESULTS / "m02-turns.json"
    path.write_text(json.dumps(turns), encoding="utf-8")
    cpus = E.cpu_list(min(8, processors()["usable"]))
    argv = (["taskset", "-c", cpus] if cpus else []) + [
        python_of("vllm", a), str(HERE / "host_stages.py"), str(path)]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    path.unlink()
    if r.returncode:
        raise RuntimeError(f"host_stages.py failed: {r.stderr[-800:]}")
    out = json.loads(r.stdout.strip().splitlines()[-1])
    entry["characters"] = out.pop("characters")
    for stage, by_length in out.items():
        entry[stage] = by_length if "error" in by_length else {
            n: {**v, "seconds": med(v["seconds"])} for n, v in by_length.items()}
    missing = [s for s in ("tokenizer", "rust_tokenizer", "hashing") if "error" in entry[s]]
    if missing:
        raise RuntimeError(f"not timed: {missing}: {entry[missing[0]]['error']}")


# ------------------------------------------------------------------ m03, the fallback

def m03(a):
    need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    # Suffix decoding keeps a tree of earlier answers, so one prompt sent 5 times would find
    # its own answer in it and read too fast; chapter 5 timed it with that tree off. Only
    # its pool is new here: the other 2 start the configuration m01 compiled.
    servers = [(Config("m03-suffix-on", suffix=True, suffix_isolated=True), True),
               (Config("m03-suffix-off"), False), (Config("m03-suffix-off-v1", force_v1=True), False)]
    if a.dry_run:
        for c, twice in servers:
            show(ad, c, " twice" if twice else "")
        return
    res = Result("m03", a, [c.name for c, _ in servers])
    ids = mini(tok)

    def server(entry, c, twice):
        with started(ad, c, res, entry, twice=twice) as (url, _):
            if c.force_v1:
                entry["parsed"]["runner"] = "V1 (forced)"
            for batch in (1, 2):
                rows = []
                for _ in range(RUNS + 1):
                    rows.append(together([lambda: E.send(ad, url, c, ids=ids)] * batch))
                flat = [r for group in rows[1:] for r in group]
                entry[f"batch{batch}"] = {"tpot_ms": med([r["tpot_ms"] for r in flat]),
                                          "ttft_s": med([r["ttft_s"] for r in flat])}
                res.save()
            E.send(ad, url, c, ids=turns[0]["ids"], max_tokens=SHORT)
            r = E.send(ad, url, c, ids=turns[1]["ids"])
            entry["warm_128k"] = {k: r[k] for k in ("ttft_s", "tpot_ms", "cached_tokens")}

    for c, twice in servers:
        res.arm(c.name, lambda e, c=c, t=twice: server(e, c, t))


def together(calls):
    """Run the calls at the same time; return their results, or raise the first failure."""
    out, errors = [None] * len(calls), []

    def run(i, fn):
        try:
            out[i] = fn()
        except BaseException as e:  # noqa: BLE001  raised again below, in the caller's thread
            errors.append(e)
    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


# ------------------------------------------------------------------ passes on an empty cache

class DirtyCache(Exception):
    """A pass's first turn found cached tokens, so the cache was not empty when it began."""


def must_be_cold(r, prompt_tokens):
    """The first turn of a pass finds nothing, by the engine's count and by the clock. The
    clock covers an engine, or a host tier, whose hits the count leaves out."""
    if r["cached_tokens"]:
        raise DirtyCache(f"the pass's first turn found {r['cached_tokens']:,} cached tokens")
    if prompt_tokens > 120_000 and r["ttft_s"] < COLD_FLOOR_S:
        raise DirtyCache(f"the pass's first turn took {r['ttft_s']} s, faster than the L4 can "
                         f"compute {prompt_tokens:,} tokens")


def passes_on_empty(ad, c, res, entry, one_pass, external=False, need=420, twice=False,
                    after=None):
    """RUNS passes, each from an empty cache and each on disk as it ends.

    Between passes the engine has to accept a reset, retried for a minute (engines.py,
    empty_cache), and the next pass's first turn has to find nothing. If either fails the
    server is restarted and the pass taken again. A pass that finds a used cache on a server
    just started means the check itself is wrong, and that ends the arm.
    """
    passes = entry.setdefault("passes", [])
    counts = entry.setdefault("emptied_by", {"reset": 0, "restart": 0, "refused": 0, "dirty": 0})
    while len(passes) < RUNS or (after and not entry.get("after_done")):
        with started(ad, c, res, entry, twice=twice) as (url, _):
            just_started = True
            while len(passes) < RUNS:
                E.budget.check(f"a pass of {c.name}", need=need)
                if not just_started:
                    if not E.empty_cache(ad, url, external=external):
                        counts["refused"] += ad.can_reset
                        break
                try:
                    row = one_pass(url)
                except DirtyCache:
                    counts["dirty"] += 1
                    res.save()
                    if just_started:
                        raise
                    break
                counts["restart" if just_started else "reset"] += 1
                passes.append(row)
                just_started = False
                res.save()
                print(f"    {c.name}: pass {len(passes)} of {RUNS}  ({E.budget.line()})",
                      flush=True)
            if len(passes) >= RUNS and after and not entry.get("after_done"):
                after(url)
                entry["after_done"] = True


# ------------------------------------------------------------------ m04, the session

def m04(a):
    """The win's 2 runs come first and one after the other: vLLM as the reader runs it, then
    the same server with the host tier, both at the pool vLLM takes by itself."""
    turns, tok, root = turns_or_shape(a)
    pool = need_m01(a)
    ads = adapters(a)
    plan = [("vllm", Config("m04-vllm", pool_tokens=pool), False),
            ("vllm_host_tier", Config("m04-vllm-tier14", pool_tokens=pool,
                                      offload_gib=HOST_TIER_GIB), True)]
    plan += [(n, Config(f"m04-{n}", engine=n, model=model_for(n, a), pool_tokens=pool,
                        extra=room_for(n)), False) for n in a.engines if n != "vllm"]
    if a.dry_run:
        for _, c, _ in plan:
            show(ads[c.engine], c)
        print(f"  pool {pool:,} tokens; turns "
              + ", ".join(f"{t['turn']} {t['tokens']:,}" for t in turns))
        return
    res = Result("m04", a, [k for k, _, _ in plan])
    res.data.update(pool_tokens=pool, prompt_sha=[t["sha"] for t in turns])

    def one_pass(ad, c, url):
        rows = []
        for t in turns:
            r = E.send(ad, url, c, ids=t["ids"])
            if t["turn"] == "A1":
                must_be_cold(r, t["tokens"])
            rows.append({"turn": t["turn"], "prompt_tokens": t["tokens"],
                         **{k: r[k] for k in ("cached_tokens", "ttft_s", "tpot_ms")}})
        return rows

    def session(entry, key, c, external):
        ad = ads[c.engine]
        if external and (host()["memory_gib"] or 0) < HOST_TIER_NEEDS_GIB:
            raise RuntimeError(f"this container has {host()['memory_gib']} GiB; the 14 GiB tier "
                               f"needs {HOST_TIER_NEEDS_GIB}")
        if c.engine != "vllm":
            probe = arm("m01", c.engine)
            if not probe:
                raise RuntimeError("left out: m01 has no finished probe of it")
            own = probe["parsed"]["pool_tokens"]
            entry["own_pool_tokens"] = own
            if own < POOL_FLOOR * pool:
                # One pool for all is what makes a gap in hit rate mean something (control
                # 1), and pinning vLLM down to a small one would print another session.
                raise RuntimeError(f"its own pool is {own:,} tokens, under {POOL_FLOOR:.0%} of "
                                   f"the {pool:,} the comparison runs at")
            c.pool_tokens = min(own, pool)
        entry["pool_tokens"] = c.pool_tokens
        passes_on_empty(ad, c, res, entry, lambda url: one_pass(ad, c, url), external=external)
        entry["summary"] = summarize_session(entry["passes"])
        entry["simulated_cached_tokens"] = simulated(c.engine, c.pool_tokens, entry["parsed"])

    for key, c, external in plan:
        res.arm(key, lambda e, k=key, c=c, x=external: session(e, k, c, x))


def simulated(engine, pool, parsed):
    """radix.py's 6 counts at the pool and the chunk or block this engine really had."""
    with open(os.devnull, "w") as quiet:
        rows = radix.session(pool, parsed.get("prefill_chunk") or 4_096 if engine == "sglang"
                             else 4_096, 32 if engine == "trtllm" else 16, out=quiet)
    return [r[3] if engine == "sglang" else r[2] for r in rows]


def summarize_session(passes):
    turns = [p["turn"] for p in passes[0]]
    per = {t: {"cached_tokens": med([p[i]["cached_tokens"] for p in passes]),
               "ttft_s": med([p[i]["ttft_s"] for p in passes]),
               "prompt_tokens": passes[0][i]["prompt_tokens"]} for i, t in enumerate(turns)}
    cached = [per[t]["cached_tokens"]["median"] for t in turns]
    prompt = sum(per[t]["prompt_tokens"] for t in turns)
    return {"turns": per,
            "hit_rate": round(sum(cached) / prompt, 4) if None not in cached else None,
            "total_wait_s": round(sum(per[t]["ttft_s"]["median"] for t in turns), 2),
            "fit": fit_prefill([(per[t]["prompt_tokens"] - (c or 0), c or 0,
                                 per[t]["ttft_s"]["median"]) for t, c in zip(turns, cached)])}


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
    return {"linear_s_per_1k": round(lin, 4), "squared_s_per_1k2": round(sq, 6),
            "at_131072_cold_s": round(lin * 131.072 + sq * 131.072 ** 2, 1)}


# ------------------------------------------------------------------ m05, beneath the engine

def m05(a):
    need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    trace_dir = E.RESULTS / "m05-trace"
    prof = Config("m05-profile", profile_dir=str(trace_dir))
    plug = Config("m05-plugin", attention_backend="CUSTOM")
    if a.dry_run:
        show(ad, prof)
        show(ad, plug)
        return
    res = Result("m05", a, ["profile", "plugin"])
    res.data["floors"] = {"decode_step_ms": round(15.1e9 / 300e9 * 1000, 1),
                          "cold_prefill_s": round(3448 / 121 + 1712 / 242, 1),
                          "source": "the plan's operation counts: chapter 2's division"}
    extra = prompts.filler(tok, root, 2_048)

    def profile(entry):
        """2 traces, so the prefill's kernels and the decode steps' are never added together.

        A request that asks for one token is all prefill. For decode, the trace opens after
        the request's fourth token and closes when it ends.
        """
        with started(ad, prof, res, entry) as (url, _):
            E.send(ad, url, prof, ids=turns[0]["ids"], max_tokens=SHORT)
            since = time.time()
            E.post(url + "/start_profile", {})
            r = E.send(ad, url, prof, ids=turns[0]["ids"] + extra, max_tokens=1)
            E.post(url + "/stop_profile", {})
            entry["prefill_slice"] = {"new_tokens": len(turns[0]["ids"] + extra)
                                      - (r["cached_tokens"] or 0), "ttft_s": r["ttft_s"],
                                      "kernels": kernel_table(trace_dir, since)}
            res.save()
            since, opened = time.time(), []

            def on_token(n):
                if n == 4:
                    opened.append(threading.Thread(target=E.post, args=(url + "/start_profile", {})))
                    opened[0].start()
            r = E.send(ad, url, prof, ids=turns[0]["ids"], max_tokens=48, on_token=on_token)
            for t in opened:
                t.join()
            E.post(url + "/stop_profile", {})
            entry["decode_steps"] = {"tpot_ms": r["tpot_ms"],
                                     "kernels": kernel_table(trace_dir, since)}
        for part in ("prefill_slice", "decode_steps"):
            if "error" in entry[part]["kernels"]:
                raise RuntimeError(f"{part}: {entry[part]['kernels']['error']}")

    def plugin(entry):
        with started(ad, plug, res, entry) as (url, _):
            E.send(ad, url, plug, ids=turns[0]["ids"], max_tokens=SHORT)
            entry["warm_128k_step_ms"] = E.send(ad, url, plug, ids=turns[1]["ids"])["tpot_ms"]
            entry["mini_tpot_ms"] = med([E.send(ad, url, plug, ids=mini(tok))["tpot_ms"]
                                         for _ in range(RUNS + 1)][1:])
        used = entry["parsed"].get("attention_backend")
        if used != "CUSTOM":
            raise RuntimeError(f"the server ran {used}, not the plugin's backend")

    res.arm("profile", profile)
    res.arm("plugin", plugin)


def kernel_table(trace_dir, since, top=15):
    """Card kernel time by name, from the trace written after `since` that has kernels in it.

    `steps` divides the busiest kernel that runs once a layer by the model's 28 layers.
    """
    import gzip
    end = E.clock() + 90                        # the engine writes the file after it answers
    while True:
        for path in sorted(pathlib.Path(trace_dir).rglob("*.json*"), reverse=True,
                           key=lambda p: p.stat().st_mtime):
            if path.stat().st_mtime < since:
                break
            try:
                with (gzip.open(path, "rt") if path.suffix == ".gz" else
                      open(path, encoding="utf-8")) as f:
                    events = json.load(f).get("traceEvents", [])
            except (ValueError, OSError, EOFError):
                continue                        # still being written
            total, count = {}, {}
            for e in events:
                if e.get("cat") == "kernel" and "dur" in e:
                    total[e["name"]] = total.get(e["name"], 0) + e["dur"]
                    count[e["name"]] = count.get(e["name"], 0) + 1
            if total:
                rows = sorted(total.items(), key=lambda kv: -kv[1])
                steps = next((count[n] // 28 for n, _ in rows if count[n] % 28 == 0), None)
                return {"trace": path.name, "steps": steps,
                        "kernel_ms_total": round(sum(total.values()) / 1000, 3),
                        "top_kernels": [[n, count[n], round(d / 1000, 3)] for n, d in rows[:top]]}
        if E.clock() >= end:
            return {"error": f"no trace with card kernels appeared in {trace_dir}"}
        E.sleep(3)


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
    pool = need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    paths = {f"adapter-{x}": E.RESULTS / "adapters" / x for x in "ab"}
    order = [("base", None), ("A first", "adapter-a"), ("A again", "adapter-a"),
             ("B", "adapter-b"), ("A after B", "adapter-a")]
    c = Config("m06-lora", lora={k: str(v) for k, v in paths.items()})
    if a.dry_run:
        show(ad, c, " twice")
        print("  order on A1's prompt: " + ", ".join(label for label, _ in order))
        return
    res = Result("m06", a, ["lora"])
    first = turns[0]

    def one_pass(url):
        rows = []
        for label, model in order:
            r = E.send(ad, url, c, ids=first["ids"], model_name=model or E.MODEL, max_tokens=SHORT)
            if label == "base":
                must_be_cold(r, first["tokens"])
            rows.append({"turn": label, "cached_tokens": r["cached_tokens"],
                         "ttft_s": r["ttft_s"]})
        return rows

    def lora(entry):
        for i, p in enumerate(paths.values()):
            if not (p / "adapter_config.json").exists():
                make_adapter(p, seed=i)

        def tpot(url):
            entry["tpot_ms"] = {m: med([E.send(ad, url, c, ids=mini(tok), model_name=m)["tpot_ms"]
                                        for _ in range(RUNS + 1)][1:])
                                for m in (E.MODEL, "adapter-a")}
        passes_on_empty(ad, c, res, entry, one_pass, twice=True, need=360, after=tpot)
        entry["pool_tokens"] = {"with_the_slot": entry["parsed"].get("pool_tokens"),
                                "without, from m01": pool}
        entry["summary"] = {label: {k: med([p[i][k] for p in entry["passes"]])
                                    for k in ("cached_tokens", "ttft_s")}
                            for i, (label, _) in enumerate(order)}

    res.arm("lora", lora)


# ------------------------------------------------------------------ m07, sleep and wake

def resident(pid_of_group):
    """Bytes the server's own processes hold: anonymous and shared memory, never the files
    they map. Memory that several of them share is split between them, so it counts once."""
    total = 0
    for pid, _ in E.family(pid_of_group):
        rows = re.findall(r"^(?:Pss_Anon|Pss_Shmem):\s+(\d+)",
                          _read(f"/proc/{pid}/smaps_rollup"), re.M) or \
            re.findall(r"^(?:RssAnon|RssShmem):\s+(\d+)", _read(f"/proc/{pid}/status"), re.M)
        total += sum(map(int, rows)) * 1024
    return total


def server_pid(port):
    """The process group of the server listening on `port`: the one whose command names it."""
    for p in pathlib.Path("/proc").glob("[0-9]*/cmdline"):
        words = _read(p).split("\0")
        if "serve" in words and str(port) in words:
            return os.getpgid(int(p.parent.name))
    return None


def held(url):
    """The host's memory in use, read 3 ways, because none of them is complete: pinned memory
    can be missing from a process's own count and from its container's, and the machine's
    available memory moves with its neighbours. None of the 3 counts cached files."""
    pid = server_pid(url.rsplit(":", 1)[1])
    return {"server": resident(pid) if pid else None, "container": memory_in_use(),
            "machine_available": meminfo("MemAvailable")}


def asleep_costs(before, asleep):
    """One round's readings in GiB: how much each grew, and what is in use while asleep.

    `before` is the reading taken before the server's first sleep, the same one for every
    round. vLLM 0.30.0 copies the weights to pinned host memory and on waking only drops its
    reference (device_allocator/cumem.py, wake_up), so PyTorch keeps the memory for the next
    sleep. A round compared with the moment before its own sleep would read about 0 from the
    second one on.

    `in_use` is the larger of 2 answers: what the programs hold by their own count, and what
    they held awake plus the memory the machine lost, which covers pinned memory that the
    first one misses.
    """
    known = [k for k in before if before[k] is not None and asleep[k] is not None]
    grew = {k: (asleep[k] - before[k]) * (-1 if k == "machine_available" else 1) for k in known}
    awake = max([before[k] or 0 for k in ("server", "container")])
    now = max([asleep[k] or 0 for k in ("server", "container")])

    def gib(x):
        return round(x / 2**30, 2)
    return {"asleep_gib": {k: gib(asleep[k]) for k in known},
            "grew_gib": {k: gib(v) for k, v in grew.items()},
            "held_gib": gib(max(grew.values())) if grew else None,
            "in_use_gib": gib(max(now, awake + grew.get("machine_available", 0)))}


def m07(a):
    need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    c = Config("m07-sleep", sleep_mode=True)
    if a.dry_run:
        show(ad, c)
        print("  level 1, 5 rounds; level 2 only if level 1 holds more than the 16 GiB instance has")
        return
    res = Result("m07", a, ["level1"])
    first = turns[0]["ids"]

    def nap(url, level, before):
        t0 = E.clock()
        E.post(url + f"/sleep?level={level}", {})
        slept, asleep, t0 = E.clock() - t0, held(url), E.clock()
        if level == 1:
            E.post(url + "/wake_up", {})
        else:                                   # docs/features/sleep_mode.md, level 2
            E.post(url + "/wake_up?tags=weights", {})
            E.post(url + "/collective_rpc", {"method": "reload_weights"})
            E.post(url + "/wake_up?tags=kv_cache", {})
        return {"sleep_s": round(slept, 3), "wake_s": round(E.clock() - t0, 3),
                **asleep_costs(before, asleep)}

    def level1(entry):
        rounds = entry["rounds"] = []
        with started(ad, c, res, entry) as (url, _):
            E.send(ad, url, c, ids=first, max_tokens=SHORT)
            before = entry["bytes_before_first_sleep"] = held(url)
            for _ in range(RUNS):
                row = nap(url, 1, before)
                r = E.send(ad, url, c, ids=first, max_tokens=SHORT)
                row["first_turn_after"] = {k: r[k] for k in ("cached_tokens", "ttft_s")}
                rounds.append(row)
                res.save()
        entry["wake_s"] = med([r["wake_s"] for r in rounds])
        # Medians, so one round that a neighbour on the machine disturbed decides nothing.
        entry["gib_held"] = med([r["held_gib"] for r in rounds])["median"]
        entry["gib_needed"] = med([r["in_use_gib"] for r in rounds])["median"]
        # 2 GiB stay free for the system on the small instance: this fixture's choice.
        entry["fits_16_gib_instance"] = entry["gib_needed"] <= SMALL_INSTANCE_GIB - 2

    def level2(entry):
        with started(ad, c, res, entry) as (url, _):
            E.send(ad, url, c, ids=turns[0]["ids"][:SMOKE_TOKENS], max_tokens=SHORT)
            before = entry["bytes_before_first_sleep"] = held(url)
            entry["rounds"] = [nap(url, 2, before) for _ in range(RUNS)]
            r = E.send(ad, url, c, ids=mini(tok))
            entry["answers_after"] = r["text"][:200]
        entry["wake_s"] = med([r["wake_s"] for r in entry["rounds"]])

    one = res.arm("level1", level1)
    if one["ok"] and not one["fits_16_gib_instance"]:
        res.wanted.append("level2")
        res.arm("level2", level2)


# ------------------------------------------------------------------ m08, 2 engines

def m08(a):
    need_m01(a)
    turns, tok, root = turns_or_shape(a)
    ad = adapters(a)["vllm"]
    # 64 tokens over one full session, room for the block vLLM keeps for itself.
    big = Config("m08-7b", pool_tokens=E.MAX_LEN + 64)
    # vllm/v1/worker/utils.py, request_memory: a start needs free memory of at least its
    # utilization share of the whole card, pinned pool or not. Beside the 7B and its session
    # the review counts 5.0 to 5.7 GiB free, and 0.24 of the card asks for 5.29. So a refusal
    # at 0.24 is not an answer yet, and 0.22 and 0.20 are tried before "does not fit".
    shares = (0.24, 0.22, 0.20)

    def small(share, name="m08-1.5b"):
        return Config(name, model=E.SMALL_MODEL, max_len=32_768, fp8_weights=False,
                      pool_tokens=32_768 + 64, gpu_fraction=share)
    if a.dry_run:
        show(ad, big)
        show(ad, small(shares[0]), f" then {shares[1]} and {shares[2]} if refused")
        print("  the 1.5B starts once alone first, so its compile does not count against the room")
        return
    res = Result("m08", a, ["beside"])
    ids = mini(tok)

    def beside(entry):
        if not entry.get("small_compiled"):
            with E.serving(ad, small(shares[0], "m08-1.5b-alone"), res):
                pass
            entry["small_compiled"] = True
            res.save()
        with started(ad, big, res, entry) as (u7, _):
            entry["parsed_7b"] = entry.pop("parsed")
            for share in shares:
                c = small(share)
                try:
                    with E.serving(ad, c, res, beside=True) as (u1, l1):
                        entry["share"] = share
                        entry["parsed_1.5b"] = E.parsed_log(ad, l1)
                        entry["card_used_mib"] = E.card_used_mib()
                        both(entry, u7, u1, c)
                        return
                except E.StartFailed as e:
                    entry.setdefault("refused", {})[str(share)] = str(e)
                    res.save()
        raise RuntimeError("the 1.5B does not start beside the 7B and its session at any share "
                           "tried: the plan's surprise 7")

    def both(entry, u7, u1, c):
        def steps(url, cfg, n=E.ANSWER):
            return E.send(ad, url, cfg, ids=ids, max_tokens=n)
        alone = {"7b": [steps(u7, big) for _ in range(RUNS + 1)][1:],
                 "1.5b": [steps(u1, c) for _ in range(RUNS + 1)][1:]}
        # The 1.5B's step is shorter, so it writes more tokens to still run at the 7B's end.
        pairs = [together([lambda: steps(u7, big), lambda: steps(u1, c, 600)])
                 for _ in range(RUNS)]
        entry["tpot_ms_alone"] = {k: med([r["tpot_ms"] for r in v]) for k, v in alone.items()}
        entry["tpot_ms_together"] = {"7b": med([p[0]["tpot_ms"] for p in pairs]),
                                     "1.5b": med([p[1]["tpot_ms"] for p in pairs])}
        res.save()
        E.send(ad, u7, big, ids=turns[0]["ids"], max_tokens=SHORT)
        r = E.send(ad, u7, big, ids=turns[1]["ids"], max_tokens=SHORT)
        entry["warm_A2_beside"] = {k: r[k] for k in ("cached_tokens", "ttft_s")}

    res.arm("beside", beside)


# ------------------------------------------------------------------ prepare and report

def prepare(a):
    """Download the 2 models and write the YaRN copy SGLang and TensorRT-LLM read."""
    if a.dry_run:
        print(f"  snapshot_download({E.MODEL!r}) -> {a.yarn_dir}, config.json with rope_scaling "
              f"{json.dumps(E.YARN_CONFIG)} and max_position_embeddings {E.MAX_LEN:,}")
        print(f"  snapshot_download({E.SMALL_MODEL!r})")
        return
    from huggingface_hub import snapshot_download
    snapshot_download(E.SMALL_MODEL)
    print(write_yarn_copy(pathlib.Path(snapshot_download(E.MODEL)), pathlib.Path(a.yarn_dir)))


def write_yarn_copy(src, dst):
    """Links to the downloaded files and a config.json that says 131,072 tokens in both places.

    The rope_scaling block alone is not enough. SGLang 0.5.20 ignores its factor when
    original_max_position_embeddings is present (utils/hf_transformers/common.py,
    get_context_length), and TensorRT-LLM 1.2.1 ignores it for YaRN
    (_torch/models/modeling_utils.py, infer_max_seq_len). Both then read
    max_position_embeddings, which Qwen ships as 32,768: SGLang refuses to start and
    TensorRT-LLM lowers its limit with a warning. Chapter 6 sets both fields for vLLM.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != "config.json" and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f.resolve())
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["rope_scaling"] = dict(E.YARN_CONFIG)
    cfg["max_position_embeddings"] = E.MAX_LEN
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return dst


def m(entry, *path):
    """entry[path...], through a median if one is there, or None."""
    for k in path:
        entry = entry.get(k) if isinstance(entry, dict) else None
    return entry.get("median") if isinstance(entry, dict) and "median" in entry else entry


def measured(name, arms):
    """The lines that answer each id's prediction, from whatever arms are finished."""
    def rows(label, entry, *fields):
        return f"{label}: " + ", ".join(f"{t} {m(entry, *p)}" for t, p in fields)
    out = []
    for key, e in arms.items():
        if not e.get("ok"):
            out.append(f"{key}: no result, {str(e.get('error'))[:160]}")
        elif name in ("smoke",):
            out.append(f"{key}: passed")
        elif name == "m01":
            out.append(rows(key, e, ("pool", ("parsed", "pool_tokens")),
                            ("backend", ("parsed", "attention_backend")),
                            ("runner", ("parsed", "runner")), ("chunk", ("parsed", "prefill_chunk")),
                            ("fact recovered", ("planted_fact", "recovered"))))
        elif name == "m02" and key == "host_stages":
            out.append(rows(key, e, *[(f"{s} at {n} new", (s, str(n), "seconds"))
                                      for s in ("tokenizer", "rust_tokenizer", "hashing")
                                      for n in LENGTHS]))
        elif name == "m02":
            out.append(f"{key}: " + (e.get("skipped") or ", ".join(
                f"{k} {m(v, 'ttft_s')} s" for k, v in e["conditions"].items())))
        elif name == "m03":
            out.append(rows(key, e, ("runner", ("parsed", "runner")),
                            ("overlap", ("parsed", "async_scheduling")),
                            ("pool", ("parsed", "pool_tokens")), ("TPOT ms", ("batch1", "tpot_ms"))))
        elif name == "m04":
            s = e["summary"]
            out.append(f"{key}: cached {[m(t, 'cached_tokens') for t in s['turns'].values()]}, "
                       f"hit {s['hit_rate']}, wait {s['total_wait_s']} s; the simulator "
                       f"{e['simulated_cached_tokens']}")
        elif name == "m05":
            out.append(f"{key}: " + (rows("steps", e, ("TPOT ms", ("decode_steps", "tpot_ms")),
                                          ("slice s", ("prefill_slice", "ttft_s")))
                                     if key == "profile" else
                                     rows("the plugin", e, ("backend", ("parsed", "attention_backend")),
                                          ("runner", ("parsed", "runner")),
                                          ("TPOT ms", ("mini_tpot_ms",)))))
        elif name == "m06":
            out.append(f"{key}: pools {e['pool_tokens']}, TPOT ms "
                       f"{ {k: m(v) for k, v in e['tpot_ms'].items()} }, cached "
                       f"{ {k: m(v, 'cached_tokens') for k, v in e['summary'].items()} }")
        elif name == "m07":
            out.append(rows(key, e, ("wake s", ("wake_s",)), ("GiB held", ("gib_held",)),
                            ("GiB in use asleep", ("gib_needed",)),
                            ("fits 16 GiB", ("fits_16_gib_instance",))))
        elif name == "m08":
            out.append(f"{key}: share {e['share']}, alone "
                       f"{ {k: m(v) for k, v in e['tpot_ms_alone'].items()} } ms, together "
                       f"{ {k: m(v) for k, v in e['tpot_ms_together'].items()} } ms, warm turn "
                       f"{e['warm_A2_beside']}")
    return out


def report(a):
    for name in ORDER:
        r = read_result(name)
        print(f"\n{name}  {'complete' if r and r.get('ok') else 'incomplete' if r else 'not run'}")
        if PREDICTIONS.get(name):
            print(f"  predicted  {PREDICTIONS[name]}")
        for line in measured(name, (r or {}).get("arms") or {}):
            print(f"  measured   {line}")
    return win(a)


def win(a):
    """The session's total wait, defaults against the 2 settings, into baseline.json.

    m04 sends token ids, so the tokenizer's time is added from m02: 6 turns of the default
    one to the default run and of the Rust one to the other. Written only when all 4
    numbers were measured.
    """
    default, tier, host_s = arm("m04", "vllm"), arm("m04", "vllm_host_tier"), arm("m02", "host_stages")
    slow, fast = m(host_s or {}, "tokenizer", "50", "seconds"), m(host_s or {}, "rust_tokenizer", "50",
                                                                "seconds")
    if not (default and tier) or slow is None or fast is None:
        print("\nthe win is not written: it needs m04's 2 vLLM runs and both tokenizers from m02")
        return None
    out = {"ch08_session_wait_default_s": round(default["summary"]["total_wait_s"] + 6 * slow, 2),
           "ch08_session_wait_tier14_rust_s": round(tier["summary"]["total_wait_s"] + 6 * fast, 2),
           "ch08_hit_rate_default": default["summary"]["hit_rate"],
           "ch08_hit_rate_tier14": tier["summary"]["hit_rate"]}
    print("\nthe win: " + json.dumps(out))
    if not a.dry_run:
        prompts.measure.write_baseline(out)
    return out


SUBS = {"smoke": smoke, "m01": m01, "m02": m02, "m03": m03, "m04": m04, "m05": m05, "m06": m06,
        "m07": m07, "m08": m08}


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("id", nargs="?", choices=ORDER + ["all", "prepare", "report"])
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fresh", action="store_true",
                   help="set the id's earlier result aside and measure every arm again")
    p.add_argument("--engines", default="vllm,sglang,trtllm", help="comma list; vllm always runs")
    p.add_argument("--vllm", default=E.VERSIONS["vllm"])
    p.add_argument("--sglang", default=E.VERSIONS["sglang"])
    p.add_argument("--trtllm", default=E.VERSIONS["trtllm"])
    p.add_argument("--vllm-bin", help="the bin/ folder of vLLM's environment")
    p.add_argument("--sglang-bin", help="the bin/ folder of SGLang's environment")
    p.add_argument("--trtllm-bin", help="the bin/ folder of TensorRT-LLM's environment")
    p.add_argument("--yarn-dir", default=str(HERE / "models" / "qwen2.5-7b-yarn"))
    p.add_argument("--trtllm-dir", default=str(HERE / "models" / "qwen2.5-7b-yarn-fp8"))
    p.add_argument("--corpus-root", help="vLLM's source folder, when vllm is not importable")
    p.add_argument("--stop-after", type=float, default=B.MINUTES, help="session limit, minutes")
    p.add_argument("--max-cost", type=float, default=B.COST, help="session limit, dollars")
    p.add_argument("--price", type=float, default=B.GPU_PER_HOUR, help="the card, dollars an hour")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    a.engines = [e for e in E.ADAPTERS if e == "vllm" or e in a.engines.split(",")]
    a.yarn_dir, a.trtllm_dir = os.path.expanduser(a.yarn_dir), os.path.expanduser(a.trtllm_dir)
    if a.list:
        print("\n".join(ORDER))
        return 0
    if a.id is None:
        parser().error("give an id, all, prepare or report")
    if a.id == "report":
        report(a)
        return 0
    if not a.dry_run:
        problem = B.lost_when_stopped(E.RESULTS)
        if problem:
            raise SystemExit(f"refused: {problem}")
        E.budget = B.Budget(E.RESULTS / "session.json", a.stop_after, a.max_cost, a.price)
    try:
        if a.id == "prepare":
            prepare(a)
            return 0
        for name in ORDER if a.id == "all" else [a.id]:
            print(f"{name}: {TITLES[name]}  (about {MINUTES[name]} L4 minutes; {E.budget.line()})",
                  flush=True)
            SUBS[name](a)
    except B.OutOfTime as e:
        print(f"stopped: {e}. What finished is in {E.RESULTS}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
