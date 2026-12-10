#!/usr/bin/env python3
"""Chapter 4's measurements, one subcommand each, on the machine each one names.

  python run.py --list                 the ids that run on a rented NVIDIA L4, in run order
  python run.py --list --machine spark the ids for another machine: l4, spark, amd, api, none
  python run.py m01                    one measurement; writes results/m01.json
  python run.py all                    every id --list prints; one failure never stops the rest
  python run.py m01 --dry-run          print every command and check the config; no GPU needed
  python run.py compare m02 --against ~/ch4-mine   your results/m02.json beside the book's; exit 1 past 15%

Pins: vLLM 0.30.0, PyTorch 2.13.0, transformers 5.17.0, accelerate 1.16.0, llama.cpp v1.0.0,
Qwen/Qwen2.5-7B-Instruct in bf16, greedy, the mini-session's first turn: 1,457 prompt tokens
by chapter 2's estimate and 180 output tokens. Every result carries a run log with the
accelerator, its driver, the CPU and host memory, and the exact commands.

  m01  the offload ablation, llama.cpp and transformers          rented L4, host RAM > 16 GB
  m02  the fixture on a DGX Spark, chapter 2's command           DGX Spark
  m03  the 2 phases under a power cap, swept down from default   rented L4 with root
  m04  output tokens per dollar on the L4, derived               no machine
  m05  the fixture on an AMD Instinct card, 2 attention backends  rented MI350X (the book's run)
  m06  one 180-token answer timed from Groq and Cerebras APIs    API keys; optional exercise
  m07  the 2 phases under a locked SM clock                       DGX Spark (sudo)
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import logparse  # noqa: E402

mini = common.mini
SERVE_FLAGS = ["--dtype", common.DTYPE, "--generation-config", "vllm"]   # chapter 2's command
# A unified-memory machine (the DGX Spark, an Arm host) shares one pool with its operating system,
# and vLLM 0.30.0 claims gpu_memory_utilization 0.92 of all of it by default (config/cache.py,
# line 103). kv_cache_memory_bytes overrides that fraction (line 234), so the Spark runs size the
# KV cache in bytes: 8 GiB, far above what one 1,457-token request needs.
UNIFIED_KV_BYTES = 8 * 1024 ** 3


def unified_memory_flags():
    import platform
    return (["--kv-cache-memory-bytes", str(UNIFIED_KV_BYTES)]
            if platform.machine() in ("aarch64", "arm64") else [])
CPU_LAYER_SPLITS = [0, 7, 14]
THREADS = [2, 4]
BENCH_DEPTH = 1457           # decode after the mini-session's prompt, chapter 2's estimate
LLAMA_TAG = common.PINS["llama.cpp"]
LLAMA_DIR = pathlib.Path(os.environ.get("CH4_LLAMA_DIR", common.RAW / f"llama.cpp-{LLAMA_TAG}"))
GGUF = pathlib.Path(os.environ.get("CH4_GGUF", common.RAW / "qwen2.5-7b-instruct-bf16.gguf"))
POWER_CAPS = ["default", 50, "min"]     # watts; the L4's default limit is also its maximum
# The AITER arm turns AITER on for attention only. VLLM_ROCM_USE_AITER=1 also enables AITER's
# GEMM, linear and RMSNorm kernels, whose switches default to True (vLLM 0.30.0, envs.py), so
# those 3 are set off; the default arm clears every inherited VLLM_ROCM_USE_AITER* variable.
AMD_ARMS = {
    "default": ([], {}),
    "aiter_fa": (["--attention-backend", "ROCM_AITER_FA"],
                 {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_LINEAR": "0",
                  "VLLM_ROCM_USE_AITER_TRITON_GEMM": "0", "VLLM_ROCM_USE_AITER_RMSNORM": "0"}),
}
API_PROVIDERS = {   # base URL, the key's variable, the variable naming the model to time
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "CH4_GROQ_MODEL"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "CH4_CEREBRAS_MODEL"),
}


class Ctx:
    def __init__(self, dry):
        self.dry = dry
        self.commands = []
        self.env_in_effect = None

    def note(self, cmd, what=""):
        text = common.shell(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        self.commands.append(text)
        if self.dry:
            print(f"  would run{(' (' + what + ')') if what else ''}: {text}")

    def sh(self, cmd, what="", log=None, timeout=7200, check=True, cwd=None, env=None):
        self.note(cmd, what)
        if self.dry:
            return None
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "w", encoding="utf-8") as f:
                p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                                   cwd=cwd, env=env)
        else:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                               env=env)
        if check and p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode}: {common.shell(cmd)}"
                               + (f"; see {log}" if log else f"\n{(p.stderr or '')[-3000:]}"))
        return p


def engine(ctx, flags, name, env_extra=None, clear_prefix=None):
    """Start `vllm serve` through chapter 2's harness. Returns (proc, url, cmd, logf, log).

    clear_prefix: environment variables starting with it are unset for this engine, so an
    image's own settings cannot change the arm."""
    log = common.RAW / f"serve-{name}-{common.now()}.log"
    if ctx.dry:
        env = " ".join(f"{k}={v}" for k, v in (env_extra or {}).items())
        ctx.note(f"{env + ' ' if env else ''}vllm serve {common.MODEL} --host 127.0.0.1 "
                 f"--port <free> --no-enable-prefix-caching {common.shell(flags)}", name)
        return None
    common.RAW.mkdir(parents=True, exist_ok=True)
    cleared = [k for k in os.environ if clear_prefix and k.startswith(clear_prefix)]
    saved = {k: os.environ.get(k) for k in list(env_extra or {}) + cleared}
    for k in cleared:
        os.environ.pop(k)
    os.environ.update(env_extra or {})
    ctx.env_in_effect = {k: v for k, v in os.environ.items() if k.startswith("VLLM_")}
    try:
        proc, url, cmd, logf = mini.start_engine(common.MODEL, list(flags), log)
    except SystemExit as e:                      # the harness exits on a failed start
        raise RuntimeError(str(e)) from None
    finally:
        for k, v in saved.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    ctx.commands.append(common.shell(cmd))
    return proc, url, cmd, logf, log


LONG_PROMPT_TOKENS = 32000   # report 5 saw the AMD kernel gap only at long context; Qwen2.5-7B
                             # stops at 32,768 tokens, so 32,000 in and 180 out fit


def long_steps(ctx, url, what):
    """The same timing as steps(), on a prompt of exactly LONG_PROMPT_TOKENS token IDs."""
    if ctx.dry:
        ctx.note(f"POST /v1/completions x 1 warm-up + {common.RUNS} timed, a {LONG_PROMPT_TOKENS}-token "
                 f"prompt as token IDs, max_tokens={common.COMPLETION_TOKENS}", what)
        return None
    ids = common.padded_ids(LONG_PROMPT_TOKENS)
    mini.one_timed_request(url, common.MODEL, ids)
    timed = [mini.one_timed_request(url, common.MODEL, ids) for _ in range(common.RUNS)]
    return {"per_run": timed, **mini.summarize(timed)}


def steps(ctx, url, what):
    if ctx.dry:
        ctx.note(f"POST /v1/completions x 1 warm-up + {common.RUNS} timed, mini-session prompt, "
                 f"max_tokens={common.COMPLETION_TOKENS}, temperature 0, ignore_eos, stream", what)
        return None
    return mini.measure_steps(url, common.MODEL, common.RUNS)


# ------------------------------------------------------------------ m01, the offload ablation

CONVERT_VENV = common.RAW / "convert-venv"


def llama_setup(ctx):
    """llama.cpp at its pinned tag, built with CUDA, and Qwen2.5-7B converted to a bf16 GGUF.

    The converter's requirements pin their own torch, transformers and numpy (v1.0.0,
    requirements/requirements-convert_hf_to_gguf.txt), so they go into a venv of their own
    and never into the interpreter the measurements run on."""
    bench = LLAMA_DIR / "build" / "bin" / "llama-bench"
    if not (LLAMA_DIR / ".git").exists() or ctx.dry:
        ctx.sh(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
                "https://github.com/ggml-org/llama.cpp", str(LLAMA_DIR)], "llama.cpp source")
    if not ctx.dry:
        tag = common.out(["git", "-C", str(LLAMA_DIR), "describe", "--tags", "--exact-match"])
        if tag != LLAMA_TAG:
            raise RuntimeError(f"{LLAMA_DIR} is at {tag or 'no tag'}, not {LLAMA_TAG}")
    if not bench.exists() or ctx.dry:
        ctx.sh(["cmake", "-S", str(LLAMA_DIR), "-B", str(LLAMA_DIR / "build"), "-DGGML_CUDA=ON",
                "-DCMAKE_BUILD_TYPE=Release"], "configure", log=common.RAW / "llama-cmake.log")
        ctx.sh(["cmake", "--build", str(LLAMA_DIR / "build"), "--target", "llama-bench", "-j"],
               "build llama-bench", log=common.RAW / "llama-build.log")
    if not GGUF.exists() or ctx.dry:
        vpy = CONVERT_VENV / "bin" / "python"
        ctx.sh([sys.executable, "-m", "venv", str(CONVERT_VENV)], "converter venv")
        ctx.sh([str(vpy), "-m", "pip", "install", "-r",
                str(LLAMA_DIR / "requirements" / "requirements-convert_hf_to_gguf.txt")],
               "converter requirements, in the venv", log=common.RAW / "convert-pip.log")
        snap = "<hf snapshot>" if ctx.dry else __import__("huggingface_hub").snapshot_download(common.MODEL)
        ctx.sh([str(vpy), str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(snap), "--outtype",
                "bf16", "--outfile", str(GGUF)], "convert to bf16 GGUF",
               log=common.RAW / "convert.log")
    return bench


def llama_bench_cmd(bench):
    """One llama-bench call covers the thread check and the 3 splits: every -ngl at every -t.

    -p 0 -n 180 -d 1457 times 180 generated tokens after a 1,457-token context, depth untimed.
    -nopo 1 turns off op offload, so the CPU computes the layers held in host memory.
    -r 5 is 5 repetitions. Flags read from llama.cpp v1.0.0, tools/llama-bench/llama-bench.cpp."""
    ngl = ",".join(str(common.ngl_for_cpu_layers(k)) for k in CPU_LAYER_SPLITS)
    return [str(bench), "-m", str(GGUF), "-ngl", ngl, "-t", ",".join(map(str, THREADS)),
            "-p", "0", "-n", str(common.COMPLETION_TOKENS), "-d", str(BENCH_DEPTH),
            "-r", str(common.RUNS), "-nopo", "1", "-o", "json"]


def fresh(path):
    """Remove a worker's earlier output, so a killed worker cannot leave last run's file."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return path


def number_or_none(worker_result, key):
    """The worker's value when it finished and the value is a number, else None, so the
    run's missing-field check counts it."""
    v = (worker_result or {}).get(key)
    return v if (worker_result or {}).get("ok") and isinstance(v, (int, float)) else None


def m01_fields(raw):
    """m01's fields from the worker files in `raw`, so a finished run can be read again
    without a GPU (`CH4_REUSE_RAW=1 python run.py m01`)."""
    f = {}
    hbw = common.read_json(raw / "hostbw.json") or {}
    ok_bw = bool(hbw.get("ok"))
    triad = {t["threads"]: t["best_gb_per_s"] for t in hbw.get("triad", [])} if ok_bw else {}
    f["host_triad_gb_per_s"] = triad or None
    f["h2d_gb_per_s"] = ({("pinned" if h["pinned"] else "pageable"): h["median_gb_per_s"]
                          for h in hbw.get("h2d", [])} or None) if ok_bw else None
    if not ok_bw:
        f["hostbw_error"] = hbw.get("error", "hostbw.py wrote no result; see hostbw.log")
    rows = logparse.llama_bench((raw / "llama-bench.json").read_text(encoding="utf-8"))
    f["llama_build"] = {k: rows[0].get(k) for k in ("build_commit", "build_number", "cpu_info",
                                                    "gpu_info", "backends")}
    step = {}
    for r in rows:
        k = common.N_LAYERS + 1 - r["n_gpu_layers"]
        med, spread = logparse.decode_step_ms(r)
        step[f"k{k}_t{r['n_threads']}"] = {"ms": med, "spread_ms": spread}
    f["llama_decode_step"] = step
    f["thread_verdict"], f["thread_ratio_4t_over_2t"] = common.thread_verdict(
        step["k7_t2"]["ms"], step["k7_t4"]["ms"])
    # The 2-term sum at each thread count, with the host bandwidth measured at that count
    # (Paolo, 2026-11-27): on some servers host bandwidth rises with threads.
    check = {}
    for t_ in THREADS:
        host, base = triad.get(t_), step.get(f"k0_t{t_}")
        if not host or not base:
            continue
        for k in CPU_LAYER_SPLITS:
            got = step.get(f"k{k}_t{t_}")
            pred = common.offload_step_ms(base["ms"], k, host)
            check[f"k{k}_t{t_}"] = {"predicted_ms": round(pred, 1),
                                   "measured_ms": got["ms"] if got else None,
                                   "measured_over_predicted": round(got["ms"] / pred, 3) if got else None,
                                   "host_gb_per_s": host}
    f["predicted_step_ms"] = check or None
    f["prediction_worst_error"] = (round(max(abs(v["measured_over_predicted"] - 1)
                                             for v in check.values()
                                             if v["measured_over_predicted"]), 3) if check else None)
    hf_steps, hf_errors = {}, {}
    for k in CPU_LAYER_SPLITS:
        h = common.read_json(raw / f"hf-k{k}.json") or {}
        hf_steps[f"k{k}"] = number_or_none(h, "decode_step_ms")
        if hf_steps[f"k{k}"] is None:
            hf_errors[f"k{k}"] = h.get("error", "the worker wrote no result; see its log")
    f["hf_decode_step_ms"] = hf_steps if all(v is not None for v in hf_steps.values()) else None
    f["hf_partial"] = hf_steps
    if hf_errors:
        f["hf_errors"] = hf_errors
    return f


def m01(ctx):
    if os.environ.get("CH4_REUSE_RAW") and not ctx.dry:
        return m01_fields(common.RAW)
    f = {}
    hb = common.RAW / "hostbw.json"
    if not ctx.dry:
        fresh(hb)
        for k in CPU_LAYER_SPLITS:
            fresh(common.RAW / f"hf-k{k}.json")
    ctx.sh([sys.executable, str(HERE / "hostbw.py"), "--threads", ",".join(map(str, THREADS)),
            "--out", str(hb)], "host and PCIe bandwidth", log=common.RAW / "hostbw.log", check=False)
    bench = llama_setup(ctx)
    out = common.RAW / "llama-bench.json"
    if not ctx.dry:
        fresh(out)
    cmd = llama_bench_cmd(bench)
    if ctx.dry:
        ctx.note(cmd, "llama-bench, 3 splits x 2 thread counts")
    else:
        ctx.note(cmd, "llama-bench")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        (common.RAW / "llama-bench.stderr.log").write_text(p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"llama-bench exit {p.returncode}; see llama-bench.stderr.log")
        out.write_text(p.stdout, encoding="utf-8")
    for k in CPU_LAYER_SPLITS:
        ctx.sh([sys.executable, str(HERE / "hf_offload.py"), "--cpu-layers", str(k), "--out",
                str(common.RAW / f"hf-k{k}.json")], f"transformers, {k} layers on the CPU",
               log=common.RAW / f"hf-k{k}.log", check=False)
    if ctx.dry:
        return None
    return m01_fields(common.RAW)


# ------------------------------------------------------------------ m02, the second machine

def m02(ctx):
    if ctx.dry:
        extra = unified_memory_flags()
        ctx.note([sys.executable, str(common.MINI / "measure.py"), "--serve", common.MODEL]
                 + (["--serve-args", " ".join(extra)] if extra else []),
                 "chapter 2's command, graphs off then on")
        return None
    try:
        r = mini.graphs_pair(common.MODEL, common.RUNS, extra=unified_memory_flags())   # measure.py adds --generation-config vllm
    except SystemExit as e:
        raise RuntimeError(str(e)) from None
    on = r["settings"]["graphs_on"]
    ctx.commands.append(common.shell(on["server_command"]))
    step, ttft = on["decode_step_ms"], on["ttft_s"]
    gbs = common.BOOK["decode_bytes_gb"] / (step / 1000)
    return {"decode_step_ms": step, "decode_step_spread_ms": on["decode_step_spread_ms"],
            "ttft_s": ttft, "ttft_spread_s": on["ttft_spread_s"],
            "graphs_off_over_on": r["graphs_off_over_on"],
            "achieved_gb_per_s": round(gbs, 1),
            "share_of_273_gb_per_s": round(gbs / common.BOOK["spark_gb_per_s"], 3),
            "predicted_step_ms_273": round(common.BOOK["decode_bytes_gb"] / common.BOOK["spark_gb_per_s"] * 1000, 1),
            "prefill_tflops_implied": round(common.BOOK["prefill_ops"] / ttft / 1e12, 1),
            "ch2_run_log": r.get("run_log")}


# ------------------------------------------------------------------ m03, the power cap

def smi_limits():
    """(current, default, min, max) power limit in watts; None for any value the driver
    prints as [N/A] or [Not Supported], as a machine without power control may."""
    q = common.out(["nvidia-smi", "--query-gpu=power.limit,power.default_limit,power.min_limit,"
                    "power.max_limit", "--format=csv,noheader,nounits"]).splitlines()
    if not q:
        raise RuntimeError("nvidia-smi printed no GPU")
    vals = []
    for v in q[0].split(","):
        try:
            vals.append(float(v.strip()))
        except ValueError:
            vals.append(None)
    if len(vals) != 4:
        raise RuntimeError(f"unexpected nvidia-smi power row: {q[0]!r}")
    return tuple(vals)


def cap_watts(caps, default, low, high):
    out = []
    for c in caps:
        w = default if c == "default" else low if c == "min" else float(c)
        if low <= w <= high and w not in out:
            out.append(w)
    return out


def set_limit(ctx, watts):
    """Set the limit, then read it back: a driver may exit 0 and leave the limit unchanged."""
    cmd = (["sudo", "-n"] if hasattr(os, "geteuid") and os.geteuid() != 0 else []) + \
        ["nvidia-smi", "-pl", f"{watts:g}"]
    p = ctx.sh(cmd, f"power limit {watts:g} W", check=False)
    if p is not None and p.returncode:
        raise RuntimeError(f"the driver refused {watts:g} W: {(p.stdout + p.stderr).strip()[-500:]}")
    if p is not None:
        now = smi_limits()[0]
        if now is None or abs(now - watts) > 1:
            raise RuntimeError(f"asked for {watts:g} W, the card reports a limit of {now} W")


class Sampler(threading.Thread):
    """nvidia-smi every 0.5 s: SM clock, memory clock, power draw, limit."""
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            s = logparse.smi_sample(common.out(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,"
                                                "power.draw,power.limit", "--format=csv,noheader,nounits"]))
            if s:
                self.rows.append(s)
            time.sleep(0.5)


def m03(ctx):
    if ctx.dry:
        engine(ctx, SERVE_FLAGS + unified_memory_flags(), "powercap")
        for c in POWER_CAPS:
            ctx.note(f"nvidia-smi -pl <{c}>, then read power.limit back", "power limit")
            steps(ctx, "<url>", f"at {c}")
        ctx.note("nvidia-smi -pl <the limit the card had before the run>", "restore")
        return None
    start, default, low, high = smi_limits()
    f = {"limits_w": {"start": start, "default": default, "min": low, "max": high}, "caps": {}}
    if None in (start, default, low, high):
        f["caps"] = None
        f["unsupported"] = "the driver prints no power limit on this machine, so no cap was set"
        return f
    proc, url, cmd, logf, _ = engine(ctx, SERVE_FLAGS + unified_memory_flags(), "powercap")
    try:
        for w in cap_watts(POWER_CAPS, default, low, high):
            key = f"{w:g}"
            try:
                set_limit(ctx, w)
                time.sleep(2)
                smp = Sampler()
                smp.start()
                try:
                    r = steps(ctx, url, f"{w:g} W")
                finally:
                    smp.stop.set()
                    smp.join()
            except Exception as e:          # keep the caps already measured
                f["caps"][key] = {"error": f"{type(e).__name__}: {e}"}
                continue
            med = lambda k: common.med_spread([x[k] for x in smp.rows])[0]
            f["caps"][key] = {"ttft_s": r["ttft_s"], "decode_step_ms": r["decode_step_ms"],
                              "decode_step_spread_ms": r["decode_step_spread_ms"],
                              "ttft_spread_s": r["ttft_spread_s"], "sm_mhz_median": med("sm_mhz"),
                              "mem_mhz_median": med("mem_mhz"), "power_w_median": med("power_w"),
                              "limit_w_median": med("limit_w"), "samples": len(smp.rows)}
    finally:
        mini.stop_engine(proc, logf)
        try:
            set_limit(ctx, start)
        except RuntimeError as e:
            f["restore_error"] = str(e)
    measured = [v for v in f["caps"].values() if "error" not in v]
    if len(measured) < 2:
        f["caps_measured"] = None              # one cap compares nothing: mark the run incomplete
    else:
        f["caps_measured"] = len(measured)
    return f


# ------------------------------------------------------------------ m07, a locked SM clock

# None runs at the driver's own clock. A power cap acts by lowering the SM clock (research
# report 3, from NVIDIA's nvidia-smi documentation). Where the driver prints no power limit,
# as the DGX Spark's 580.196.07 does (m03.json), locking the clock with -lgc sets that lever
# directly; an NVIDIA forum sweep on the Spark used the same command.
SM_LOCKS_MHZ = (None, 1800, 1400, 1000, 600)
LOCK_SLACK_MHZ = 60          # a median SM clock this far above a lock means the lock did not apply


def sudo_prefix():
    return ["sudo", "-n"] if hasattr(os, "geteuid") and os.geteuid() != 0 else []


def clock_cmd(mhz):
    return sudo_prefix() + (["nvidia-smi", "-rgc"] if mhz is None
                            else ["nvidia-smi", "-lgc", f"{mhz},{mhz}"])


def lock_clock(ctx, mhz):
    what = "reset the SM clock" if mhz is None else f"lock the SM clock at {mhz} MHz"
    p = ctx.sh(clock_cmd(mhz), what, check=False)
    if p is not None and p.returncode:
        raise RuntimeError(f"the driver refused to {what}: {(p.stdout + p.stderr).strip()[-500:]}")


class ClockSampler(threading.Thread):
    """nvidia-smi every 0.5 s: SM clock and power draw."""
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            s = logparse.smi_clock_sample(common.out(["nvidia-smi", "--query-gpu=clocks.sm,power.draw",
                                                      "--format=csv,noheader,nounits"]))
            if s:
                self.rows.append(s)
            time.sleep(0.5)


def lock_key(mhz):
    return "driver" if mhz is None else f"{mhz}"


def m07(ctx):
    if ctx.dry:
        engine(ctx, SERVE_FLAGS + unified_memory_flags(), "clocklock")
        for mhz in SM_LOCKS_MHZ:
            ctx.note(clock_cmd(mhz), "SM clock")
            steps(ctx, "<url>", "at " + ("the driver's clock" if mhz is None else f"{mhz} MHz"))
        ctx.note(clock_cmd(None), "restore the driver's clock")
        return None
    if sudo_prefix():
        p = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError("sudo needs a password: run `sudo -v` in this terminal, then this run")
    top = common.out(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"]).strip()
    f = {"max_sm_mhz": float(top) if top.replace(".", "", 1).isdigit() else None, "locks": {}}
    proc, url, cmd, logf, _ = engine(ctx, SERVE_FLAGS + unified_memory_flags(), "clocklock")
    try:
        for mhz in SM_LOCKS_MHZ:
            key = lock_key(mhz)
            try:
                lock_clock(ctx, mhz)
                time.sleep(2)
                smp = ClockSampler()
                smp.start()
                try:
                    r = steps(ctx, url, f"at {key} MHz")
                finally:
                    smp.stop.set()
                    smp.join()
            except Exception as e:          # keep the locks already measured
                f["locks"][key] = {"error": f"{type(e).__name__}: {e}"}
                continue
            sm = [x["sm_mhz"] for x in smp.rows]
            pw = [x["power_w"] for x in smp.rows if x["power_w"] is not None]
            row = {"ttft_s": r["ttft_s"], "decode_step_ms": r["decode_step_ms"],
                   "ttft_spread_s": r["ttft_spread_s"], "decode_step_spread_ms": r["decode_step_spread_ms"],
                   "sm_mhz_median": common.med_spread(sm)[0] if sm else None,
                   "power_w_median": common.med_spread(pw)[0] if pw else None, "samples": len(smp.rows)}
            if mhz is not None and row["sm_mhz_median"] is not None and row["sm_mhz_median"] > mhz + LOCK_SLACK_MHZ:
                row["error"] = f"asked for {mhz} MHz, the SM clock ran at a median of {row['sm_mhz_median']:g}"
            f["locks"][key] = row
    finally:
        mini.stop_engine(proc, logf)
        try:
            lock_clock(ctx, None)
        except RuntimeError as e:
            f["restore_error"] = str(e)
    measured = [v for v in f["locks"].values() if "error" not in v]
    f["locks_measured"] = len(measured) if len(measured) >= 2 else None
    return f



# ------------------------------------------------------------------ compare, your run against the book's

def numeric_leaves(obj, prefix=""):
    """Every number under a results file's fields, keyed by its path."""
    if isinstance(obj, bool):
        return {}
    if isinstance(obj, (int, float)):
        return {prefix: float(obj)}
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(numeric_leaves(v, f"{prefix}[{i}]"))
    return out


def compare(mid, mine_dir, tolerance=0.15, book_dir=None):
    """Print the book's values beside yours; return how many differ by more than the tolerance."""
    book_dir = pathlib.Path(book_dir or HERE / "results")
    book = numeric_leaves(json.loads((book_dir / f"{mid}.json").read_text())["fields"])
    mine = numeric_leaves(json.loads((pathlib.Path(mine_dir) / f"{mid}.json").read_text())["fields"])
    off = 0
    print(f"{mid}: the book's run against yours, tolerance {tolerance:.0%}")
    for key in sorted(book):
        b, m = book[key], mine.get(key)
        if m is None:
            print(f"  {key:45s} book {b:>12g}  yours   missing")
            off += 1
            continue
        ratio = m / b if b else float("inf") if m else 1.0
        flag = "" if abs(ratio - 1) <= tolerance else "  <- off"
        off += bool(flag)
        print(f"  {key:45s} book {b:>12g}  yours {m:>12g}  x{ratio:.2f}{flag}")
    return off

# ------------------------------------------------------------------ m04, tokens per dollar

def m04(ctx):
    step, usd = common.BOOK["l4_decode_step_ms_measured"], common.BOOK["l4_usd_per_hour"]
    ctx.note(f"1000 / {step} x 3600 / {usd}", "derived, no machine")
    if ctx.dry:
        return None
    return {"kind": "derived", "decode_step_ms": step, "usd_per_hour": usd,
            "tokens_per_second": round(1000 / step, 2),
            "output_tokens_per_dollar": round(common.tokens_per_dollar(step, usd)),
            "usd_per_hour_runpod_2026_12_07": common.BOOK["l4_usd_per_hour_runpod"],
            "output_tokens_per_dollar_runpod": round(common.tokens_per_dollar(
                step, common.BOOK["l4_usd_per_hour_runpod"])),
            "inputs_from": "chapter 2's L4 run, recorded in examples/mini-session/baseline.json on "
                           "the main branch (commit 7fe31fa), and chapter 2's rental price"}


# ------------------------------------------------------------------ m05, the AMD card

def m05(ctx):
    f = {}
    for arm, (flags, env) in AMD_ARMS.items():
        try:
            started = engine(ctx, SERVE_FLAGS + flags, f"amd-{arm}", env, clear_prefix="VLLM_ROCM_USE_AITER")
            if ctx.dry:
                steps(ctx, "<url>", arm)
                long_steps(ctx, "<url>", arm)
                continue
            proc, url, cmd, logf, log = started
            try:
                r = steps(ctx, url, arm)
                try:
                    rl = long_steps(ctx, url, f"{arm}, long prompt")
                except Exception as e:      # keep the short prompt's numbers
                    rl = {"error": f"{type(e).__name__}: {e}"}
            finally:
                mini.stop_engine(proc, logf)
        except Exception as e:              # keep the other arm's numbers
            f[arm] = {"error": f"{type(e).__name__}: {e}", "env": env, "vllm_env": ctx.env_in_effect}
            continue
        backend, cands, line = logparse.attention_backend(log.read_text(encoding="utf-8", errors="replace"))
        f[arm] = {"backend": backend, "candidates": cands, "log_line": line, "env": env,
                  "vllm_env": ctx.env_in_effect,
                  "decode_step_ms": r["decode_step_ms"], "ttft_s": r["ttft_s"],
                  "decode_step_spread_ms": r["decode_step_spread_ms"], "ttft_spread_s": r["ttft_spread_s"],
                  "long_prompt_tokens": LONG_PROMPT_TOKENS,
                  "long_decode_step_ms": rl.get("decode_step_ms"), "long_ttft_s": rl.get("ttft_s"),
                  "long_decode_step_spread_ms": rl.get("decode_step_spread_ms"),
                  "long_engine_prompt_tokens": (rl.get("per_run") or [{}])[0].get("engine_prompt_tokens"),
                  "long_error": rl.get("error")}
    if ctx.dry:
        return None
    a, b = f["default"].get("decode_step_ms"), f["aiter_fa"].get("decode_step_ms")
    f["default_over_aiter_decode"] = round(a / b, 3) if a and b else None
    a, b = f["default"].get("long_decode_step_ms"), f["aiter_fa"].get("long_decode_step_ms")
    f["default_over_aiter_decode_long"] = round(a / b, 3) if a and b else None
    return f


# ------------------------------------------------------------------ m06, SRAM chips by API

def api_once(base, key, model, prompt):
    import urllib.error
    import urllib.request
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_completion_tokens": common.COMPLETION_TOKENS, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.monotonic()
    lines = []
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                lines.append((time.monotonic() - t0, raw))
    except urllib.error.HTTPError as e:        # keep the provider's reason, which names the field
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:1500]}") from None
    return logparse.chat_sse(lines)


def api_models(base, key):
    import urllib.request
    req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return sorted(m["id"] for m in json.loads(r.read()).get("data", []))


def m06(ctx):
    f = {}
    prompt = common.mini_prompt_text()
    for name, (base, key_var, model_var) in API_PROVIDERS.items():
        ctx.note(f"POST {base}/chat/completions x 1 warm-up + {common.RUNS} timed, model=${model_var}, "
                 f"max_completion_tokens={common.COMPLETION_TOKENS}, temperature 0, stream", name)
        if ctx.dry:
            continue
        key, model = os.environ.get(key_var), os.environ.get(model_var)
        if not key:
            f[name] = {"skipped": f"{key_var} is not set"}
            continue
        try:
            if not model:
                f[name] = {"error": f"set {model_var} to one of the models this key lists",
                           "models": api_models(base, key)}
                continue
            api_once(base, key, model, prompt)
            runs = [api_once(base, key, model, prompt) for _ in range(common.RUNS)]
        except Exception as e:              # one provider's refusal never stops the other
            f[name] = {"model": model, "error": f"{type(e).__name__}: {e}"}
            continue
        step, sp = common.med_spread([x["decode_step_ms"] for x in runs])
        ttft, tsp = common.med_spread([x["ttft_s"] for x in runs])
        f[name] = {"model": model, "decode_step_ms": step, "decode_step_spread_ms": sp,
                   "ttft_s": ttft, "ttft_spread_s": tsp, "per_run": runs,
                   "reasoning_tokens_seen": any(x.get("reasoning_chunks") for x in runs),
                   "kind": "measured from outside: network included, hardware not named by the API"}
    return None if ctx.dry else f


# id, function, title, machine, minutes on that machine (estimates), the fields it must fill
MEASUREMENTS = [
    ("m04", m04, "Output tokens per dollar on the L4", "none", 0,
     ["output_tokens_per_dollar"]),
    ("m01", m01, "The offload ablation: 0, 7 and 14 layers in host memory", "l4", 45,
     ["host_triad_gb_per_s", "h2d_gb_per_s", "llama_decode_step", "thread_verdict",
      "predicted_step_ms", "hf_decode_step_ms"]),
    ("m03", m03, "The 2 phases under a power cap", "l4", 10,
     ["limits_w", "caps", "caps_measured"]),
    ("m02", m02, "The fixture on a DGX Spark", "spark", 15,
     ["decode_step_ms", "ttft_s", "share_of_273_gb_per_s", "prefill_tflops_implied"]),
    ("m05", m05, "The fixture on an AMD Instinct card, default and AITER attention", "amd", 25,
     ["default", "aiter_fa", "default_over_aiter_decode", "default_over_aiter_decode_long"]),
    ("m06", m06, "One answer timed from Groq and Cerebras", "api", 2, []),
    ("m07", m07, "The 2 phases under a locked SM clock", "spark", 12,
     ["max_sm_mhz", "locks", "locks_measured"]),
]
BY_ID = {m[0]: m for m in MEASUREMENTS}
MACHINES = ("l4", "spark", "amd", "api", "none")


def run_one(mid, dry):
    _, fn, title, machine, est, fields = BY_ID[mid]
    ctx = Ctx(dry)
    print(f"{mid}: {title}  [{machine}; about {est} minutes]")
    payload = {"id": mid, "title": title, "machine": machine}
    try:
        got = fn(ctx)
        if dry:
            return 0
        payload["fields"] = got
        missing = [k for k in fields if (got or {}).get(k) is None]
        if missing:
            payload["missing_fields"] = missing
        ok = not missing
    except Exception as e:
        if dry:
            print(f"  DRY-RUN FAILED: {type(e).__name__}: {e}")
            return 1
        payload["error"] = f"{type(e).__name__}: {e}"
        payload["traceback"] = traceback.format_exc()[-6000:]
        ok = False
    payload["commands"] = ctx.commands
    payload["run_log"] = common.run_log(extra={"vllm_env": {k: v for k, v in os.environ.items()
                                                             if k.startswith("VLLM_")}})
    path = common.write_result(mid, payload)
    print(f"  {'ok' if ok else 'FAILED or incomplete (recorded in the file)'}: {path}")
    return 0 if ok else 1


def dry_checks():
    problems = []
    if [common.ngl_for_cpu_layers(k) for k in CPU_LAYER_SPLITS] != [29, 22, 15]:
        problems.append("the -ngl mapping no longer gives 29, 22, 15 for 0, 7, 14 CPU layers")
    if mini.count_tokens(common.mini_prompt_text()) != BENCH_DEPTH:
        problems.append("the mini-session prompt no longer estimates to 1,457 tokens")
    if sorted(BY_ID) != [f"m{i:02d}" for i in range(1, 8)]:
        problems.append(f"measurement ids are not m01..m07: {sorted(BY_ID)}")
    return problems


def machines_of(m):
    return m[3] if isinstance(m[3], tuple) else (m[3],)


def ids_for(machine):
    want = {"l4": ("l4", "none")}.get(machine, (machine,))
    return [m[0] for m in MEASUREMENTS if set(machines_of(m)) & set(want)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", help="a measurement id, or 'all' for every id --list prints")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--machine", default="l4", choices=MACHINES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--against", metavar="DIR",
                    help="with compare: the folder holding your results, for example $CH4_RESULTS")
    ap.add_argument("--tolerance", type=float, default=0.15,
                    help="with compare: the largest ratio gap that still counts as a match")
    ap.add_argument("compare_id", nargs="?", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.what == "compare":
        if not (a.compare_id and a.against):
            print("usage: run.py compare <id> --against <your results folder>", file=sys.stderr)
            return 2
        return 1 if compare(a.compare_id, a.against, a.tolerance) else 0
    if a.list:
        print("\n".join(ids_for(a.machine)))
        return 0
    if not a.what:
        ap.print_help()
        return 2
    ids = ids_for(a.machine) if a.what == "all" else [a.what]
    if any(i not in BY_ID for i in ids):
        print(f"unknown measurement {a.what}; see --list", file=sys.stderr)
        return 2
    if a.dry_run:
        for p in dry_checks():
            print("CONFIG PROBLEM:", p)
        if dry_checks():
            return 1
    rc = 0
    for mid in ids:
        rc |= run_one(mid, a.dry_run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
