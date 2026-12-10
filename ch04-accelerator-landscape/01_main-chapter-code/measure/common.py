"""Shared pieces for chapter 4's measurements: pins, book constants, the run log, results.

Every measurement writes results/<id>.json with the measured fields, the exact commands, and
a run log naming the machine it ran on: the accelerator, its driver, the CPU and host memory,
and the versions of every engine involved.
"""
import datetime
import importlib.metadata
import json
import os
import pathlib
import platform
import shlex
import statistics
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MINI = REPO_ROOT / "examples" / "mini-session"
RESULTS = pathlib.Path(os.environ.get("CH4_RESULTS", HERE / "results"))
RAW = RESULTS / "raw"

sys.path.insert(0, str(MINI))
import measure as mini  # noqa: E402  chapter 2's harness: prompt, engine start/stop, timing

MODEL = "Qwen/Qwen2.5-7B-Instruct"
DTYPE = "bfloat16"
PINS = {"vllm": "0.30.0", "torch": "2.13.0", "transformers": "5.17.0", "accelerate": "1.16.0",
        "llama.cpp": "v1.0.0"}
RUNS = 5                                   # timed runs per setting; the book prints the median
COMPLETION_TOKENS = mini.COMPLETION_TOKENS  # 180, the mini-session's answer length
N_LAYERS = 28                              # Qwen2.5-7B, config.json num_hidden_layers

# Book constants, each with where the book takes it from. Nothing here is a measurement made
# by this folder; the predictions below are the arithmetic the chapter checks its runs against.
BOOK = {
    "decode_bytes_gb": 14.1,         # ch2: bf16 weights one decode step streams
    "layer_weights": 6.5e9,          # ch2: weights in the 7 matrices x 28 layers
    "prefill_ops": 19e12,            # ch2 and ch3: 2 x 6.5e9 x 1,457
    "l4_hbm_gb_per_s": 300.0,        # NVIDIA L4 product page
    "l4_dense_bf16_tflops": 121.0,   # NVIDIA L4 product page
    "l4_usd_per_hour": 0.71,         # ch2's rental price
    "l4_usd_per_hour_runpod": 0.69,  # Runpod secure cloud, read 2026-12-07; the price chapter 4 prints
    "l4_decode_step_ms_measured": 56.77,  # ch2's L4 run, recorded in baseline.json (commit 7fe31fa)
    "l4_ttft_s_measured": 0.394,     # ch2's L4 run, recorded in baseline.json (commit 7fe31fa)
    "spark_gb_per_s": 273.0,         # NVIDIA DGX Spark product page, "Memory Bandwidth: 273 GB/s"
    "host_gb_per_s_report1": 15.0,   # REPORTED, research report 1's assumed host bandwidth
}
BOOK["layer_gb"] = BOOK["layer_weights"] * 2 / N_LAYERS / 1e9     # about 0.464 GB in bf16


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def med_spread(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.median(vals), max(vals) - min(vals)


def out(cmd, timeout=60):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def host_info():
    """CPU model, cores, threads and host memory, so the host-memory runs name their host."""
    info = {"machine": platform.machine(), "logical_cpus": os.cpu_count()}
    for line in out(["lscpu"]).splitlines():
        k, _, v = line.partition(":")
        if k.strip() in ("Model name", "Core(s) per socket", "Socket(s)", "Thread(s) per core",
                         "NUMA node(s)", "L3 cache"):
            info[k.strip()] = v.strip()
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                info["mem_total_gb"] = round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        pass
    return info


def parse_nvidia_smi_gpus(text):
    """Rows of `nvidia-smi --query-gpu=name,driver_version,power.default_limit,
    power.min_limit,power.max_limit --format=csv,noheader,nounits`."""
    gpus = []
    for r in text.splitlines():
        parts = [s.strip() for s in r.split(",")]
        if len(parts) == 5:
            gpus.append(dict(zip(("name", "driver", "power_default_w", "power_min_w",
                                  "power_max_w"), parts)))
    return gpus


def accelerator_info():
    """NVIDIA through nvidia-smi, AMD through rocm-smi; whichever answers."""
    gpus = parse_nvidia_smi_gpus(out(["nvidia-smi", "--query-gpu=name,driver_version,"
                                      "power.default_limit,power.min_limit,power.max_limit",
                                      "--format=csv,noheader,nounits"]))
    if gpus:
        header = out(["nvidia-smi"])
        cuda = header.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in header else None
        return {"vendor": "nvidia", "gpus": gpus, "cuda_supported_by_driver": cuda}
    rocm = out(["rocm-smi", "--showproductname", "--json"])
    if rocm:
        return {"vendor": "amd", "rocm_smi": rocm[:4000],
                "amd_smi_version": out(["amd-smi", "version"]) or None}
    return {"vendor": None}


def run_log(command=None, extra=None):
    torch_line = out([sys.executable, "-c",
                      "import torch; print(torch.version.cuda, getattr(torch.version, 'hip', None))"])
    log = {
        "utc": now(),
        "accelerator": accelerator_info(),
        "host": host_info(),
        "torch_cuda_hip": torch_line or None,
        "python": platform.python_version(),
        "versions": {p: pkg_version(p) for p in ("vllm", "torch", "transformers", "accelerate")},
        "pins": PINS,
        "model": MODEL,
        "dtype": DTYPE,
        "argv": [sys.executable] + sys.argv,
    }
    if command is not None:
        log["command"] = command
    if extra:
        log.update(extra)
    off = {p: {"pinned": v, "installed": log["versions"][p]} for p, v in PINS.items()
           if p in log["versions"] and log["versions"][p] not in (None, v)}
    if off:
        log["WARNING_off_pin"] = off
    return log


def shell(cmd):
    return " ".join(shlex.quote(str(c)) for c in cmd)


def write_result(mid, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{mid}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path):
    path = pathlib.Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ngl_for_cpu_layers(k):
    """llama.cpp -ngl for k of 28 layers in host memory, with the output head on the GPU.

    llama.cpp v1.0.0, src/llama-model.cpp: i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0),
    and index n_layer is the output layer, so the CPU gets layers 0 .. k-1 and the head stays
    on the GPU whenever n_gpu_layers >= 1.
    """
    if not 0 <= k < N_LAYERS:
        raise ValueError(f"k must be 0 to {N_LAYERS - 1}, not {k}")
    return N_LAYERS + 1 - k


def predicted_step_ms(k, gpu_gb_per_s, host_gb_per_s):
    """The plan's 2-term sum: the GPU's bytes over its bandwidth plus the host's over its own."""
    host_gb = k * BOOK["layer_gb"]
    gpu_gb = BOOK["decode_bytes_gb"] - host_gb
    return (gpu_gb / gpu_gb_per_s + host_gb / host_gb_per_s) * 1000


def offload_step_ms(step_k0_ms, k, host_gb_per_s):
    """The 2-term sum built on a measured all-GPU step: the GPU keeps its share of that step,
    and the host's k layers cost their bytes over the host bandwidth."""
    host_gb = k * BOOK["layer_gb"]
    return step_k0_ms * (1 - host_gb / BOOK["decode_bytes_gb"]) + host_gb / host_gb_per_s * 1000


def thread_verdict(step_2t_ms, step_4t_ms, tolerance=0.05):
    """'holds' when 4 threads leave the step within `tolerance` of the 2-thread step.

    If the step holds, the CPU's layers wait on memory and the 2-term sum stands. If it
    shortens, the CPU's arithmetic sets the second term (chapter 4 plan, 2026-11-26).
    """
    ratio = step_4t_ms / step_2t_ms
    return ("holds" if ratio >= 1 - tolerance else "shortens"), round(ratio, 3)


def tokens_per_dollar(decode_step_ms, usd_per_hour):
    """Output tokens per dollar at a batch of one: tokens per second x 3,600 / dollars per hour."""
    return 1000.0 / decode_step_ms * 3600 / usd_per_hour


def mini_prompt_text():
    """The mini-session's first-turn prompt, assembled by chapter 2's harness."""
    return mini.build_prompt()


def padded_ids(length):
    """Token IDs of exactly `length`: the mini-session prompt extended with more of the same
    repository text, so a long prompt stays realistic code (chapter 3's method)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = tok(mini_prompt_text(), add_special_tokens=False)["input_ids"]
    if length <= len(base):
        return base[:length]
    filler = tok("\n" + "".join(p.read_text(encoding="utf-8") for p in mini.repo_files()),
                 add_special_tokens=False)["input_ids"]
    ids = list(base)
    while len(ids) < length:
        ids.extend(filler)
    return ids[:length]
