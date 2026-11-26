#!/usr/bin/env python3
"""The 2 bandwidths the offload sum needs: host memory, and host to GPU.

  python hostbw.py --threads 2,4 --out results/raw/hostbw.json

Host memory: a STREAM-style triad, a = b + s * c, on float32 arrays far larger than the last
level cache, run through PyTorch on the CPU at each thread count. It counts 3 arrays of bytes
per pass (read b, read c, write a) and reports the best of the passes, as STREAM does.

Host to GPU: one pinned 1 GiB tensor copied to the GPU, timed with the device synchronized,
median of the passes; the same for a pageable tensor, which is what a plain .to("cuda") moves.
"""
import argparse
import json
import statistics
import time

TRIAD_ELEMENTS = 1 << 27      # 128 Mi float32 = 512 MiB per array, 1.5 GiB for the 3
COPY_BYTES = 1 << 30          # 1 GiB
PASSES = 7


def triad_gb_per_s(threads, elements=TRIAD_ELEMENTS, passes=PASSES):
    import torch
    torch.set_num_threads(threads)
    b = torch.rand(elements)
    c = torch.rand(elements)
    a = torch.empty(elements)
    torch.add(b, c, alpha=3.0, out=a)            # first touch, not timed
    times = []
    for _ in range(passes):
        t0 = time.perf_counter()
        torch.add(b, c, alpha=3.0, out=a)
        times.append(time.perf_counter() - t0)
    moved = 3 * elements * 4
    return {"threads": threads, "best_gb_per_s": round(moved / min(times) / 1e9, 2),
            "median_gb_per_s": round(moved / statistics.median(times) / 1e9, 2),
            "bytes_per_pass": moved, "passes": passes}


def h2d_gb_per_s(pinned, nbytes=COPY_BYTES, passes=PASSES):
    import torch
    src = torch.empty(nbytes, dtype=torch.uint8)
    if pinned:
        src = src.pin_memory()
    dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst.copy_(src, non_blocking=pinned)
    torch.cuda.synchronize()
    times = []
    for _ in range(passes):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=pinned)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return {"pinned": pinned, "median_gb_per_s": round(nbytes / statistics.median(times) / 1e9, 2),
            "best_gb_per_s": round(nbytes / min(times) / 1e9, 2), "bytes": nbytes,
            "passes": passes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="2,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    import os
    result = {"ok": False}
    try:
        counts = [int(t) for t in a.threads.split(",")] + [os.cpu_count()]
        result["triad"] = [triad_gb_per_s(t) for t in sorted(set(counts))]
        if not a.no_gpu:
            result["h2d"] = [h2d_gb_per_s(True), h2d_gb_per_s(False)]
        result["ok"] = True
    except Exception as e:  # recorded, never raised: run.py reads the file
        result["error"] = f"{type(e).__name__}: {e}"
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
