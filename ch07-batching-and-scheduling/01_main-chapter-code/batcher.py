#!/usr/bin/env python3
"""batcher.py: a continuous batcher small enough to read in one sitting.

It builds every step the way vLLM 0.30.0's scheduler does (vllm/v1/core/sched/scheduler.py):
the running list first, in order, each request taking the tokens it still needs, capped by
the long-prefill threshold and by what is left of the step budget; then the waiting queue,
first come first served, while budget and sequence slots remain. A request whose prompt is
finished emits its first token in the step that finished it, and one token a step after.

It leaves out what the chapter does not need: the KV cache pool and preemption (chapter 6),
prefix caching, and vLLM's scheduler overlap, which can delay a new request by one more step.
Steps are numbered from 1.

  python batcher.py                 the three cases the chapter prints
  python batcher.py --self-test
"""
import argparse
from dataclasses import dataclass


@dataclass
class Request:
    name: str
    prompt: int            # prompt tokens to prefill
    answer: int            # tokens to emit
    arrive: int = 1        # the first step it can be scheduled in
    done: int = 0          # prompt tokens prefilled so far
    emitted: int = 0
    first_step: int = None
    last_step: int = None


def run(requests, budget=2048, threshold=0, max_seqs=256, static_batch=0):
    """Schedule `requests` step by step; returns them with first_step and last_step set.

    budget is --max-num-batched-tokens, threshold --long-prefill-token-threshold (0 = off),
    max_seqs --max-num-seqs. static_batch > 0 admits a new group of that many only when the
    running list is empty, which is static batching.
    """
    pending = sorted(requests, key=lambda r: r.arrive)
    waiting, running, step = [], [], 0
    while pending or waiting or running:
        step += 1
        while pending and pending[0].arrive <= step:
            waiting.append(pending.pop(0))
        left, scheduled = budget, []
        for r in running:                                   # the running list first
            if left == 0:
                break
            need = r.prompt - r.done if r.done < r.prompt else 1
            if 0 < threshold < need:
                need = threshold
            take = min(need, left)
            scheduled.append((r, take))
            left -= take
        if static_batch and running:
            admit = 0
        elif static_batch:
            admit = static_batch
        else:
            admit = max_seqs - len(running)
        while waiting and left > 0 and admit > 0:           # then the waiting queue
            r = waiting.pop(0)
            need = r.prompt
            if 0 < threshold < need:
                need = threshold
            take = min(need, left)
            running.append(r)
            scheduled.append((r, take))
            left -= take
            admit -= 1
        for r, take in scheduled:
            if r.done < r.prompt:
                r.done += take
                if r.done == r.prompt:                       # the step that ends the prompt
                    r.emitted, r.first_step = 1, step
            else:
                r.emitted += 1
            if r.first_step is not None and r.emitted >= r.answer:
                r.last_step = step
        running = [r for r in running if r.last_step is None]
        if step > 100_000:
            raise RuntimeError("no progress")
    return requests


def paste_case(threshold, pastes=1, budget=2048, paste=32_768, followup=50):
    """A cold paste arrives at step 1, a follow-up during its first step: when does it start?"""
    reqs = [Request(f"paste {i + 1}", paste, 1, arrive=1) for i in range(pastes)]
    reqs.append(Request("follow-up", followup, 1, arrive=2))
    run(reqs, budget=budget, threshold=threshold)
    return reqs[-1].first_step


def static_case(lengths=(20, 90, 130, 180, 20, 90, 130, 180), slots=4, prompt=50):
    """The same answers on 4 slots, static against continuous: (name, last step) in finish order."""
    out = {}
    for mode in ("static", "continuous"):
        reqs = [Request(f"answer {i + 1} ({n} tokens)", prompt, n) for i, n in enumerate(lengths)]
        run(reqs, max_seqs=slots, static_batch=slots if mode == "static" else 0)
        out[mode] = sorted(((r.name, r.last_step) for r in reqs), key=lambda x: (x[1], x[0]))
    return out


def finish_order(lengths, slots=4, prompt=50):
    """Indices of the answers in the order continuous batching finishes them."""
    reqs = [Request(str(i), prompt, n) for i, n in enumerate(lengths)]
    run(reqs, max_seqs=slots)
    return [int(r.name) for r in sorted(reqs, key=lambda r: (r.last_step, int(r.name)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    s = static_case()
    for mode in ("static", "continuous"):
        print(f"{mode}: all 8 answers done at step {max(x[1] for x in s[mode])}")
        for name, last in s[mode]:
            print(f"  step {last:>4}  {name}")
    print("\na 32,768-token paste at step 1, a 50-token follow-up from step 2, step budget 2,048:")
    print(f"  threshold off:   the follow-up's first token at step {paste_case(0)}")
    print(f"  threshold 1,024: the follow-up's first token at step {paste_case(1024)}")
    print(f"  two pastes, threshold 1,024: step {paste_case(1024, pastes=2)}")
    return 0


def self_test():
    assert paste_case(0) == 17, paste_case(0)               # 16 steps of 2,048, then the follow-up
    assert paste_case(1024) == 2, paste_case(1024)          # half of every step stays free
    assert paste_case(1024, pastes=2) == 33                 # 2 x 1,024 fill the step again
    assert paste_case(0, pastes=2) >= 33                    # without the threshold, no better
    s = static_case()
    assert max(x[1] for x in s["static"]) > max(x[1] for x in s["continuous"])
    assert finish_order([20, 90, 130, 180, 20, 90, 130, 180])[0] == 0
    print("batcher self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
