#!/usr/bin/env python3
"""The whole session on a laptop: run.py's own subcommands against a simulated card.

  python simulate.py            each id's minutes as coded, the session's total and its cost

It replaces the engines and the clock and nothing else. Cached tokens come from radix.py's
2 caches, waits from the plan's prefill curve, steps from chapter 5's L4 times and starts
at 3 minutes, so the minutes are planning figures and never a measurement. test_run.py
uses the same card to make engines fail and to check what is left on disk.
"""
import contextlib
import io
import itertools
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import budget as B  # noqa: E402
import engines as E  # noqa: E402
import prompts  # noqa: E402
import radix  # noqa: E402
import run  # noqa: E402

START_S, STOP_S, RESET_S = 180, 8, 2
OWN_POOL = {"vllm": 206_704, "sglang": 208_000, "trtllm": 210_016}
FP8_CHECKPOINT_S = 600


def prefill_s(new, depth):
    """The plan's curve, fitted to chapter 5's FP8 prefills of 8k and 32k tokens."""
    k, d = new / 1000, depth / 1000
    return 0.05 + 0.175 * k + 0.00382 * ((d + k) ** 2 - d ** 2)


def step_ms(depth):
    """Chapter 5's FP8 decode step: 34.5 ms on a short prompt, 63.7 at 128k."""
    return 34.5 + depth * (63.7 - 34.5) / 128_000


class Tok:
    """A stand-in tokenizer whose text and ids always match: token 7 is the word t7."""
    model_max_length = 10**9

    def encode(self, text, add_special_tokens=False):
        return [int(w[1:]) if w[0] == "t" and w[1:].isdigit() else 900_000_000 + len(w) * 97 +
                ord(w[0]) for w in text.split()]

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)


class Card:
    """One simulated L4 and its host. `faults` maps a name to what should go wrong:

      refuse_reset   number of resets each server refuses before it accepts (or "always")
      no_long        engines that refuse a prompt over 32,768 tokens
      missing        engines whose command is not installed
      no_start       configuration names that exit during their start
      no_memory      configuration names whose start runs out of the card's memory
      short_answer   engines that stop an answer early
      pool           {engine: tokens}, in place of OWN_POOL
      tier_uncounted the host tier's hits are left out of the cached tokens
    """

    def __init__(self, **faults):
        self.t, self.faults, self.sent, self.starts = 0.0, faults, 0, []
        self.answers = itertools.count(10**12)

    # ---------------------------------------------------------- the clock
    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s

    # ---------------------------------------------------------- one server
    @contextlib.contextmanager
    def serving(self, ad, c, runlog, beside=False, health="/health"):
        E.budget.check(f"the start of {c.name}", need=60)
        argv, env = ad.command(c, 8000)
        if c.engine in self.faults.get("missing", ()):
            raise E.NotInstalled({"first_error_line": f"not installed: {argv[0]}",
                                  "not_installed": True})
        runlog.command(argv, env, note=c.name)
        self.t += START_S
        self.starts.append(c.name)
        if c.name in self.faults.get("no_start", ()):
            raise E.StartFailed({"first_error_line": "simulated: the start was refused"})
        if c.name in self.faults.get("no_memory", ()):
            line = "torch.OutOfMemoryError: CUDA out of memory. simulated"
            E.LOGS.mkdir(parents=True, exist_ok=True)
            (E.LOGS / f"{c.name}.log").write_text(line + "\n", encoding="utf-8")
            raise E.StartFailed({"first_error_line": line, "log": f"{c.name}.log"})
        server = Server(self, c)
        E.LOGS.mkdir(parents=True, exist_ok=True)
        log = E.LOGS / f"{c.name}.log"
        log.write_text(server.log(), encoding="utf-8")
        self.servers = getattr(self, "servers", {})
        url = f"sim://{c.name}"
        self.servers[url] = server
        try:
            yield url, log
        finally:
            self.t += STOP_S
            del self.servers[url]

    def request(self, url, ids, c, model_name=None, max_tokens=E.ANSWER, timeout=None,
                on_token=None):
        return self.servers[url].request(ids, model_name, max_tokens, 0.0, on_token)

    def text_request(self, url, text, c, max_tokens=E.ANSWER, timeout=None, on_token=None):
        slow = 0.02 if c.tokenizer == "rust" else 0.37
        return self.servers[url].request(Tok().encode(text), None, max_tokens, slow, None)

    def reset(self, url, external=False):
        self.t += RESET_S
        return self.servers[url].reset(external)

    def post(self, url, body, timeout=None):
        base, _, action = url[len("sim://"):].partition("/")
        self.t += 1.0
        if action.startswith("sleep"):
            self.servers["sim://" + base].empty()
        return {}

    def together(self, calls):
        """Requests that overlap: all of them run, and the clock moves by the longest."""
        t0, ends, out = self.t, [], []
        for fn in calls:
            self.t = t0
            out.append(fn())
            ends.append(self.t)
        self.t = max(ends)
        return out


class Server:
    def __init__(self, card, c):
        self.card, self.c, self.asked = card, c, 0
        self.pool = c.pool_tokens or card.faults.get("pool", {}).get(c.engine) or \
            (195_632 if c.suffix else OWN_POOL[c.engine])
        self.empty()

    def empty(self):
        self.tree = radix.RadixTree(self.pool)
        self.chain = radix.HashChain(self.pool, 32 if self.c.engine == "trtllm" else 16)
        self.tier = set()

    def reset(self, external):
        self.asked += 1
        refuse = self.card.faults.get("refuse_reset", 0)
        if refuse == "always" or self.asked <= refuse:
            return False
        tier = self.tier
        self.empty()
        if not external:
            self.tier = tier
        self.asked = 0
        return True

    def log(self):
        if self.c.engine == "vllm":
            runner = ("WARNING Model Runner V2 does not yet support speculative method 'suffix'; "
                      "using the V1 model runner instead." if self.c.suffix else
                      "" if self.c.force_v1 else "Using V2 Model Runner")
            return (f"GPU KV cache size: {self.pool:,} tokens, Maximum concurrency for "
                    f"{self.c.max_len:,} tokens per request: 1.58x\nUsing "
                    f"{self.c.attention_backend or 'FLASH_ATTN'} backend.\n{runner}\n")
        if self.c.engine == "sglang":
            return (f"max_total_num_tokens={self.pool}, chunked_prefill_size=4096, "
                    f"max_prefill_tokens=16384, context_len=131072\nattention_backend='flashinfer'")
        return (f"Number of tokens per block: 32.\n[MemUsageChange] Allocated 11.00 GiB for max "
                f"tokens in paged KV cache ({self.pool}).")

    def request(self, ids, model_name, max_tokens, host_s, on_token):
        card, faults = self.card, self.card.faults
        if self.c.engine in faults.get("no_long", ()) and len(ids) > 32_768:
            raise E.RequestFailed("HTTP 400: simulated: the prompt is longer than 32,768 tokens")
        card.sent += 1
        shift = {None: 0, E.MODEL: 0}.get(model_name, None)
        if shift is None:
            shift = (1 + sum(map(ord, model_name))) * 10**10        # the adapter is in the key
        keyed = [i + shift for i in ids] if shift else list(ids)
        if self.c.engine == "sglang":
            # The real one's limit, 2 tokens under the context, and it says nothing about the cut:
            # managers/tp_worker.py, get_worker_info; managers/scheduler.py, init_req_max_new_tokens
            max_tokens = max(0, min(max_tokens, self.c.max_len - 1 - len(ids) - 1))
        own = [next(card.answers) for _ in range(max_tokens)]
        if self.c.engine == "sglang":
            # one token is always computed, so a repeat finds all but the last
            hit = min(radix.radix_request(self.tree, keyed, own, 4_096), len(ids) - 1)
        else:
            hit = self.chain.request(keyed, own)
        counted = hit
        if self.c.offload_gib:
            hashes = self.chain._hashes(keyed)
            held = next((i for i, h in enumerate(hashes) if h not in self.tier), len(hashes))
            # The tier can give back the prompt's last block too, and vLLM then reports the whole
            # prompt as cached, though it computes the last token again (seen on the L4).
            whole = max(hit, min(held * 16, len(ids)))
            hit = min(whole, len(ids) - 1)
            self.tier.update(hashes)
            counted = counted if faults.get("tier_uncounted") else whole
        wait = host_s + prefill_s(len(ids) - hit, hit)
        step = step_ms(len(ids))
        if self.c.engine in faults.get("short_answer", ()):
            max_tokens -= 1
        card.t += wait
        for n in range(1, max_tokens + 1):
            if on_token:
                on_token(n)
        card.t += step * (max_tokens - 1) / 1000
        return {"ttft_s": round(wait, 4), "tpot_ms": round(step, 3) if max_tokens > 1 else None,
                "completion_tokens": max_tokens, "prompt_tokens": len(ids),
                "cached_tokens": counted, "gaps_ms": [step] * (max_tokens - 1), "text": "x"}


class NoStreams:
    """The 4 streams as time alone: their lead-in and the answer each is still writing."""

    def __init__(self, ad, url, c, ids, n=4):
        self.errors = []

    def __enter__(self):
        E.sleep(8)
        return self

    def __exit__(self, *exc):
        E.sleep(9)

    def summary(self):
        return {"tokens": 0, "errors": []}


@contextlib.contextmanager
def simulated(card, folder, checkpoint=True):
    """Put `card` in place of the engines, the clock and the host, and take it out again."""
    folder = pathlib.Path(folder)
    swaps = [(E, "serving", card.serving), (E, "clock", card.now), (E, "sleep", card.sleep),
             (E, "post", card.post), (E, "RESULTS", folder), (E, "LOGS", folder / "logs"),
             (E, "card_used_mib", lambda: None), (E, "budget", E.budget),
             (B, "free_gb", lambda folder: 9.9),
             (E, "cpu_list", lambda n: ",".join(map(str, range(n)))), (B, "wall", card.now),
             (run, "host", lambda: {"memory_gib": 46.6, "processors": {"usable": 12}}),
             (run, "processors", lambda: {"usable": 12}), (run, "installed", lambda a: {}),
             (run, "card", lambda: {"name": "simulated", "driver": "595.00", "memory": "0"}),
             (run, "together", card.together), (run, "Streams", NoStreams),
             (run, "held", lambda url: {"server": 4 * 2**30, "container": None,
                                        "machine_available": None}),
             (run, "make_adapter", lambda *a, **k: None),
             (run, "kernel_table", lambda *a, **k: {"top_kernels": []}),
             (run, "host_stages", host_stages), (run, "fp8_checkpoint", lambda a: card.sleep(
                 FP8_CHECKPOINT_S)),
             (run.subprocess, "run", clean_import), (run.shutil, "which", lambda *a, **k: "ninja"),
             (prompts, "vllm_source_root", lambda override=None: folder),
             (prompts, "corpus_ids", corpus_ids), (prompts, "Tokens", Tokens)]
    for cls in E.ADAPTERS.values():
        swaps += [(cls, "request", lambda self, *a, **k: card.request(*a, **k)),
                  (cls, "text_request", lambda self, *a, **k: card.text_request(*a, **k)),
                  (cls, "reset", lambda self, *a, **k: card.reset(*a, **k)),
                  (cls, "metrics", lambda self, url: {})]
    before = [(o, n, getattr(o, n)) for o, n, _ in swaps]
    try:
        for o, n, v in swaps:
            setattr(o, n, v)
        yield card
    finally:
        for o, n, v in before:
            setattr(o, n, v)


class Tokens(prompts.Tokens):
    def __init__(self, model, allow_estimate=False):
        self.model, self.exact, self.tok = model, model is not None, Tok()

    def chat_wrap(self):
        return [1, 2, 3], [4, 5]


def corpus_ids(tok, root, subdir, n):
    base = {"v1": 1, "model_executor": 2, "entrypoints": 3}[subdir] * 10_000_000
    return list(range(base, base + n))


def host_stages(entry, a, turns):
    E.sleep(20)
    for stage, s in (("tokenizer", 0.37), ("rust_tokenizer", 0.02), ("hashing", 0.01)):
        entry[stage] = {n: {"seconds": {"median": s}} for n in turns}


class clean_import:
    returncode, stderr, stdout = 0, "", "{}"

    def __init__(self, *a, **k):
        pass


def minutes_by_id(card, folder, argv=()):
    """Run every id in order and return the minutes each one took on the simulated card."""
    out = {}
    with simulated(card, folder):
        for name in run.ORDER:
            t0 = card.t
            with contextlib.redirect_stdout(io.StringIO()):
                run.main([name, *argv])
            out[name] = (card.t - t0) / 60
            r = run.read_result(name)
            if not r["ok"] and not card.faults:
                raise SystemExit(f"{name}: { {k: v.get('error') for k, v in r['arms'].items()} }")
    return out


def main():
    with tempfile.TemporaryDirectory() as d:
        got = minutes_by_id(Card(), d)
    b = B.Budget()
    total = sum(got.values()) + run.SETUP_MINUTES
    print(f"{'setup':6} {run.SETUP_MINUTES:6.0f} minutes, installs and downloads, from the review")
    for name, m in got.items():
        print(f"{name:6} {m:6.1f} minutes")
    print(f"{'total':6} {total:6.0f} minutes, ${total / 60 * B.GPU_PER_HOUR:.2f} for the card at "
          f"${B.GPU_PER_HOUR} an hour, ${total / 60 * b.per_hour:.2f} with its disk")
    print(f"limit  {b.minutes:6.0f} minutes, ${b.minutes / 60 * b.per_hour:.2f}: room for "
          f"{b.minutes / total:.2f} times the plan")


if __name__ == "__main__":
    main()
