#!/usr/bin/env python3
"""Tests for run.py, ch7lib.py and batcher.py. No GPU: the parsers read text in vLLM 0.30.0's
own formats, the statistics read small hand-checkable arrays, and every subcommand runs end to
end against a fake `vllm` that answers like vLLM 0.30.0's OpenAI server.

  python3 test_run.py

The sample counts and timings below are parser fixtures, not measurements.
"""
import contextlib
import io
import json
import os
import pathlib
import re
import stat
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import batcher  # noqa: E402
import ch7lib as lib  # noqa: E402
import run  # noqa: E402

# Built from the format strings in vLLM 0.30.0, with the logger prefix vllm/logger.py writes
LOG = """\
INFO 12-23 12:00:01 [scheduler.py:288] Chunked prefill is enabled with max_num_batched_tokens=2048.
(EngineCore pid=4242) INFO 12-23 12:00:09 [cuda.py:538] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=4242) INFO 12-23 12:01:02 [gpu_worker.py:641] Available KV cache memory: 11.04 GiB
(EngineCore pid=4242) INFO 12-23 12:01:02 [kv_cache_utils.py:2395] GPU KV cache size: 206,704 tokens, Maximum concurrency for 131,072 tokens per request: 1.58x
"""
# gpu_worker.py:545-552: a start with --kv-cache-memory-bytes prints this instead
PINNED_LOG = ("(EngineCore pid=4242) INFO 12-23 12:01:02 [gpu_worker.py:549] Initial free memory 21.8 GiB, "
              "reserved 11.02 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and "
              "skipped memory profiling. This does not respect the gpu_memory_utilization config.\n"
              "(EngineCore pid=4242) INFO 12-23 12:01:02 [kv_cache_utils.py:2395] GPU KV cache size: "
              "206,400 tokens, Maximum concurrency for 131,072 tokens per request: 1.57x\n")

METRICS = """\
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 4.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 2.0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 0.875
vllm:num_preemptions_total{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 3.0
"""


class Stats(unittest.TestCase):
    def test_percentile_matches_numpy_linear(self):
        self.assertEqual(lib.percentile([4, 1, 3, 2], 50), 2.5)
        self.assertAlmostEqual(lib.percentile([1, 2, 3, 4], 99), 3.97)
        self.assertIsNone(lib.percentile([], 50))

    def test_across_runs(self):
        r = lib.across_runs([3.0, 1.0, 2.0, None])
        self.assertEqual((r["median"], r["spread"], r["n"]), (2.0, 2.0, 3))

    def test_dollars_per_million(self):
        self.assertAlmostEqual(lib.dollars_per_million(0.71, 1e6 / 3600), 0.71)
        self.assertIsNone(lib.dollars_per_million(0.71, 0))

    def test_gaps(self):
        rec = {"send_t": 0.0, "chunk_times": [1.0, 1.1, 1.3, 1.6], "chunk_tokens": [1, 1, 2, 1]}
        g = lib.token_gaps(rec)
        self.assertEqual([round(x, 6) for _, x in g], [0.1, 0.1, 0.3])    # 0.2 s over 2 tokens
        self.assertAlmostEqual(lib.late_gap(rec, 2), 0.2)                  # median of 0.1 and 0.3
        self.assertEqual([round(x, 6) for x in lib.gaps_between(rec, 1.05, 1.3)], [0.1, 0.1])
        self.assertIsNone(lib.late_gap({"chunk_times": [1.0]}))

    def test_blocks_and_the_cached_floor(self):
        self.assertEqual(lib.blocks(120_000), 7_500)
        self.assertEqual(lib.blocks(8_192 + 50 + 180), 527)
        self.assertEqual(lib.blocks(32_768 + 180), 2_060)
        self.assertEqual(lib.min_cached(120_000 + 8_192), 128_176)        # the plan's rule 3
        P, T = run.TRAFFIC["prefix_tokens"]["value"], run.TRAFFIC["tail_tokens"]["value"]
        self.assertEqual(lib.min_cached(P + T), 128_176)

    def test_recovered(self):
        self.assertTrue(lib.recovered("4821736\n\nThe", "4821736"))
        self.assertFalse(lib.recovered("I could not find it", "4821736"))
        self.assertFalse(lib.recovered("", "1"))


class Parsers(unittest.TestCase):
    def test_prometheus(self):
        p = lib.parse_prometheus(METRICS)
        self.assertEqual(lib.metric_value(p, lib.M_RUNNING), 4.0)
        self.assertEqual(lib.metric_value(p, lib.M_PREEMPT), 3.0)

    def test_startup_log(self):
        r = lib.parse_startup_log(LOG)
        self.assertEqual(r["kv_cache_tokens"], 206_704)
        self.assertEqual(r["max_concurrency_x"], 1.58)
        self.assertEqual(r["attention_backend"], "FLASH_ATTN")

    def test_pinned_pool_line(self):
        # 12,900 blocks x 16 tokens x 57,344 bytes is 11.02 GiB as format_gib rounds it
        self.assertEqual(round(run.POOL_BYTES / 2**30, 2), 11.02)
        self.assertTrue(run.kv_pool(PINNED_LOG)["pinned"])
        self.assertFalse(run.kv_pool(LOG)["pinned"])                       # a profiled start is refused


class Plan(unittest.TestCase):
    def test_schedule(self):
        s = lib.replay_schedule(1.0, [0.5, 2.5, 5.0, 7.5])
        self.assertEqual(s[0], (1.0, "paste", None))
        self.assertEqual([e[0] for e in s[1:]], [1.5, 3.5, 6.0, 8.5])
        self.assertEqual([e[2] for e in s[1:]], [0, 1, 2, 3])
        self.assertFalse(any(e[1] == "paste" for e in lib.replay_schedule(1.0, [0.5], with_paste=False)))

    def test_layout_fits_and_a_small_pool_is_refused(self):
        self.assertEqual(run.validate(), [])
        old = run.TRAFFIC["pool_blocks"]["value"]
        try:
            run.TRAFFIC["pool_blocks"]["value"] = 11_000
            self.assertTrue(any("replay" in p for p in run.check_layout()))
        finally:
            run.TRAFFIC["pool_blocks"]["value"] = old

    def test_every_server_runs_fp8_weights_and_the_bf16_cache(self):
        for flags in [run.BASE, *run.REPLAY.values(), run.replay_flags("runC", 2)]:
            self.assertEqual(flags[flags.index("--quantization") + 1], "fp8_per_tensor")
            self.assertNotIn("--kv-cache-dtype", flags)
            self.assertEqual(flags[flags.index("--generation-config") + 1], "vllm")
            self.assertIn("--enable-prompt-tokens-details", flags)

    def test_the_ablation_changes_one_flag(self):
        a, b = run.REPLAY["A"], run.REPLAY["B"]
        self.assertEqual(b[:len(a)], a)
        self.assertEqual(b[len(a):], ["--long-prefill-token-threshold", "1024"])
        self.assertNotIn("--max-num-batched-tokens", b)
        self.assertEqual(run.replay_flags("runC", 2)[-2:], ["--max-num-seqs", "2"])
        self.assertEqual(run.replay_flags("runA-mid"), a)
        self.assertEqual(run.replay_flags("runB-mid"), b)

    def test_replays_and_cascade_pin_the_pool_and_sweeps_do_not(self):
        for flags in [*run.REPLAY.values()]:
            self.assertEqual(flags[flags.index("--kv-cache-memory-bytes") + 1], str(run.POOL_BYTES))
        self.assertNotIn("--kv-cache-memory-bytes", run.BASE)
        self.assertGreaterEqual(run.POOL_BYTES // (16 * 57_344), 12_900)

    def test_the_probe_drops_the_servers_own_flags(self):
        seen = {}
        def fake(cmd, **kw):
            seen["cmd"] = cmd
            raise OSError("stop here")
        old, run.subprocess.run = run.subprocess.run, fake
        try:
            run.probe_config(run.REPLAY["B"])
        finally:
            run.subprocess.run = old
        self.assertNotIn("--enable-prompt-tokens-details", seen["cmd"])
        self.assertIn("--long-prefill-token-threshold", seen["cmd"])

    def test_cascade_flag_form(self):
        self.assertEqual(run.CASCADE_ON, ["--no-disable-cascade-attn"])

    def test_yarn_override(self):
        o = json.loads(run.BASE[run.BASE.index("--hf-overrides") + 1])
        self.assertEqual(o["max_position_embeddings"], 131072)
        self.assertEqual(o["rope_parameters"]["original_max_position_embeddings"] * o["rope_parameters"]["factor"],
                         131072)

    def test_planted_facts(self):
        f = run.planted_facts(16)
        self.assertEqual(f, run.planted_facts(16))
        self.assertEqual(len({k for k, _, _ in f}), 16)
        self.assertTrue(all(len(v) == 7 for _, v, _ in f))
        self.assertEqual([d for *_, d in f], sorted(d for *_, d in f))

    def test_every_undefined_input_is_reported(self):
        self.assertIn("paste_at_s", run.provisional(run.REPLAY_KEYS))
        self.assertNotIn("sessions", run.provisional(run.REPLAY_KEYS))


class Summary(unittest.TestCase):
    def test_operating_point(self):
        f = {"1": {"tpot_p99_ms": {"median": 63}}, "2": {"tpot_p99_ms": {"median": 94}},
             "3": {"tpot_p99_ms": {"median": 125}}, "startup": {}}
        self.assertEqual(run.operating_point(f, 100), 2)
        self.assertIsNone(run.operating_point({"1": {"tpot_p99_ms": {"median": 120}}}, 100))

    def test_multiple(self):
        f = {"1": {"tpot_p99_ms": {"median": 35}, "decode_tokens_per_s": {"median": 28.9}},
             "96": {"tpot_p99_ms": {"median": 75}, "decode_tokens_per_s": {"median": 1297.0}}}
        m = run.multiple_inside_target(f, 100)
        self.assertEqual(m["sessions"], 96)
        self.assertAlmostEqual(m["multiple"], 1297.0 / 28.9)

    def test_matches_chapter_5(self):
        f = {"1": {"late_gap_ms": {"median": 35.0}}, "4": {"late_gap_ms": {"median": 36.0}},
             "16": {"late_gap_ms": {"median": 41.0}}}
        self.assertTrue(run.matches_chapter_5(f)["all_within"])
        f["16"]["late_gap_ms"]["median"] = 50.1                            # chapter 5's cold TPOT, not its step
        self.assertFalse(run.matches_chapter_5(f)["all_within"])

    def test_batcher_consistency(self):
        good = run.batcher.finish_order(run.val("static_answer_lengths"), 4, prompt=1)
        self.assertTrue(run.batcher_consistent({"continuous_finish_orders": [good]}))
        self.assertFalse(run.batcher_consistent({"continuous_finish_orders": [list(reversed(good))]}))


class Batcher(unittest.TestCase):
    def test_self_test(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batcher.self_test(), 0)

    def test_static_holds_slots(self):
        s = batcher.static_case()
        self.assertEqual(max(x[1] for x in s["static"]), 360)
        self.assertEqual(max(x[1] for x in s["continuous"]), 310)


class Cli(unittest.TestCase):
    def test_list(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(run.main(["--list"]), 0)
        self.assertEqual(out.getvalue().split(), run.ORDER)

    def test_dry_run_everything(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = run.main(["all", "--dry-run"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("--long-prefill-token-threshold 1024", out.getvalue())
        self.assertIn("--no-disable-cascade-attn", out.getvalue())
        self.assertIn("--max-num-seqs 2", out.getvalue())


class PredictionsTable(unittest.TestCase):
    ROW = re.compile(r"^\| `([^`]+)` \| (.+?) \| (.+?) \| `([^`]+)` \|$")

    def test_rows_point_at_real_subcommands_and_fields(self):
        text = (HERE / "predictions.md").read_text(encoding="utf-8")
        rows = [m.groups() for line in text.splitlines() if (m := self.ROW.match(line))]
        self.assertGreaterEqual(len(rows), 10)
        src = (HERE / "run.py").read_text(encoding="utf-8")
        for sub, _, _, field in rows:
            self.assertIn(sub, run.ORDER, sub)
            leaf = field.split(".")[-1].split("[")[0]
            self.assertTrue(f'"{leaf}"' in src or leaf.isdigit(), f"{sub}: {field} is produced nowhere")


# A fake `vllm serve`: /health, /version, /tokenize (one id per character), /metrics, and a
# streamed /v1/completions that reports cached tokens in whole blocks of 16, as vLLM does,
# and answers a planted-fact question with the planted value.
FAKE = r'''#!PYTHON
import json, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
if args[:1] == ["-c"]:
    sys.exit(1)
port = int(args[args.index("--port") + 1])
lock = threading.Lock()
state = {"running": 0}
seen = set()
if "--kv-cache-memory-bytes" in args:
    b = int(args[args.index("--kv-cache-memory-bytes") + 1])
    print("INFO 12-23 12:00:01 [gpu_worker.py:549] Initial free memory 21.8 GiB, reserved "
          f"{round(b / 2**30, 2)} GiB memory for KV Cache as specified by kv_cache_memory_bytes "
          "config and skipped memory profiling.", flush=True)
else:
    print("INFO 12-23 12:00:01 [gpu_worker.py:641] Available KV cache memory: 11.04 GiB", flush=True)
print("INFO 12-23 12:00:01 [cuda.py:538] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN'].", flush=True)
print("INFO 12-23 12:00:01 [kv_cache_utils.py:2395] GPU KV cache size: 206,704 tokens, "
      "Maximum concurrency for 131,072 tokens per request: 1.58x", flush=True)

def cached(ids, salt):
    n, key = 0, ()
    hit = True
    for i in range(0, len(ids) - len(ids) % 16, 16):
        key = (salt, key, tuple(ids[i:i + 16]))
        k = hash(key)
        if hit and k in seen and i + 16 < len(ids):
            n += 16
        else:
            hit = False
        seen.add(k)
    return n

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        b = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": return self.send(200, "")
        if self.path == "/version": return self.send(200, json.dumps({"version": "0.30.0"}))
        if self.path == "/metrics":
            with lock: r = state["running"]
            return self.send(200, "vllm:num_requests_running{engine=\"0\"} %d\n"
                             "vllm:num_requests_waiting{engine=\"0\"} 0\n"
                             "vllm:kv_cache_usage_perc{engine=\"0\"} 0.5\n"
                             "vllm:num_preemptions_total{engine=\"0\"} 0\n" % r, "text/plain")
        self.send(404, "")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.send(200, json.dumps({"count": len(body["prompt"]), "max_model_len": 131072,
                                              "tokens": [ord(c) + 1 for c in body["prompt"]] or [1]}))
        if self.path != "/v1/completions": return self.send(404, "")
        ids = body["prompt"]
        with lock: c = cached(ids, body.get("cache_salt"))
        text = "".join(chr(i - 1) for i in ids if 0 < i < 0x110000)
        answer = "x"
        q = re.search(r"rollback code for region ([\w-]+)\? Answer", text)
        if q:
            m = re.search(r"region " + re.escape(q.group(1)) + r" is (\d+)", text)
            answer = m.group(1) if m else "x"
        n = body["max_tokens"]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close"); self.end_headers()
        with lock: state["running"] += 1
        time.sleep(0.005 + 1e-6 * (len(ids) - c))
        for i in range(n):
            t = answer if i == 0 else "y"
            self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "text": t, "token_ids": [7]}]}) + "\n\n").encode())
            self.wfile.flush(); time.sleep(0.002)
        with lock: state["running"] -= 1
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": len(ids), "completion_tokens": n,
                          "prompt_tokens_details": {"cached_tokens": c}},
                          "metrics": {"queue_time_ms": 1.5, "time_to_first_token_ms": 10.0}}) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        self.close_connection = True

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''

SMALL = {"prefix_tokens": 2000, "tail_tokens": 64, "followup_new_tokens": 8, "paste_tokens": 300,
         "paste_max_tokens": 4, "completion_tokens": 6, "followup_offsets_s": [0.02, 0.04, 0.06, 0.08],
         "paste_at_s": 0.02, "mid_lead_s": 0.05, "sweepshort_points": [1, 2], "sweep32k_points": [1, 2],
         "sweepshared_points": [1, 2], "sweepshort_prompt_tokens": 50, "sweep32k_prompt_tokens": 60,
         "static_prompt_tokens": 40, "static_answer_lengths": [2, 3, 4, 5, 2, 3, 4, 5],
         "send_stagger_s": 0.005, "cascade_tail_tokens": 32, "outside_prompt_tokens": 40,
         "outside_after_s": 0.03}


class EndToEnd(unittest.TestCase):
    """Every subcommand against the fake engine: commands run, files land, fields fill."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls.tmp.name)
        exe = d / "vllm"
        exe.write_text(FAKE.replace("PYTHON", sys.executable), encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        cls.path = os.environ["PATH"]
        os.environ["PATH"] = f"{d}{os.pathsep}{cls.path}"
        cls.saved = {k: run.TRAFFIC[k]["value"] for k in SMALL}
        for k, v in SMALL.items():
            run.TRAFFIC[k]["value"] = v
        cls.results, cls.logs, cls.baseline = run.RESULTS, run.LOGS, run.ms.BASELINE
        run.RESULTS, run.LOGS, run.ms.BASELINE = d / "results", d / "runs", d / "baseline.json"
        cls.rc, cls.out = {}, io.StringIO()
        with contextlib.redirect_stdout(cls.out):
            for name in run.ORDER + ["report"]:
                cls.rc[name] = run.main([name, "--runs", "2"])
            cls.rc["all"] = run.main(["all", "--runs", "1"])

    @classmethod
    def tearDownClass(cls):
        os.environ["PATH"] = cls.path
        for k, v in cls.saved.items():
            run.TRAFFIC[k]["value"] = v
        run.RESULTS, run.LOGS, run.ms.BASELINE = cls.results, cls.logs, cls.baseline
        cls.tmp.cleanup()

    def load(self, name):
        return json.loads((run.RESULTS / f"{name}.json").read_text(encoding="utf-8"))

    def test_every_subcommand_ran(self):
        for name in run.ORDER:
            r = self.load(name)
            self.assertEqual(r["status"], "ok", (name, r.get("failures"), r["fields"].get("rejected_runs")))

    def test_all_stops_when_sweepshort_disagrees_with_chapter_5(self):
        self.assertEqual(self.rc["all"], 3)        # the fake's 2 ms steps are far from 34.6 ms

    def test_replays(self):
        for name in ("runA", "runB", "runC"):
            f = self.load(name)["fields"]
            self.assertEqual(sorted(f["followup_ttft_s"]), ["0", "1", "2", "3"])
            self.assertEqual(f["followup_ttft_s"]["0"]["n"], 2)
            self.assertIn("burst_end_s", f)
            self.assertTrue(f["kv_pool"]["pinned"])
            self.assertEqual(f["rejected_runs"], [])
            self.assertEqual(sorted(f["control_followup_ttft_s"]), ["0", "1", "2", "3"])
        self.assertEqual(self.load("runC")["fields"]["max_num_seqs"], 2)
        self.assertIn("--long-prefill-token-threshold", self.load("runB")["server_commands"][0])

    def test_mid_runs_send_no_followups(self):
        r = self.load("runB-mid")
        tags = [q["tag"] for q in r["per_run"][0]["requests"]]
        self.assertEqual(sorted(tags), ["followup-0", "paste"])
        self.assertIn("mid_gap_before_paste_ms", r["fields"])

    def test_sweeps(self):
        s = self.load("sweepshared")["fields"]
        self.assertIsNotNone(s["2"]["late_gap_ms"]["median"])
        self.assertEqual(s["2"]["price_basis"], "decode only, warm sessions")
        self.assertFalse(self.load("sweepshort")["fields"]["matches_chapter_5"]["all_within"])

    def test_cascade(self):
        f = self.load("cascade")["fields"]
        self.assertEqual(f["off"]["recovered"]["median"], 16)
        self.assertEqual(f["on"]["recovered"]["median"], 16)
        self.assertEqual(f["on"]["cliff"]["sessions"], 14)
        self.assertIn("gap_with_outside_ms", f["on"]["with_outside"])
        self.assertIn("--no-disable-cascade-attn", self.load("cascade")["server_commands"][1])

    def test_summary_and_report(self):
        s = self.load("summary")["fields"]
        self.assertEqual(s["operating_point_sessions"], 2)
        self.assertTrue(s["batcher_check"]["consistent"] in (True, False))
        b = json.loads(run.ms.BASELINE.read_text(encoding="utf-8"))
        self.assertIn("followup_ttft_s_threshold_on", b["chapter_7"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
