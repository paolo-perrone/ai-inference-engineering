#!/usr/bin/env python3
"""Tests for chapter 8's measurement code. No GPU, no engine, no network.

  python3 test_run.py                 all of them, about 2 and a half minutes
  python3 test_run.py Failures        one group

Log lines are each engine's own format strings, read at the pinned version, filled with
obviously synthetic values: they test the parsing, never a result. `Failures` runs run.py's
subcommands against simulate.py's card and breaks things on purpose. `Processes` starts and
stops real ones, `SessionScript` runs session.sh with stand-ins for uv, apt and Runpod, and
`Rented` runs boot.sh and first_run.sh against the same stand-in for Runpod.
"""
import calendar
import contextlib
import http.server
import io
import json
import os
import pathlib
import re
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import budget as B  # noqa: E402
import engines as E  # noqa: E402
import last_words as L  # noqa: E402
import radix  # noqa: E402
import run  # noqa: E402
import session as S  # noqa: E402
import simulate as Z  # noqa: E402
import stop_pod  # noqa: E402
import prompts  # noqa: E402


def quiet(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = fn(*a, **k)
    return r, out.getvalue()


class Simulator(unittest.TestCase):
    """radix.py has to print the plan's 12 counts before the card prints anything."""

    def test_the_plans_counts(self):
        rows = radix.session(out=io.StringIO())
        self.assertEqual([r[2] for r in rows], run.EXPECTED_VLLM)
        self.assertEqual([r[3] for r in rows], run.EXPECTED_SGLANG)

    def test_placeholder_block_is_16_lower(self):
        rows = radix.session(placeholder=True, out=io.StringIO())
        self.assertEqual([r[2] for r in rows][3:], [x - 16 for x in run.EXPECTED_VLLM[3:]])

    def test_whole_prompt_chunks(self):
        """The first exercise: with one chunk per prompt, A3 finds only the shared opening,
        an inner node that agent B's own path still holds."""
        rows = radix.session(chunk=10**6, out=io.StringIO())
        self.assertEqual(rows[3][3], S.OPENING)

    def test_demo_runs(self):
        quiet(radix.demo)


class Session(unittest.TestCase):
    def test_same_turn_lengths_as_radix(self):
        built = S.build(prompts.Tokens(None), None)
        ref = radix.session_prompts()
        self.assertEqual([t["tokens"] for t in built], [len(p) for _, p, _ in ref])
        self.assertEqual([t["turn"] for t in built], [n for n, _, _ in ref])

    def test_turns_extend_their_agent_and_share_the_opening(self):
        t = {x["turn"]: x["ids"] for x in S.build(prompts.Tokens(None), None)}
        self.assertEqual(t["A2"][:len(t["A1"])], t["A1"])
        self.assertEqual(t["A1"][:S.OPENING], t["B1"][:S.OPENING])
        self.assertNotEqual(t["A1"][S.OPENING], t["B1"][S.OPENING])

    def test_canonical_settles_a_join(self):
        """A tokenizer that merges 7, 8 into 78: ids holding 7, 8 are not what their text gives."""
        class Merging:
            tok = property(lambda self: self)

            def decode(self, ids):
                return " ".join(map(str, ids)).replace("7 8", "78")

            def encode(self, text):
                return [int(w) for w in text.split()]
        self.assertEqual(S.canonical(Merging(), [1, 7, 8, 2]), [1, 78, 2])

    def test_warm_turns_share_the_base_and_nothing_else(self):
        with mock.patch.object(prompts, "corpus_ids", Z.corpus_ids):
            w = S.WarmTurns(Z.Tokens("m"), None, list(range(50_000, 90_000)))
            a, b = w.next(50), w.next(50)
        self.assertEqual((a["new"], b["new"]), (50, 50))
        self.assertEqual(S.shared(a["ids"], b["ids"]), 40_000)


class Parsers(unittest.TestCase):
    def test_vllm_v2_and_fallback(self):
        v = E.Vllm()
        line = ("(EngineCore pid=7) INFO 12-23 10:00:00 [kv_cache_utils.py:1] GPU KV cache size: "
                "4,242 tokens, Maximum concurrency for 131,072 tokens per request: 1.23x\n")
        p = v.parse(line + "(EngineCore pid=7) INFO [gpu_worker.py:1] Using V2 Model Runner\n")
        self.assertEqual((p["pool_tokens"], p["runner"]), (4242, "V2"))
        warn = ("WARNING [vllm.py:717] Model Runner V2 does not yet support speculative method "
                "'suffix'; using the V1 model runner instead.\n")
        p = v.parse(line + warn)
        self.assertEqual(p["runner"], "V1")
        self.assertEqual(p["runner_fallback_reason"], "speculative method 'suffix'")

    def test_vllm_overlap_and_chunk_from_the_lines_it_prints(self):
        """No line says either at INFO: the start of 2026-12-24 printed neither."""
        cap = "GPU KV cache size: 4,242 tokens, Maximum concurrency for 9 tokens per request: 1.2x\n"
        config = "Initializing a V1 LLM engine with config: {'compile_ranges_endpoints': [77, 4242]}\n"
        off = ("WARNING Async scheduling not supported with suffix-based speculative decoding and "
               "will be disabled.\n")
        for text, want in ((config + cap, (True, 4242)), (config + off + cap, (False, 4242)),
                           ("it never started", (None, None))):
            p = E.Vllm().parse(text)
            self.assertEqual((p["async_scheduling"], p["prefill_chunk"]), want, text)

    def test_sglang_scheduler_line(self):
        text = ("[2026-12-23 10:00:00] max_total_num_tokens=4242, chunked_prefill_size=1234, "
                "max_prefill_tokens=5678, max_running_requests=9, context_len=131072, "
                "available_gpu_mem=1.23 GB\nserver_args=ServerArgs(attention_backend='flashinfer')")
        p = E.Sglang().parse(text)
        self.assertEqual((p["pool_tokens"], p["prefill_chunk"], p["attention_backend"]),
                         (4242, 1234, "flashinfer"))

    def test_trtllm_pool_lines(self):
        text = ("[TensorRT-LLM][INFO] Number of tokens per block: 32.\n[TensorRT-LLM][INFO] "
                "[MemUsageChange] Allocated 1.23 GiB for max tokens in paged KV cache (4242).\n")
        p = E.Trtllm().parse(text)
        self.assertEqual((p["pool_tokens"], p["tokens_per_block"]), (4242, 32))

    def test_kernel_table_skips_a_trace_with_no_kernels(self):
        with tempfile.TemporaryDirectory() as d:
            ev = [{"cat": "kernel", "name": "gemm", "dur": 1000}] * 56
            pathlib.Path(d, "engine.json").write_text(json.dumps({"traceEvents": ev}))
            pathlib.Path(d, "front.json").write_text(json.dumps({"traceEvents": [{"cat": "cpu"}]}))
            os.utime(pathlib.Path(d, "front.json"), (time.time() + 5,) * 2)
            t = run.kernel_table(d, since=time.time() - 60)
        self.assertEqual((t["steps"], t["top_kernels"]), (2, [["gemm", 56, 56.0]]))


# SGLang 0.5.20's memory on the L4 for this model, in MiB, from its source.
SGLANG_WORKSPACE_MIB = 512                      # layers/attention/flashinfer_backend.py, Qwen2
SGLANG_OUTPUT_MIB = 4_096 * 3_584 * 2 / 2**20   # the graphs' shared output, 28
# The first pass is widest inside the MLP (models/qwen2.py): the residual, the MLP's input and
# its output, the 2 halves of gate_up, their product, and the FP8 copy of that product.
SGLANG_PASS_MIB = 4_096 * (3 * 3_584 * 2 + 2 * 18_944 * 2 + 18_944 * 2 + 18_944) / 2**20   # 602


def sglang_start(fraction, requests, before=21.80, after=13.37):
    """(pool tokens, MiB free when the first capture starts), from the card's free GiB before
    and after the weights, as the L4 logged them on 2026-12-24."""
    pool = int((after - before * (1 - fraction)) * 2**30 / E.BYTES_PER_TOKEN)
    # 28 layers, 2 tensors each; PyTorch takes memory from the card in steps of 2 MiB
    tensors = 56 * 2 * -(-(pool + 1) * 1_024 // 2**21)
    table = (requests + 1) * (E.MAX_LEN + 4) * 4 / 2**20        # mem_cache/memory_pool.py
    return pool, after * 1024 - tensors - table - SGLANG_WORKSPACE_MIB


class Commands(unittest.TestCase):
    def test_every_flag_is_one_the_engine_has(self):
        c = E.Config("x", suffix=True, suffix_isolated=True, offload_gib=14, pool_tokens=1000,
                     lora={"a": "/a"}, attention_backend="CUSTOM", sleep_mode=True,
                     profile_dir="/t", gpu_fraction=0.2, tokenizer="rust")
        for name, ad in run.adapters(run.parser().parse_args(["m01"])).items():
            argv, _ = ad.command(c, 8000)
            self.assertLessEqual({x for x in argv if x.startswith("--")}, ad.FLAGS, name)

    def test_pinned_pool_in_bytes(self):
        argv, _ = E.Vllm().command(E.Config("x", pool_tokens=206_704), 8000)
        self.assertIn(str(206_704 * 57_344), argv)

    def test_the_plugin_loads_in_its_own_server_only(self):
        self.assertEqual(E.Vllm().command(E.Config("x"), 1)[1]["VLLM_PLUGINS"], "none")
        plug = E.Config("x", attention_backend="CUSTOM")
        self.assertEqual(E.Vllm().command(plug, 1)[1]["VLLM_PLUGINS"], "beneath")

    def test_sglang_asks_for_room_for_the_session(self):
        f, requests = self.sglang_room()
        pool, _ = sglang_start(f, requests)
        self.assertGreater(pool, radix.POOL)

    def sglang_room(self):
        argv, _ = E.Sglang().command(E.Config("x", engine="sglang"), 1)
        return (float(argv[argv.index("--mem-fraction-static") + 1]),
                int(argv[argv.index("--max-running-requests") + 1]))

    def test_the_sglang_budget_is_the_one_the_l4_logged(self):
        """The fourth start of 2026-12-24: 209,495 tokens, 1.10 GB free after the pool, 0.58
        before the first capture. That capture needs more, so the start could not finish."""
        pool, free = sglang_start(0.90, 2_048)
        self.assertAlmostEqual(pool, 209_495, delta=150)        # the log rounds to 0.01 GB
        self.assertAlmostEqual((free + SGLANG_WORKSPACE_MIB) / 1024, 1.10, delta=0.02)
        self.assertAlmostEqual(free / 1024, 0.58, delta=0.03)
        self.assertGreater(SGLANG_PASS_MIB + SGLANG_OUTPUT_MIB, 0.585 * 1024)

    def test_sglang_has_room_to_capture_its_graphs(self):
        """Even when the warm-up's memory stays cached while the graphs take their own."""
        _, free = sglang_start(*self.sglang_room())
        graphs = 50 * 8 + 4 * 2 * 2             # MiB, SGLang's estimate: arg_groups/memory_hook.py
        self.assertGreater(free, 2 * SGLANG_PASS_MIB + SGLANG_OUTPUT_MIB + graphs)

    def test_a_home_folder_in_a_bin_path(self):
        self.assertEqual(E.Vllm(bin_dir="~/v/bin").exe(), os.path.expanduser("~/v/bin/vllm"))

    def test_yarn_copy_says_131072_in_both_places(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = pathlib.Path(d, "src"), pathlib.Path(d, "dst")
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"max_position_embeddings": 32768}))
            (src / "model.safetensors").write_text("x")
            run.write_yarn_copy(src, dst)
            cfg = json.loads((dst / "config.json").read_text())
            self.assertEqual(cfg["max_position_embeddings"], 131_072)
            self.assertEqual(cfg["rope_scaling"]["original_max_position_embeddings"], 32_768)
            self.assertTrue((dst / "model.safetensors").is_symlink())

    def test_cpu_list_keeps_siblings_and_the_containers_limit(self):
        self.assertEqual(E.cpu_list(4, ["0,6", "1,7", "2,8"], None), "0,1,6,7")
        self.assertEqual(E.cpu_list(2, ["0,6", "1,7", "2,8"], {1, 7, 2}), "1,7")
        self.assertIsNone(E.cpu_list(8, ["0", "1"], {0, 1}))

    def test_dry_run_every_subcommand_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(E, "RESULTS", pathlib.Path(d)):
            for i in run.ORDER + ["prepare"]:
                self.assertTrue(quiet(run.main, [i, "--dry-run"])[1].strip(), i)
            self.assertEqual(list(pathlib.Path(d).iterdir()), [])

    def test_fit_recovers_its_coefficients(self):
        pts = [(n, d, 0.2 * n / 1000 + 0.004 * ((d + n) ** 2 - d ** 2) / 1e6)
               for n, d in ((128_050, 0), (232, 128_048), (48_000, 80_000), (126_000, 2_048))]
        f = run.fit_prefill(pts)
        self.assertAlmostEqual(f["linear_s_per_1k"], 0.2, places=3)
        self.assertAlmostEqual(f["squared_s_per_1k2"], 0.004, places=5)


class Clock(unittest.TestCase):
    def test_ends_at_the_first_of_minutes_and_dollars(self):
        self.assertEqual(B.Budget(minutes=60).minutes, 60)
        b = B.Budget()
        self.assertLess(b.minutes, 530)       # the disk's price moves the $6.10 end earlier
        self.assertAlmostEqual(b.minutes / 60 * b.per_hour, 6.10, places=6)

    def test_kept_on_disk_and_moved_by_a_new_machine(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SESSION_START=""):
            p = pathlib.Path(d, "session.json")
            with mock.patch.object(B, "wall", lambda: 1_000.0):
                B.Budget(p)
            with mock.patch.object(B, "wall", lambda: 1_000.0 + 3_600):
                self.assertEqual(B.Budget(p).used(), 3_600)
                os.environ["SESSION_START"] = "4000"
                self.assertEqual(B.Budget(p).used(), 600)
                self.assertEqual(B.Budget(p).started, 4_000)

    def test_a_folder_the_stop_erases(self):
        with mock.patch.dict(os.environ, RUNPOD_POD_ID="pod1"), \
                mock.patch.object(B, "MOUNTED", lambda p: True):
            self.assertIsNone(B.lost_when_stopped("/workspace/book/measure"))
            self.assertIn("erased", B.lost_when_stopped("/root/book/measure"))
            self.assertIn("erased", B.lost_when_stopped("/workspace-2/book"))
            with self.assertRaisesRegex(SystemExit, "refused"):
                quiet(run.main, ["m01"])
        with mock.patch.dict(os.environ, RUNPOD_POD_ID=""):
            self.assertIsNone(B.lost_when_stopped("/root/book/measure"))

    def test_the_free_space_on_a_pod_is_its_volumes(self):
        """The volume shows the whole host's disk: 142,089 GB free for 10 GB on 2026-12-24."""
        host = mock.Mock(f_bavail=142_089 * 10**6, f_frsize=1_000)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(B, "VOLUME", d), \
                mock.patch.object(B.os, "statvfs", lambda f: host):
            pathlib.Path(d, "log").write_bytes(b"x" * 10**6)
            with mock.patch.dict(os.environ, RUNPOD_POD_ID="pod1"):
                self.assertAlmostEqual(B.free_gb(d), 9.999, delta=0.0005)
                with mock.patch.object(B, "VOLUME_GB", 0.0005):
                    self.assertLess(B.free_gb(d), 0)            # a full volume can fail the check
            with mock.patch.dict(os.environ, RUNPOD_POD_ID=""):
                self.assertAlmostEqual(B.free_gb(d), 142_089)

    def test_stops_before_work_it_cannot_finish(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(B, "wall", lambda: 0.0), \
                mock.patch.dict(os.environ, SESSION_START="0"):
            b = B.Budget(pathlib.Path(d, "s.json"), minutes=5)
            b.started = 0.0
            b.check("a request", need=299)
            with self.assertRaises(B.OutOfTime):
                b.check("a pass", need=420)


class Failures(unittest.TestCase):
    """run.py's own subcommands on a simulated card, with things going wrong."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)

    def go(self, ids, args=(), **faults):
        card = Z.Card(**faults)
        with Z.simulated(card, self.dir):
            for i in ids:
                self.code, self.out = quiet(run.main, [i, *args])
        return card

    def arms(self, name):
        return json.loads((self.dir / f"{name}.json").read_text())["arms"]

    def ok(self, name):
        return json.loads((self.dir / f"{name}.json").read_text())["ok"]

    def test_the_whole_session_and_its_minutes(self):
        got = Z.minutes_by_id(Z.Card(), self.dir)
        for name, m in got.items():
            self.assertAlmostEqual(m, run.MINUTES[name], delta=0.6, msg=name)
        for name in ("smoke", "m01"):           # the longest request, answered in full
            a = self.arms(name)["sglang"]
            self.assertEqual((a["ok"], a["planted_fact"]["prompt_tokens"]), (True, 131_032), name)
        self.assertTrue(self.arms("m04")["sglang"]["ok"])
        s = self.arms("m04")["vllm"]["summary"]
        self.assertEqual([s["turns"][t]["cached_tokens"]["median"] for t in s["turns"]],
                         run.EXPECTED_VLLM)
        with mock.patch.object(prompts.measure, "write_baseline") as wrote:
            self.go(["report"])
        win = wrote.call_args[0][0]
        self.assertAlmostEqual(win["ch08_session_wait_default_s"], 313, delta=1)
        self.assertAlmostEqual(win["ch08_session_wait_tier14_rust_s"], 173, delta=3)

    def test_an_engine_that_refuses_the_long_prompt_erases_nothing(self):
        self.go(["m01"], no_long=("trtllm",))
        a = self.arms("m01")
        self.assertTrue(a["vllm"]["ok"] and a["sglang"]["ok"])
        self.assertIn("32,768", a["trtllm"]["error"])
        self.assertEqual(a["trtllm"]["parsed"]["pool_tokens"], 210_016)   # what it did find
        self.assertFalse(self.ok("m01"))

    def test_sglang_cuts_an_answer_that_does_not_fit_and_smoke_finds_out(self):
        """With a long prompt that fills the context, SGLang writes 30 tokens of 32. Then m01
        would lose its arm, m04 would leave it out, and the session would still end with 0."""
        with mock.patch.object(run, "LONG_SPARE", 0):
            with self.assertRaises(SystemExit) as stop:
                self.go(["all"])
            self.assertIn("smoke failed at sglang", str(stop.exception))
            self.assertIn("asked for 32 tokens, the engine wrote 30",
                          self.arms("smoke")["sglang"]["error"])
            self.assertFalse((self.dir / "m01.json").exists())
        for spare, ok in ((1, False), (2, True)):                   # 2 tokens is its real limit
            with self.subTest(spare), mock.patch.object(run, "LONG_SPARE", spare):
                (self.dir / "m01.json").unlink(missing_ok=True)
                (self.dir / "smoke.json").unlink(missing_ok=True)
                self.go(["m01"])
                self.assertEqual({k: v["ok"] for k, v in self.arms("m01").items()},
                                 {"vllm": True, "sglang": ok, "trtllm": True})

    def test_the_smoke_run_asks_for_room_on_the_volume_and_not_on_this_computer(self):
        card = Z.Card()
        with Z.simulated(card, self.dir), mock.patch.object(B, "free_gb", lambda f: 4.9), \
                self.assertRaises(SystemExit) as stop:
            quiet(run.main, ["smoke"])
        self.assertIn("host", str(stop.exception))
        self.assertIn("disk_free_gb", self.arms("smoke")["host"]["error"])
        nothing = mock.Mock(f_bavail=0, f_frsize=1)                 # a computer with a full disk
        (self.dir / "smoke.json").unlink()
        with mock.patch.object(B.os, "statvfs", lambda f: nothing):
            self.go(["smoke"])
        self.assertTrue(self.ok("smoke"))

    def test_a_missing_engine_is_recorded_as_not_installed(self):
        self.go(["m01", "m04"], missing=("trtllm",))
        self.assertTrue(self.arms("m01")["trtllm"]["not_installed"])
        a = self.arms("m04")
        self.assertEqual([len(a[k]["passes"]) for k in ("vllm", "vllm_host_tier", "sglang")],
                         [5, 5, 5])
        self.assertIn("m01", a["trtllm"]["error"])

    def test_smoke_takes_a_whole_prompt_from_the_host_tier(self):
        """40,000 of 40,000 cached is a pass: vLLM's tier returns the last block as well."""
        self.go(["smoke"])
        self.assertEqual(self.arms("smoke")["vllm"]["cached_tokens"], [0, 40_000, 0])

    def test_smoke_tries_every_engine_before_it_stops(self):
        with self.assertRaises(SystemExit) as stop:
            self.go(["smoke"], refuse_reset="always", no_long=("sglang",))
        self.assertIn("vllm and sglang", str(stop.exception))
        self.assertEqual([k for k, v in self.arms("smoke").items() if v.get("error")],
                         ["vllm", "sglang"])
        self.assertTrue(self.arms("smoke")["trtllm"]["ok"])

    def test_sglang_out_of_memory_starts_again_with_more_room(self):
        card = self.go(["smoke", "m01", "m04"], no_memory=("smoke-sglang",))
        a = self.arms("smoke")["sglang"]
        self.assertTrue(a["ok"])
        self.assertIn("OutOfMemoryError", a["out_of_memory"]["smoke-sglang"])
        self.assertEqual(card.starts[1:3], ["smoke-sglang", "smoke-sglang-no-prefill-graphs"])
        for name in ("m01", "m04"):             # the start that worked is the one measured
            c = [x["shell"] for x in json.loads((self.dir / f"{name}.json").read_text())["commands"]
                 if x["note"] == f"{name}-sglang"]
            self.assertTrue(c and all("--cuda-graph-backend-prefill disabled" in x for x in c), c)

    def test_sglang_starts_once_when_nothing_ran_out(self):
        card = self.go(["smoke", "m01"])
        self.assertNotIn("smoke-sglang-no-prefill-graphs", card.starts)
        self.assertNotIn("--cuda-graph-backend-prefill", (self.dir / "m01.json").read_text())
        (self.dir / "smoke.json").unlink()
        with self.assertRaises(SystemExit):     # any other failure is not tried again
            card = Z.Card(no_start=("smoke-sglang",))
            with Z.simulated(card, self.dir):
                quiet(run.main, ["smoke"])
        self.assertNotIn("smoke-sglang-no-prefill-graphs", card.starts)

    def test_sglang_with_no_room_at_all_stops_the_session(self):
        with self.assertRaises(SystemExit):
            self.go(["smoke"], no_memory=("smoke-sglang", "smoke-sglang-no-prefill-graphs"))
        self.assertIn("OutOfMemoryError", self.arms("smoke")["sglang"]["error"])

    def test_smoke_leaves_out_tensorrt_and_stops_for_the_others(self):
        self.go(["smoke", "m01"], no_long=("trtllm",))
        self.assertIn("smoke", self.arms("m01")["trtllm"]["error"])
        for i in ("smoke", "m01"):
            (self.dir / f"{i}.json").unlink()
        with self.assertRaises(SystemExit) as e:
            self.go(["all"], pool={"sglang": 120_000})
        self.assertIn("sglang", str(e.exception))
        self.assertFalse((self.dir / "m01.json").exists())

    def test_a_broken_pass_keeps_the_ones_before_it_and_is_taken_again(self):
        self.go(["m01"])
        card = Z.Card()
        real, once = card.request, [15]               # the 15th request, in the third pass

        def breaks(*a, **k):
            if card.sent in once:
                once.clear()
                raise E.RequestFailed("simulated: the connection broke")
            return real(*a, **k)
        card.request = breaks
        with Z.simulated(card, self.dir):
            quiet(run.main, ["m04", "--engines", "vllm"])
        self.assertEqual(len(self.arms("m04")["vllm"]["passes"]), 2)
        self.assertTrue(self.arms("m04")["vllm_host_tier"]["ok"])
        again = self.go(["m04"], ["--engines", "vllm"])
        self.assertEqual(again.starts, ["m04-vllm"])
        self.assertEqual(again.sent, 18)              # the 3 missing passes and nothing else
        self.assertTrue(self.ok("m04"))

    def test_a_server_that_never_starts_is_not_a_result(self):
        self.go(["m01", "m07"], no_start=("m07-sleep",))
        self.assertFalse(self.ok("m07"))
        self.go(["m07"])
        self.assertTrue(self.ok("m07"))

    def test_one_engine_again_keeps_the_others(self):
        self.go(["m01"], missing=("sglang",))
        card = self.go(["m01"], ["--engines", "sglang"])
        self.assertEqual(card.starts, ["m01-sglang"])
        self.assertTrue(all(x["ok"] for x in self.arms("m01").values()))

    def test_nothing_runs_without_m01(self):
        for i in run.ORDER[2:]:
            with self.assertRaises(SystemExit):
                self.go([i])

    def waits(self):
        a = self.arms("m04")
        return [a[k]["summary"]["total_wait_s"] for k in ("vllm", "vllm_host_tier")], \
            a["vllm"]["emptied_by"]

    def test_a_reset_refused_at_first_is_asked_again(self):
        self.go(["m01", "m04"], ["--engines", "vllm"], refuse_reset=3)
        (default, tier), how = self.waits()
        self.assertAlmostEqual(default, 311, delta=1)
        self.assertAlmostEqual(tier, 171, delta=1)
        self.assertEqual((how["reset"], how["restart"]), (4, 1))

    def test_a_reset_always_refused_becomes_a_restart(self):
        self.go(["m01", "m04"], ["--engines", "vllm"], refuse_reset="always")
        (default, tier), how = self.waits()
        self.assertAlmostEqual(default, 311, delta=1)
        self.assertAlmostEqual(tier, 171, delta=1)
        self.assertEqual((how["reset"], how["restart"], how["refused"]), (0, 5, 4))

    def test_a_reset_that_says_yes_and_does_nothing(self):
        """Caught by the count for vLLM, and by the clock when the tier's hits are not counted."""
        for faults in ({}, {"tier_uncounted": True}):
            with self.subTest(faults), mock.patch.object(Z.Server, "reset", lambda s, x: True):
                self.go(["m01", "m04"], ["--engines", "vllm", "--fresh"], **faults)
                (default, tier), how = self.waits()
                self.assertAlmostEqual(default, 311, delta=1)
                self.assertAlmostEqual(tier, 171, delta=1)
                self.assertEqual((how["dirty"], how["restart"]), (4, 5))

    def test_a_short_answer_is_refused(self):
        self.go(["m01"], short_answer=("sglang",))
        self.assertIn("asked for", self.arms("m01")["sglang"]["error"])
        with self.assertRaises(E.BadReply):
            ad = mock.Mock(request=lambda *a, **k: {"prompt_tokens": 9, "completion_tokens": 180})
            E.send(ad, "u", None, ids=[1] * 10)

    def test_a_small_pool_is_not_compared(self):
        self.go(["m01", "m04"], pool={"sglang": 140_000})
        a = self.arms("m04")
        self.assertIn("140,000", a["sglang"]["error"])
        self.assertEqual(a["vllm"]["pool_tokens"], 206_704)

    def test_the_sessions_end_keeps_what_finished(self):
        self.go(["m01"], ["--stop-after", "1000", "--max-cost", "100"])
        with mock.patch.dict(os.environ, SESSION_START="0"):
            card = self.go(["m04"], ["--stop-after", "60"])
        self.assertEqual(self.code, 3)
        self.assertLess(card.t, 60 * 60)
        a = self.arms("m04")
        self.assertTrue(a["vllm"]["ok"])
        self.assertIn("stopped", a["vllm_host_tier"]["error"])
        self.assertGreater(len(a["vllm_host_tier"]["passes"]), 0)

    def test_the_second_engine_is_tried_at_smaller_shares(self):
        self.go(["m01"])
        card = Z.Card()
        real, tried = card.serving, []

        @contextlib.contextmanager
        def refuses(ad, c, *a, **k):
            if k.get("beside"):
                tried.append(c.gpu_fraction)
                if c.gpu_fraction > 0.22:
                    raise E.StartFailed({"first_error_line": "Free memory on device is less"})
            with real(ad, c, *a, **k) as x:
                yield x
        card.serving = refuses
        with Z.simulated(card, self.dir):
            quiet(run.main, ["m08"])
        self.assertEqual((tried, self.arms("m08")["beside"]["share"]), ([0.24, 0.22], 0.22))

    def test_level_2_runs_only_when_level_1_does_not_fit(self):
        self.go(["m01"])
        with mock.patch.object(run, "SMALL_INSTANCE_GIB", 5):
            self.go(["m07"])
        self.assertTrue(self.arms("m07")["level2"]["ok"])


    def test_smoke_answers_for_one_machine(self):
        for start, starts in (("100", 3), ("100", 0), ("5000", 3)):
            with mock.patch.dict(os.environ, SESSION_START=start):
                self.assertEqual(len(self.go(["smoke"]).starts), starts)
        self.assertEqual(len(list((self.dir / "earlier").iterdir())), 1)

    def sleep_test(self, pinned_gib, cached_gib=0, kept=True, shown=True):
        """m07 with the real memory readers over a made-up host: 4 GiB held by the server,
        `pinned_gib` more from its first sleep on, and `cached_gib` of files the system may
        drop. `kept` is vLLM 0.30.0, which never gives the pinned memory back; without it
        every wake does. `shown` is whether the programs' own counts include it."""
        g, asleep, slept = 2**30, [False], [False]
        real_held = run.held
        self.go(["m01"])

        def read(path):
            pinned = pinned_gib * (asleep[0] or (kept and slept[0]))
            used, lost = (4 + pinned * shown) * g, (4 + pinned) * g
            return {"/sys/fs/cgroup/memory.current": str(int(used + cached_gib * g)),
                    "/sys/fs/cgroup/memory.stat": f"anon {int(used - g)}\nfile "
                                                  f"{int((cached_gib + 1) * g)}\nshmem {g}",
                    "/proc/9/smaps_rollup": f"Rss: {int(60 * g / 1024)} kB\nPss_Anon: "
                                            f"{int(used / 1024)} kB\nPss_File: {40 * 2**20} kB",
                    "/proc/meminfo": f"MemAvailable: {int((80 * g - lost) / 1024)} kB"}.get(path, "")
        card = Z.Card()
        with Z.simulated(card, self.dir):
            post = E.post

            def watch(url, *a, **k):
                asleep[0] = "/sleep" in url
                slept[0] = slept[0] or asleep[0]
                return post(url, *a, **k)
            with mock.patch.multiple(run, held=real_held, _read=read, server_pid=lambda p: 9), \
                    mock.patch.multiple(E, post=watch, family=lambda p: {(9, "t")}):
                quiet(run.main, ["m07"])
        return self.arms("m07")

    def test_cached_files_do_not_count_as_memory_in_use(self):
        a = self.sleep_test(pinned_gib=5, cached_gib=40)
        self.assertEqual((a["level1"]["gib_needed"], a["level1"]["gib_held"]), (9, 5))
        self.assertTrue(a["level1"]["fits_16_gib_instance"])
        self.assertNotIn("level2", a)
        self.assertEqual(set(a["level1"]["rounds"][0]["asleep_gib"]),
                         {"server", "container", "machine_available"})

    def test_memory_kept_after_the_first_wake_counts_in_every_round(self):
        """The reviewer's 2 rows, and the same host giving the memory back on every wake."""
        for kept in (True, False):
            for shown in (True, False):
                with self.subTest(kept=kept, shown=shown):
                    for name in ("m01", "m07"):
                        (self.dir / f"{name}.json").unlink(missing_ok=True)
                    a = self.sleep_test(15, kept=kept, shown=shown)
                    one = a["level1"]
                    self.assertEqual([r["held_gib"] for r in one["rounds"]], [15] * 5)
                    self.assertEqual((one["gib_held"], one["gib_needed"]), (15, 19))
                    self.assertFalse(one["fits_16_gib_instance"])
                    self.assertTrue(a["level2"]["ok"])

    def test_pinned_memory_the_programs_do_not_show(self):
        """Then the memory the machine lost is what tells."""
        g = 2**30
        r = run.asleep_costs({"server": 4 * g, "container": 4 * g, "machine_available": 80 * g},
                             {"server": 4 * g, "container": 4 * g, "machine_available": 65 * g})
        self.assertEqual((r["held_gib"], r["in_use_gib"]), (15, 19))


class Streaming(unittest.TestCase):
    """The streaming readers and the request limit, against a local server."""

    @classmethod
    def setUpClass(cls):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def event(self, msg):
                self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                self.wfile.flush()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                kind = self.path.split("/")[1]
                self.send_response(400 if kind == "refuse" else 200)
                self.end_headers()
                if kind == "refuse":
                    self.wfile.write(b"too long")
                elif kind == "stall":
                    time.sleep(3)
                elif kind == "trickle":
                    with contextlib.suppress(OSError):
                        for _ in range(30):
                            self.event({"choices": [{"text": "a"}]})
                            time.sleep(0.1)
                elif self.path.endswith("/generate"):
                    for k in (1, 2, 3):
                        self.event({"text": "x" * k, "meta_info": {
                            "completion_tokens": k, "prompt_tokens": 42, "cached_tokens": 16}})
                else:
                    for k in range(3):
                        self.event({"choices": [{"text": "ab"[k % 2]}]})
                    self.event({"choices": [], "usage": {
                        "prompt_tokens": 42, "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 32}}})
                with contextlib.suppress(OSError):
                    self.wfile.write(b"data: [DONE]\n\n")

        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.srv.daemon_threads = True
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_openai(self):
        r = E.Vllm().request(self.url + "/ok", [1, 2], E.Config("x"))
        self.assertEqual((r["cached_tokens"], r["prompt_tokens"], r["text"]), (32, 42, "aba"))

    def test_sglang(self):
        r = E.Sglang().request(self.url + "/ok", [1, 2], E.Config("x", engine="sglang"))
        self.assertEqual((r["cached_tokens"], r["completion_tokens"], r["text"]), (16, 3, "xxx"))

    def test_a_stall_and_a_trickle_both_end_at_the_limit(self):
        for kind in ("stall", "trickle"):
            t0 = time.monotonic()
            with self.assertRaisesRegex(E.RequestFailed, "within"):
                E.Vllm().request(f"{self.url}/{kind}", [1], E.Config("x"), timeout=0.6)
            self.assertLess(time.monotonic() - t0, 1.5, kind)

    def test_the_sessions_end_cuts_a_request(self):
        b = B.Budget()
        b.started, b.minutes = time.time(), 0.5 / 60
        with mock.patch.object(E, "budget", b), self.assertRaises(B.OutOfTime):
            E.Vllm().request(self.url + "/stall", [1], E.Config("x"))

    def test_a_refusal_carries_the_engines_words(self):
        with self.assertRaisesRegex(E.RequestFailed, "400.*too long"):
            E.Vllm().request(self.url + "/refuse", [1], E.Config("x"))

    def test_the_default_limit_is_5_minutes(self):
        self.assertEqual(E.REQUEST_LIMIT_S, 300)


FAKE = '''\
#!{python}
import http.server, os, signal, subprocess, sys, time
print("fake engine, path", os.environ["PATH"].split(os.pathsep)[0], flush=True)
if {dies}:
    sys.exit("ValueError: simulated refusal")
# A worker in its own session that ignores SIGTERM, the way an MPI worker outlives its server.
subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, "
                  "signal.SIG_IGN); time.sleep(60)"], start_new_session=True)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


class Processes(unittest.TestCase):
    """serving() and stop() with real processes. Every one started here is stopped by it."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.bin = pathlib.Path(d.name)
        p = mock.patch.multiple(E, LOGS=self.bin / "logs", STOP_LIMIT_S=1, sleep=lambda s:
                                time.sleep(0.05), card_used_mib=lambda: None)
        p.start()
        self.addCleanup(p.stop)

    def engine(self, dies=False):
        f = self.bin / "vllm"
        f.write_text(FAKE.format(python=sys.executable, dies=dies))
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
        return E.Vllm(bin_dir=str(self.bin))

    def test_a_worker_outside_the_group_is_stopped_too(self):
        with E.serving(self.engine(), E.Config("t"), mock.Mock()) as (url, _):
            time.sleep(0.3)
            pid = next(p for p, (parent, g, _) in E.processes().items() if parent == os.getpid()
                       and p == g)
            mine = E.family(pid)
            self.assertEqual(len(mine), 2)
        self.assertEqual(E._live(mine), [])

    def test_the_engine_finds_the_tools_installed_beside_it(self):
        with E.serving(self.engine(), E.Config("t"), mock.Mock()) as (_, log):
            self.assertIn(f"path {self.bin}", log.read_text())

    def test_a_refused_start_is_data(self):
        with self.assertRaises(E.StartFailed) as e:
            with E.serving(self.engine(dies=True), E.Config("t"), mock.Mock()):
                pass
        self.assertIn("simulated refusal", " ".join(e.exception.info["log_tail"]))

    def test_a_missing_command(self):
        with self.assertRaises(E.NotInstalled):
            with E.serving(E.Vllm(bin_dir=str(self.bin)), E.Config("t"), mock.Mock()):
                pass

    def test_a_card_still_in_use_stops_the_next_start(self):
        ticks = iter(range(0, 1000, 10))
        with mock.patch.multiple(E, card_used_mib=lambda: 9_000, clock=lambda: next(ticks)):
            with self.assertRaisesRegex(E.StartFailed, "9,000 MiB"):
                E.wait_for_empty_card("t")


class Runpod(http.server.ThreadingHTTPServer):
    """Runpod's API as the scripts use it. `refuse` names the calls it answers with 403, and
    `says` is (GraphQL's status, v2's status) for a key it knows and does not let through."""

    def __init__(self, refuse=(), longest=191, says=None, on_name=None, stops_=True):
        self.calls, self.refuse, self.longest, self.says = [], refuse, longest, says
        self.on_name, self.stops_ = on_name, stops_             # what a new name does; a pod that stops
        self.pod = {"id": "pod1", "name": "aie-ch08-l4-e", "status": "RUNNING",
                    "ssh": {"direct": {"host": "1.2.3.4", "port": 2222}}}
        super().__init__(("127.0.0.1", 0), self.Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_port}"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def answer(self):
            s = self.server
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw) if raw else {}
            what = ("stop" if "podStop" in str(body) or body.get("action") == "stop" else
                    "delete" if self.command == "DELETE" else body.get("action") or (
                        "create" if self.path == "/v2/pods" else
                        next(iter(body), "read") if self.command == "PATCH" else "read"))
            code = (401 if self.headers["Authorization"] != "Bearer k3y" else
                    403 if what in s.refuse else 200)
            if s.says:
                code = s.says[self.path != "/graphql"]
            if what == "name" and len(body["name"]) > s.longest:
                code = 422
            if code == 200 and not s.says:
                if what in ("name", "stopAt", "start", "create"):
                    s.pod.update({k: v for k, v in body.items() if k != "action"})
                if what == "name" and s.on_name:
                    s.on_name()
                if what in ("start", "create"):
                    s.pod["status"] = "RUNNING"
                if what == "stop" and s.stops_:
                    s.pod["status"] = "EXITED"
            s.calls.append((what, code))
            out = {"errors": [{"message": "Unauthorized"}], "data": None} if s.says or code != 200 else (
                {"data": {"podStop": {"id": "pod1", "desiredStatus": "EXITED"},
                             "pod": s.pod}} if self.path == "/graphql" else s.pod)
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
        do_GET = do_POST = do_PATCH = do_DELETE = answer

    def stops(self):
        return self.calls.count(("stop", 200))


OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 148.00 MiB."


class LastWords(unittest.TestCase):
    """What leaves the pod when a session fails, read back from the stand-in's pod record."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)
        (self.dir / "logs").mkdir()

    def say(self, key="k3y", code=1, **kw):
        api = Runpod(**kw)
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        env = {"RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": key}
        with mock.patch.dict(os.environ, env), mock.patch.object(L, "API", api.url):
            code, out = quiet(L.main, code, self.dir)
        return code, out, api

    def smoke(self):
        (self.dir / "smoke.json").write_text(json.dumps({"arms": {
            "vllm": {"ok": True},
            "sglang": {"ok": False, "error": OOM, "start": {"log": "smoke-sglang.log"}},
            "trtllm": {"ok": False, "error": "SmokeFailed: imports_trtllm is ImportError: libx"}}}))
        (self.dir / "session.json").write_text('{"started_epoch": 1.0}')
        (self.dir / "logs" / "smoke-sglang.log").write_text(
            "first line\n  0%|  | 0/50\rCapturing 4096\n" + "filler\n" * 40 + OOM + "\nkey k3y\n")

    def test_the_pods_name_says_which_step_failed_and_why(self):
        self.smoke()
        code, out, api = self.say(longest=1_000)
        self.assertEqual(code, 0, out)
        name = api.pod["name"]
        self.assertTrue(name.startswith("aie-ch08-l4-e FAILED: smoke sglang: " + OOM), name)
        self.assertIn("libx", name)
        self.assertNotIn("vllm:", name)
        self.assertIn("filler", out)                    # the log's own last lines are printed
        self.assertNotIn("first line", out)
        self.assertNotIn("k3y", out + name)
        self.assertEqual([c for c, _ in api.calls][0], "stopAt")
        self.assertIn("stopAt", api.pod)

    def test_a_name_too_long_is_cut_and_a_second_failure_replaces_the_first(self):
        self.smoke()
        _, _, api = self.say(longest=191)
        self.assertIn(OOM, api.pod["name"])
        self.assertLessEqual(len(api.pod["name"]), 191)
        with mock.patch.dict(os.environ, {"RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "k3y"}), \
                mock.patch.object(L, "API", api.url):
            quiet(L.main, 1, self.dir)
        self.assertEqual(api.pod["name"].count("FAILED"), 1)

    def test_no_name_without_a_stop_time_first(self):
        self.smoke()
        code, out, api = self.say(refuse=("stopAt",))
        self.assertEqual((code, api.calls), (1, [("stopAt", 403)]))
        self.assertIn("not sent", out)
        self.assertIn(OOM, out)

    def test_a_finished_session_moves_the_stop_time_and_keeps_its_name(self):
        (self.dir / "smoke.json").write_text('{"arms": {"vllm": {"ok": true}}}')
        code, out, api = self.say(code=0)
        self.assertEqual((code, api.calls), (0, [("stopAt", 200)]), out)
        self.assertEqual(api.pod["name"], "aie-ch08-l4-e")
        ahead = calendar.timegm(time.strptime(api.pod["stopAt"], "%Y-%m-%dT%H:%M:%SZ")) - time.time()
        self.assertAlmostEqual(ahead, 600, delta=30)

    def test_a_session_that_finished_with_failed_arms_says_which(self):
        """run.py ends with 0 when an arm of m01 failed, and nothing said so."""
        (self.dir / "m01.json").write_text(json.dumps({"arms": {"vllm": {"ok": True}, "sglang": {
            "ok": False, "error": "BadReply: asked for 32 tokens, the engine wrote 30"}}}))
        code, out, api = self.say(code=0)
        self.assertEqual(code, 0, out)
        self.assertEqual(api.pod["name"], "aie-ch08-l4-e FINISHED, FAILED: m01 sglang: BadReply: "
                                          "asked for 32 tokens, the engine wrote 30")
        with mock.patch.dict(os.environ, {"RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "k3y"}), \
                mock.patch.object(L, "API", api.url):
            quiet(L.main, 1, self.dir)                              # said again, it replaces the first
        self.assertTrue(api.pod["name"].startswith("aie-ch08-l4-e FAILED: m01"), api.pod["name"])
        self.assertNotIn("FINISHED", api.pod["name"])

    def test_a_failure_before_any_result(self):
        """An install that failed wrote no result, and an arm cut short wrote no error."""
        (self.dir / "logs" / "install-sglang.log").write_text("error: no space left on device\n")
        self.assertIn("install-sglang: error: no space left", self.say()[2].pod["name"])
        (self.dir / "smoke.json").write_text('{"arms": {"sglang": {"ok": false}}}')
        self.assertIn("smoke sglang: it was running", self.say()[2].pod["name"])


class SessionScript(unittest.TestCase):
    """session.sh with stand-ins: does the pod stop however the steps end?"""

    def go(self, python, left=600, place="volume", mounted=True, tar=None, uv="", refuse=(),
           ctl=True, key="k3y", says=None, asked=1):
        """The pod is gone, and the script with it, after `asked` stops, taken or refused. Until
        then the script asks again. The exit code is then the one it printed."""
        self.api = Runpod(refuse, says=says)
        self.addCleanup(self.api.server_close)
        self.addCleanup(self.api.shutdown)
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            b, m = d / "bin", d / place / "01" / "measure"
            b.mkdir()
            m.mkdir(parents=True)
            (d / "volume").mkdir(exist_ok=True)
            for f in ("session.sh", "stop_pod.py", "last_words.py"):
                (m / f).write_text((HERE / f).read_text())
            # The same file with a stand-in for the volume Runpod mounts at /workspace.
            code = (HERE / "budget.py").read_text()
            for old, new in (('VOLUME = "/workspace"', f'VOLUME = "{d / "volume"}"'),
                             ("MOUNTED = os.path.ismount", f"MOUNTED = lambda p: {mounted}")):
                self.assertEqual(code.count(old), 1)
                code = code.replace(old, new)
            (m / "budget.py").write_text(code)
            calls = d / "calls"

            def tool(name, body):
                (b / name).write_text(body)
                (b / name).chmod(0o755)
            tool("python3", f'#!/bin/bash\n[ "$1" = -m ] && exit 0\nexec "{sys.executable}" "$@"\n')
            if ctl:
                tool("runpodctl", f'#!/bin/bash\necho "runpodctl $*" >> "{calls}"\n')
            tool("apt-get", "#!/bin/bash\n")
            if tar:
                tool("tar", tar)
            tool("fakepython", f'#!/bin/bash\necho "python $* HF=$HF_HOME UV=$UV_CACHE_DIR" >> '
                               f'"{calls}"\n{python}\n')
            tool("uv", f'#!/bin/bash\necho "uv $* LOCK=$UV_LOCK_TIMEOUT" >> "{calls}"\n{uv}\n'
                       f'if [ "$1" = venv ]; then '
                       f'mkdir -p "${{@: -1}}/bin" && ln -s "{b}/fakepython" "${{@: -1}}/bin/python"; fi\n')
            # `timeout [-k N] LIMIT cmd...`, which macOS does not ship
            tool("timeout", textwrap.dedent(f'''\
                #!{sys.executable}
                import os, signal, subprocess, sys
                a = sys.argv[1:]
                a = a[2:] if a[0] == "-k" else a
                s = float(a[0].rstrip("m")) * (60 if a[0].endswith("m") else 1)
                p = subprocess.Popen(a[1:], start_new_session=True)
                try: sys.exit(p.wait(s))
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); sys.exit(124)
                '''))
            limit = int(B.Budget().minutes * 60)
            # Only the system's folders after the stand-ins, so no real runpodctl is ever found.
            env = {**os.environ, "PATH": f"{b}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(d),
                   "HF_HOME": "/workspace/hf", "UV_CACHE_DIR": "/workspace/uv",   # the image's
                   "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": key, "STOP_API": self.api.url,
                   "STOP_WAIT_S": "0", "PAUSE": "0", "STOP_AGAIN_S": "0.3" if asked > 1 else "5",
                   "SESSION_START": str(int(time.time()) - limit + left)}
            out, err = d / "session.out", d / "session.err"
            self.said_at_the_name = None

            def on_name():
                self.said_at_the_name = out.read_text()
            self.api.on_name = on_name
            with open(out, "w") as o, open(err, "w") as e:
                p = subprocess.Popen(["bash", str(m / "session.sh")], env=env, stdout=o, stderr=e,
                                     start_new_session=True)
                end = time.time() + 60
                while p.poll() is None and time.time() < end:
                    said = calls.read_text() if calls.exists() else ""
                    tried = sum(what == "stop" for what, _ in self.api.calls)
                    if self.api.stops() >= asked or "runpodctl stop" in said or (
                            not ctl and tried - self.api.stops() >= asked):
                        time.sleep(0.2)
                        break
                    time.sleep(0.05)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)        # the pod's end, and only this script's
                p.wait()
            self.kept = sorted(p.name for p in m.glob("*.tgz"))
            r = subprocess.CompletedProcess([], p.returncode, out.read_text(), err.read_text())
            ended = re.search(r"the session ended with exit code (\d+)", r.stdout)
            r.returncode = int(ended.group(1)) if ended else r.returncode
            return r, calls.read_text() if calls.exists() else ""

    def test_finished(self):
        r, calls = self.go("exit 0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.api.stops(), calls.count("runpodctl")), (1, 0))
        self.assertEqual(self.api.pod["name"], "aie-ch08-l4-e")     # only a failure changes it
        done = [c for c, code in self.api.calls if code == 200]
        self.assertLess(done.index("stopAt"), done.index("stop"))   # the way out, on every ending
        move = re.search(r"vLLM and SGLang are installed\. Move the pod's stop time to (\S+)", r.stdout)
        ends = calendar.timegm(time.strptime(move.group(1), "%Y-%m-%dT%H:%M:%SZ"))
        self.assertAlmostEqual(ends - time.time(), 600, delta=30)
        self.assertGreater(move.start(), r.stdout.index("sglang installed"))
        self.assertGreater(move.start(), r.stdout.index("vllm installed"))
        self.assertEqual(self.kept, ["ch08-results.tgz"])
        self.assertNotIn("=/workspace", calls)            # no download lands on the small volume
        self.assertLess(calls.index("run.py prepare"), calls.index(" all"))
        for line in ("torch==2.9.1 torchvision tensorrt_llm==1.2.1", "--torch-backend=cu130",
                     "--extra-index-url https://pypi.nvidia.com", "-e "):
            self.assertIn(line, calls)
        installs = [c for c in calls.splitlines() if c.startswith("uv pip install")]
        self.assertEqual(len(installs), 5)
        for c in installs:                                # as long as an install's own 45 minutes
            self.assertTrue(c.endswith("LOCK=2700"), c)

    def test_sglang_fails_while_vllm_still_installs(self):
        """The failure ends the session at once: on the L4 it was read 15 minutes late."""
        t0 = time.time()
        r, calls = self.go("exit 0", uv='case "$*" in *sglang==*) exit 2;; *" vllm=="*) sleep 45;; esac')
        self.assertLess(time.time() - t0, 40)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("sglang did not install", r.stdout)
        self.assertNotIn("Move the pod's stop time", r.stdout)
        self.assertNotIn(" all", calls)
        self.assertEqual(self.api.stops(), 1)

    def test_without_tensorrt_llm_the_session_goes_on(self):
        r, calls = self.go("exit 0", uv='case "$*" in *tensorrt_llm==*) exit 2;; esac')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("trtllm did not install", r.stdout)
        self.assertEqual(r.stdout.count("Move the pod's stop time"), 1)
        self.assertIn(" all", calls)

    def test_a_slow_tensorrt_llm_does_not_hold_the_stop_time_back(self):
        r, _ = self.go("exit 0", uv='case "$*" in *tensorrt_llm==*) sleep 3;; esac')
        self.assertLess(r.stdout.index("Move the pod's stop time"), r.stdout.index("trtllm installed"))

    def test_smoke_fails(self):
        """The reason is off the pod before the stop, with nobody copying."""
        r, calls = self.go('case "$*" in *" all") mkdir -p results; echo \'{"arms": {"sglang": '
                           '{"ok": false, "error": "out of memory"}}}\' > results/smoke.json; '
                           'exit 1;; esac')
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED: smoke sglang: out of memory", self.api.pod["name"])
        done = [c for c, code in self.api.calls if code == 200]
        self.assertLess(done.index("name"), done.index("stop"))
        self.assertEqual(self.api.stops(), 1)
        # a new name may reset the pod, and boot.sh starts nothing once this line is there
        self.assertIn("stopping the pod", self.said_at_the_name)

    def test_a_finished_session_with_a_failed_arm_leaves_its_reason(self):
        r, _ = self.go('case "$*" in *" all") mkdir -p results; echo \'{"arms": {"sglang": '
                       '{"ok": false, "error": "wrote 30"}}}\' > results/m01.json;; esac')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.api.pod["name"], "aie-ch08-l4-e FINISHED, FAILED: m01 sglang: wrote 30")
        self.assertEqual(self.api.stops(), 1)

    def test_a_reason_that_cannot_be_sent_still_stops_the_pod(self):
        r, _ = self.go('case "$*" in *" all") exit 1;; esac', refuse=("stopAt", "name"))
        self.assertIn("not sent", r.stdout)
        self.assertEqual(self.api.stops(), 1)

    def test_the_stop_without_runpodctl_and_the_stop_with_it(self):
        self.go("exit 0", ctl=False)
        self.assertEqual(self.api.stops(), 1)
        _, calls = self.go("exit 0", refuse=("stop",))      # the API says no: the second way
        self.assertIn("runpodctl stop pod pod1", calls)

    def test_it_asks_until_the_pod_is_gone(self):
        r, _ = self.go("exit 0", ctl=False, asked=3)                # a yes is not a stopped pod
        self.assertEqual(self.api.stops(), 3)
        self.assertEqual(r.stdout.count("the pod is still here: asking again"), 2, r.stdout)
        r, _ = self.go("exit 0", ctl=False, refuse=("stop",), asked=15)     # past the first 6 tries
        self.assertIn("STOP THE MACHINE BY HAND", r.stdout)
        self.assertIn("try 1 of 1", r.stdout)
        self.assertIn('sleep "${STOP_AGAIN_S:-60}"', (HERE / "session.sh").read_text())

    def test_a_pod_that_cannot_stop_itself_installs_nothing(self):
        """Runpod says "Unauthorized" with a 200, and the look took that for a yes. runpodctl
        is no way round it: it holds the same key."""
        for kw in ({"key": "wrong", "ctl": False}, {"key": "wrong"}, {"says": (200, 401)},
                   {"says": (200, 403)}, {"says": (401, 403)}, {"says": (500, 500)}):
            with self.subTest(kw):
                r, calls = self.go("exit 0", **kw)
                self.assertEqual(r.returncode, 1)
                self.assertIn("cannot stop itself", r.stdout)
                self.assertNotIn("uv", calls)
                self.assertNotIn("Move the pod's stop time", r.stdout)

    def test_vllm_does_not_install(self):
        r, calls = self.go('case "$*" in *prepare*) exit 1;; esac')
        self.assertEqual(r.returncode, 1)
        self.assertNotIn(" all", calls)
        self.assertEqual(self.api.stops(), 1)

    def test_something_hangs(self):
        r, calls = self.go('case "$*" in *" all") sleep 50;; esac', left=4)
        self.assertEqual(r.returncode, 124, r.stdout + r.stderr)
        self.assertEqual(self.api.stops(), 1)

    def test_off_the_volume_nothing_starts(self):
        """A stopped pod erases every place but its volume, so nothing runs, or stops, there."""
        for kw, words in (({"place": "root"}, "erased when the pod stops"),
                          ({"mounted": False}, "no volume disk is mounted")):
            r, calls = self.go("exit 0", **kw)
            self.assertEqual((r.returncode, calls), (2, ""), kw)
            self.assertIn(words, r.stderr)
            self.assertIn("still running", r.stdout)

    def test_a_failed_archive_still_stops_the_pod(self):
        r, calls = self.go("exit 0", tar="#!/bin/bash\nexit 1\n")
        self.assertIn("the results are the files in", r.stdout)
        self.assertEqual(self.api.stops(), 1)

    def test_no_time_left(self):
        r, calls = self.go("exit 0", left=-5)
        self.assertNotIn("uv", calls)
        self.assertEqual(self.api.stops(), 1)


class StopPod(unittest.TestCase):
    """stop_pod.py, chapter 11's file, on its own."""

    def ask(self, *argv, **kw):
        api = Runpod(**kw)
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        r = subprocess.run([sys.executable, str(HERE / "stop_pod.py"), *argv], text=True,
                           capture_output=True, env={**os.environ, "STOP_API": api.url,
                                                     "STOP_WAIT_S": "0", "RUNPOD_POD_ID": "pod1",
                                                     "RUNPOD_API_KEY": "k3y"})
        self.assertNotIn("k3y", r.stdout + r.stderr)
        return r, api

    def test_only_an_answer_with_the_pods_id_is_a_yes(self):
        r, api = self.ask("--check")
        self.assertEqual((r.returncode, api.stops()), (0, 0), r.stdout)
        for says in ((200, 401), (200, 403), (401, 403), (200, 200), (500, 500)):
            with self.subTest(says):
                r, _ = self.ask("--check", says=says)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn(f"/graphql {says[0]}: ", r.stdout)            # both raw answers
                self.assertIn(f"/v2/pods/pod1 {says[1]}: ", r.stdout)
                self.assertEqual(self.ask(says=says)[0].returncode, 1)      # nor a stop

    def test_once_is_one_try(self):
        self.assertEqual(self.ask("--once")[1].calls, [("stop", 200)])
        r, _ = self.ask("--once", refuse=("stop",))
        self.assertEqual((r.returncode, r.stdout.count("try ")), (1, 1))
        self.assertEqual(self.ask(refuse=("stop",))[0].stdout.count("try "), stop_pod.TRIES)


class Rented(unittest.TestCase):
    """boot.sh and first_run.sh, whole, with stand-ins for Runpod, git, tmux, ssh and scp."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name).resolve()
        (self.dir / "bin").mkdir()

    def tool(self, name, body):
        (self.dir / "bin" / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.dir / "bin" / name).chmod(0o755)

    def api(self, **kw):
        api = Runpod(**kw)
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        return api

    def calls(self):
        path = self.dir / "calls"
        return path.read_text() if path.exists() else ""

    def boot(self, got="a" * 40, want="a" * 40, clone=0, ended=False, asked=1, used=None):
        """boot.sh as Runpod runs it: its text, after `bash -c`."""
        api = self.api()
        volume = self.dir / f"volume{len(list(self.dir.glob('volume*')))}"
        volume.mkdir()
        if ended:
            (volume / "session.out").write_text("2026-12-24T18:29:00Z stopping the pod\n")
        self.tool("git", f'if [ "$1" = clone ]; then [ {clone} = 0 ] && mkdir -p "${{@: -1}}/.git"; exit {clone}; fi\n'
                         f'[ -d "$2/.git" ] && echo {got}')
        self.tool("tmux", f'echo "tmux $*" >> "{self.dir}/calls"')
        self.tool("sleep", '[ "$1" = 5 ] || exec /bin/sleep "$1"')
        env = {**os.environ, "PATH": f"{self.dir}/bin:{os.environ['PATH']}", "VOL": str(volume),
               "START": "/bin/sleep 20", "STOP_API": api.url, "STOP_AGAIN_S": "0.2",
               "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "k3y"}
        env.update({k: v for k, v in (("CH08_COMMIT", want), ("CH08_USED_S", used)) if v is not None})
        p = subprocess.Popen(["bash", "-c", (HERE / "boot.sh").read_text()], env=env,
                             start_new_session=True)
        out, end = volume / "boot.out", time.time() + 20
        done = r"session started|already ended"
        while time.time() < end and api.stops() < asked and not (
                out.exists() and re.search(done, out.read_text())):
            time.sleep(0.05)
        self.assertIsNone(p.poll())                         # the image's own start still runs
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        said, called = out.read_text(), self.calls()
        (self.dir / "calls").unlink(missing_ok=True)
        self.assertNotIn("k3y", said)
        t0 = volume / "t0"
        self.used = time.time() - int(t0.read_text()) if t0.exists() else None
        return api, said, called

    def test_the_expected_commit_starts_the_session(self):
        api, said, calls = self.boot(used="2150")
        self.assertIn("tmux new -d -s ch08", calls, said)
        self.assertIn("bash session.sh", calls)
        self.assertEqual(api.stops(), 0)
        self.assertAlmostEqual(self.used, 2_150 + 60, delta=10)     # what earlier pods spent counts
        self.boot()
        self.assertAlmostEqual(self.used, 60, delta=10)

    def test_any_other_commit_stops_the_pod(self):
        """On 2026-12-25 GitHub still held the code of the fourth start."""
        for kw in ({"got": "b" * 40}, {"want": None}, {"want": "a" * 7}, {"clone": 1}):
            with self.subTest(kw):
                api, said, calls = self.boot(asked=3, **kw)         # until the pod is gone
                self.assertGreaterEqual(api.stops(), 3, said)
                self.assertNotIn("session.sh", calls)
                self.assertIn("not the code the session needs", said)

    def test_a_reset_after_the_end_starts_nothing(self):
        api, said, calls = self.boot(ended=True)
        self.assertEqual((api.stops(), calls), (0, ""), said)

    def first_run(self, mode, log=OOM, reset=False, **kw):
        """The computer that rents and the pod are both this folder; `pod/` is the pod's disk."""
        pod = self.dir / "pod"
        measure = pod / ("workspace/aie/ch08-inference-engines/01_main-chapter-code/measure"
                         if mode == "card" else "root/ch08")
        (measure / "results/logs").mkdir(parents=True, exist_ok=True)
        if mode == "card":
            (measure / "results/logs/smoke-sglang.log").write_text(f"starting\n{log}\n")
            (measure / "results/smoke.json").write_text('{"arms": {"sglang": {"ok": false}}}')
        stat_ = pod / "stat"
        stat_.write_text(" ".join(map(str, range(1, 40))))

        def on_name():
            if reset:
                stat_.write_text(" ".join(map(str, range(101, 140))))
        api = self.api(on_name=on_name, **kw)
        api.pod.update(name="aie-ch08-l4-d", status="EXITED")
        (pod / "environ").write_text(f"RUNPOD_POD_ID=pod1\0RUNPOD_API_KEY=k3y\0OTHER=x\0")
        local = (f's=${{s//\\/proc\\/1\\//{pod}/}}; s=${{s//\\/workspace\\//{pod}/workspace/}}; '
                 f's=${{s//\\/root\\//{pod}/root/}}')
        self.tool("ssh", f's="${{@: -1}}"; echo "ssh $s" >> "{self.dir}/calls"\n{local}\n'
                         f'exec env -u RUNPOD_API_KEY STOP_API={api.url} STOP_WAIT_S=0 bash -c "$s"')
        self.tool("scp", f'echo "scp $*" >> "{self.dir}/calls"\na=()\nwhile [ $# -gt 0 ]; do case $1 in '
                         f'-i|-o|-P) shift 2;; *) s=${{1#root@1.2.3.4:}}; {local}; a+=("$s"); shift;; esac; done\n'
                         f'exec cp "${{a[@]}}"')
        self.tool("curl", f'exec /usr/bin/curl "${{@/https:\\/\\/api.runpod.io/{api.url}}}"')
        self.tool("sleep", ":")
        (self.dir / "key").write_text("private")
        (self.dir / "key.pub").write_text("ssh-ed25519 AAAA test\n")
        r = subprocess.run(["bash", str(HERE / "first_run.sh"), mode], text=True, timeout=60,
                           capture_output=True,
                           env={**os.environ, "PATH": f"{self.dir}/bin:{os.environ['PATH']}",
                                "RUNPOD_API_KEY": "k3y", "SSH_KEY": str(self.dir / "key"),
                                "OUT": str(self.dir / "out"), "POD": "pod1"})
        self.assertNotIn("k3y", r.stdout + r.stderr + self.calls())
        return r, api

    def test_the_readme_holds_the_lines_to_run(self):
        text = (HERE / "README.md").read_text()
        for line in ("bash first_run.sh card\n", "bash first_run.sh cpu\n", "CH08_COMMIT", "CH08_USED_S",
                     '"$(cat boot.sh)"', "vLLM and SGLang are installed"):
            self.assertIn(line, text)

    def test_the_small_run_on_the_stopped_pod(self):
        for reset in (False, True):
            with self.subTest(reset=reset):
                r, api = self.first_run("card", reset=reset)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual([r.stdout.count(f"{k} of 4 PASSED") for k in (1, 2, 3, 4)], [1] * 4,
                                 r.stdout)
                self.assertEqual("THE NEW NAME RESTARTED" in r.stdout, reset, r.stdout)
                self.assertEqual("did not restart" in r.stdout, not reset)
                what = [c for c, _ in api.calls if c != "read"]
                self.assertEqual(what, ["start", "stopAt", "name", "stop"])
                self.assertEqual(api.pod["status"], "EXITED")       # and it is not deleted
                self.assertTrue(list((self.dir / "out").glob("first-run-*/smoke-sglang.log")))

    def test_the_small_run_stops_at_another_fault(self):
        r, api = self.first_run("card", log="RuntimeError: ninja: build stopped")
        self.assertEqual(r.returncode, 1)
        self.assertIn("STOP HERE", r.stdout)
        self.assertNotIn("2 of 4", r.stdout)
        self.assertEqual([c for c, _ in api.calls if c != "read"], ["start", "stop"])

    def test_the_small_run_when_no_card_is_free(self):
        r, api = self.first_run("card", refuse=("start",))
        self.assertEqual(r.returncode, 1)
        self.assertIn("first_run.sh cpu", r.stdout)
        self.assertEqual([c for c, _ in api.calls], ["start"])
        r, api = self.first_run("cpu")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 of 4 STAYS OPEN", r.stdout)
        self.assertIn("4 of 4 PASSED", r.stdout)
        self.assertEqual([c for c, _ in api.calls if c != "read"],
                         ["create", "stopAt", "name", "stop", "delete"])
        self.assertEqual((api.pod["cpu"]["id"], "gpu" in api.pod), ("cpu3c", False))

    def test_a_pod_that_does_not_stop_is_no_pass(self):
        r, api = self.first_run("cpu", stops_=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("4 of 4 FAILED", r.stdout)
        self.assertNotIn("delete", [c for c, _ in api.calls])

    def test_every_start_has_a_stop_time_15_minutes_ahead(self):
        for mode in ("card", "cpu"):
            _, api = self.first_run(mode, refuse=("name", "stopAt"))        # keep the first one
            ahead = calendar.timegm(time.strptime(api.pod["stopAt"], "%Y-%m-%dT%H:%M:%SZ")) - time.time()
            self.assertAlmostEqual(ahead, 900, delta=60, msg=mode)


if __name__ == "__main__":
    unittest.main(verbosity=1)
