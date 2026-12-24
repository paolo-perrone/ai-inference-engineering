#!/usr/bin/env python3
"""Tests for chapter 8's measurement code. No GPU, no engine, no network.

  python3 test_run.py                 all of them, about a minute
  python3 test_run.py Failures        one group

Log lines are each engine's own format strings, read at the pinned version, filled with
obviously synthetic values: they test the parsing, never a result. `Failures` runs run.py's
subcommands against simulate.py's card and breaks things on purpose. `Processes` starts and
stops real ones, and `SessionScript` runs session.sh with stand-ins for uv, apt and Runpod.
"""
import contextlib
import http.server
import io
import json
import os
import pathlib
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
import radix  # noqa: E402
import run  # noqa: E402
import session as S  # noqa: E402
import simulate as Z  # noqa: E402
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
        argv, _ = E.Sglang().command(E.Config("x", engine="sglang"), 1)
        f = float(argv[argv.index("--mem-fraction-static") + 1])
        for weights in (8.2, 8.6):            # GiB; the pool formula of kv_cache_configurator.py
            pool = (21.84 - weights - 21.84 * (1 - f)) * 2**30 / E.BYTES_PER_TOKEN
            self.assertGreater(pool, radix.POOL)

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


class SessionScript(unittest.TestCase):
    """session.sh with stand-ins: does the pod stop however the steps end?"""

    def go(self, python, left=600, place="volume", mounted=True, tar=None, uv=""):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            b, m = d / "bin", d / place / "01" / "measure"
            b.mkdir()
            m.mkdir(parents=True)
            (d / "volume").mkdir(exist_ok=True)
            (m / "session.sh").write_text((HERE / "session.sh").read_text())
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
            env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "HOME": str(d),
                   "HF_HOME": "/workspace/hf", "UV_CACHE_DIR": "/workspace/uv",   # the image's
                   "RUNPOD_POD_ID": "pod1", "PAUSE": "0", "SESSION_START": str(int(time.time()) - limit + left)}
            r = subprocess.run(["bash", str(m / "session.sh")], env=env, capture_output=True,
                               text=True, timeout=60)
            self.kept = sorted(p.name for p in m.glob("*.tgz"))
            return r, calls.read_text() if calls.exists() else ""

    def test_finished(self):
        r, calls = self.go("exit 0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls.count("runpodctl stop pod pod1"), 1)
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
        self.assertNotIn(" all", calls)
        self.assertIn("runpodctl stop pod pod1", calls)

    def test_without_tensorrt_llm_the_session_goes_on(self):
        r, calls = self.go("exit 0", uv='case "$*" in *tensorrt_llm==*) exit 2;; esac')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("trtllm did not install", r.stdout)
        self.assertIn(" all", calls)

    def test_smoke_fails(self):
        r, calls = self.go('case "$*" in *" all") exit 1;; esac')
        self.assertEqual(r.returncode, 1)
        self.assertIn("runpodctl stop pod pod1", calls)

    def test_vllm_does_not_install(self):
        r, calls = self.go('case "$*" in *prepare*) exit 1;; esac')
        self.assertEqual(r.returncode, 1)
        self.assertNotIn(" all", calls)
        self.assertIn("runpodctl stop pod pod1", calls)

    def test_something_hangs(self):
        r, calls = self.go('case "$*" in *" all") sleep 50;; esac', left=4)
        self.assertEqual(r.returncode, 124, r.stdout + r.stderr)
        self.assertIn("runpodctl stop pod pod1", calls)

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
        self.assertIn("runpodctl stop pod pod1", calls)

    def test_no_time_left(self):
        r, calls = self.go("exit 0", left=-5)
        self.assertNotIn("uv", calls)
        self.assertIn("runpodctl stop pod pod1", calls)


if __name__ == "__main__":
    unittest.main(verbosity=1)
