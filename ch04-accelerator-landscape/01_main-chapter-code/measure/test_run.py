#!/usr/bin/env python3
"""Tests for chapter 4's measurement code. No GPU, no vLLM, no torch, no llama.cpp needed.

  python3 test_run.py

Each fixture is written in the format its tool emits, with the source file named beside it:
llama-bench's -o json (llama.cpp v1.0.0), vLLM 0.30.0's ROCm backend log lines, an
OpenAI-style chat completion stream, and nvidia-smi's csv query rows. The numbers inside the
fixtures are made up for the parsers only; no test asserts a measured value.
"""
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import hf_offload  # noqa: E402
import logparse  # noqa: E402
import run  # noqa: E402


def bench_row(ngl, threads, samples_ns, n_gen=180):
    """One object as llama-bench's json_printer writes it: test::get_fields() then samples."""
    return {"build_commit": "a6d1a74", "build_number": 1, "cpu_info": "AMD EPYC 7R13",
            "gpu_info": "NVIDIA L4", "backends": "CUDA", "model_filename": "q.gguf",
            "model_type": "qwen2 7B BF16", "n_batch": 2048, "n_ubatch": 512,
            "n_threads": threads, "n_gpu_layers": ngl, "n_prompt": 0, "n_gen": n_gen,
            "n_depth": 1457, "avg_ns": sum(samples_ns) // len(samples_ns),
            "samples_ns": samples_ns, "samples_ts": [n_gen / (s / 1e9) for s in samples_ns]}


class LlamaBench(unittest.TestCase):
    def test_ngl_mapping_keeps_head_on_gpu(self):
        self.assertEqual([common.ngl_for_cpu_layers(k) for k in (0, 7, 14)], [29, 22, 15])
        with self.assertRaises(ValueError):
            common.ngl_for_cpu_layers(28)

    def test_parse_and_step(self):
        text = json.dumps([bench_row(22, 2, [45_000_000_000, 46_800_000_000, 45_900_000_000])])
        rows = logparse.llama_bench(text)
        med, spread = logparse.decode_step_ms(rows[0])
        self.assertAlmostEqual(med, 255.0, places=3)     # 45.9 s / 180 tokens
        self.assertAlmostEqual(spread, 10.0, places=3)

    def test_prompt_row_refused(self):
        row = bench_row(29, 4, [1_000_000])
        row["n_prompt"], row["n_gen"] = 512, 0
        with self.assertRaises(ValueError):
            logparse.decode_step_ms(row)

    def test_command_covers_every_split_and_thread(self):
        cmd = run.llama_bench_cmd(pathlib.Path("/x/llama-bench"))
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "29,22,15")
        self.assertEqual(cmd[cmd.index("-t") + 1], "2,4")
        for flag, val in (("-p", "0"), ("-n", "180"), ("-d", "1457"), ("-nopo", "1"), ("-o", "json")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)


class Arithmetic(unittest.TestCase):
    def test_two_term_sum_matches_report_1(self):
        # report 1: 15 GB/s host, L4 300 GB/s: about 255 ms at 7 layers, about 464 at 14
        self.assertAlmostEqual(common.predicted_step_ms(0, 300, 15), 47.0, delta=0.1)
        self.assertAlmostEqual(common.predicted_step_ms(7, 300, 15), 255, delta=5)
        self.assertAlmostEqual(common.predicted_step_ms(14, 300, 15), 464, delta=8)

    def test_offload_step_matches_hand_arithmetic(self):
        # 55.4 ms all-GPU step, 7 layers (3.25 GB) at 56.3 GB/s: 42.6 + 57.7 = about 100 ms
        self.assertAlmostEqual(common.offload_step_ms(55.4, 7, 56.3), 100.4, delta=0.5)
        self.assertEqual(common.offload_step_ms(55.4, 0, 56.3), 55.4)

    def test_thread_verdict(self):
        self.assertEqual(common.thread_verdict(250, 245)[0], "holds")
        self.assertEqual(common.thread_verdict(250, 200)[0], "shortens")

    def test_tokens_per_dollar(self):
        self.assertEqual(round(common.tokens_per_dollar(56.77, 0.71), -3), 89000)

    def test_power_caps(self):
        self.assertEqual(run.cap_watts(["default", 50, "min"], 72, 40, 72), [72, 50, 40])
        self.assertEqual(run.cap_watts(["default", 50, "min"], 72, 60, 72), [72, 60])


class VllmLogs(unittest.TestCase):
    # vLLM 0.30.0 vllm/platforms/rocm.py get_attn_backend_cls, the three info lines
    def test_auto_selected(self):
        log = ("INFO 11-26 10:00:01 [rocm.py:721] Using ROCM_ATTN backend out of potential "
               "backends: ['ROCM_ATTN', 'TRITON_ATTN', 'TURBOQUANT'].\n")
        self.assertEqual(logparse.attention_backend(log)[:2],
                         ("ROCM_ATTN", "['ROCM_ATTN', 'TRITON_ATTN', 'TURBOQUANT']"))

    def test_selected_by_flag(self):
        log = "INFO [rocm.py:635] Using ROCM_AITER_FA backend (selected via --attention-backend).\n"
        self.assertEqual(logparse.attention_backend(log)[0], "ROCM_AITER_FA")

    def test_override(self):
        log = ("INFO Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. "
               "Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN'].\n")
        self.assertEqual(logparse.attention_backend(log)[0], "ROCM_ATTN")

    def test_absent(self):
        self.assertEqual(logparse.attention_backend("nothing here\n"), (None, None, None))


class ChatStream(unittest.TestCase):
    def line(self, content=None, usage=None):
        msg = {"id": "c", "object": "chat.completion.chunk", "choices": []}
        if content is not None:
            msg["choices"] = [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
        if usage:
            msg["usage"] = usage
        return b"data: " + json.dumps(msg).encode() + b"\n"

    def test_tokens_not_chunks(self):
        lines = [(0.20, self.line("a")), (0.25, self.line("bc")), (0.30, self.line("d")),
                 (0.31, self.line(usage={"prompt_tokens": 1460, "completion_tokens": 11})),
                 (0.31, b"data: [DONE]\n")]
        r = logparse.chat_sse(lines)
        self.assertEqual(r["ttft_s"], 0.2)
        self.assertAlmostEqual(r["decode_step_ms"], 10.0, places=3)   # 0.1 s over 10 steps
        self.assertEqual(r["chunks"], 3)

    def test_groq_usage_field(self):
        msg = {"choices": [], "x_groq": {"usage": {"completion_tokens": 3}}}
        lines = [(0.1, self.line("a")), (0.3, self.line("b")),
                 (0.3, b"data: " + json.dumps(msg).encode())]
        self.assertAlmostEqual(logparse.chat_sse(lines)["decode_step_ms"], 100.0, places=3)

    def test_no_usage_refused(self):
        with self.assertRaises(ValueError):
            logparse.chat_sse([(0.1, self.line("a")), (0.2, self.line("b"))])


class FailurePaths(unittest.TestCase):
    """The paths the first review found unguarded (2026-11-26)."""

    def test_failed_worker_is_missing(self):
        self.assertIsNone(run.number_or_none({"ok": False, "error": "AssertionError: no CUDA"}, "decode_step_ms"))
        self.assertIsNone(run.number_or_none(None, "decode_step_ms"))
        self.assertIsNone(run.number_or_none({"ok": True, "decode_step_ms": "n/a"}, "decode_step_ms"))
        self.assertEqual(run.number_or_none({"ok": True, "decode_step_ms": 255.1}, "decode_step_ms"), 255.1)

    def test_m01_marks_failed_hf_incomplete(self):
        import tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as d:
            raw = pathlib.Path(d)
            rows = [bench_row(common.ngl_for_cpu_layers(k), t, [int(9e9)] * 5)
                    for k in (0, 7, 14) for t in (2, 4)]
            def fake_sh(ctx, cmd, what="", log=None, **kw):
                ctx.commands.append(str(cmd))
                if "hostbw.py" in str(cmd):
                    (raw / "hostbw.json").write_text(json.dumps({"ok": True,
                        "triad": [{"threads": 2, "best_gb_per_s": 15.0}, {"threads": 4, "best_gb_per_s": 15.0}],
                        "h2d": [{"pinned": True, "median_gb_per_s": 12.0}]}))
                if "hf_offload.py" in str(cmd):
                    k = cmd[cmd.index("--cpu-layers") + 1]
                    (raw / f"hf-k{k}.json").write_text(json.dumps({"ok": False, "error": "boom"}))
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            fake_bench = types.SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
            with um.patch.object(common, "RAW", raw), um.patch.object(run.Ctx, "sh", fake_sh), \
                    um.patch.object(run, "llama_setup", lambda ctx: pathlib.Path("/x/llama-bench")), \
                    um.patch.object(run.subprocess, "run", lambda *a, **k: fake_bench):
                got = run.m01(run.Ctx(False))
        self.assertIsNone(got["hf_decode_step_ms"])
        self.assertIn("k7_t2", got["predicted_step_ms"])
        self.assertIsNotNone(got["prediction_worst_error"])
        self.assertEqual(got["hf_errors"]["k7"], "boom")
        self.assertEqual(got["thread_verdict"], "holds")

    def test_power_limits_not_supported(self):
        import unittest.mock as um
        with um.patch.object(common, "out", lambda *a, **k: "[N/A], [N/A], [N/A], [N/A]"):
            self.assertEqual(run.smi_limits(), (None, None, None, None))

    def test_limit_read_back_mismatch(self):
        import unittest.mock as um
        ok = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with um.patch.object(run.Ctx, "sh", lambda *a, **k: ok), \
                um.patch.object(common, "out", lambda *a, **k: "72.00, 72.00, 40.00, 72.00"):
            with self.assertRaises(RuntimeError):
                run.set_limit(run.Ctx(False), 50)
            run.set_limit(run.Ctx(False), 72)

    def test_reasoning_tokens_count_as_arrivals(self):
        def ln(delta, usage=None):
            m = {"choices": [{"index": 0, "delta": delta}] if delta else []}
            if usage:
                m["usage"] = usage
            return b"data: " + json.dumps(m).encode()
        r = logparse.chat_sse([(0.1, ln({"reasoning": "hm"})), (0.2, ln({"content": "a"})),
                               (0.3, ln({"content": "b"})), (0.3, ln(None, {"completion_tokens": 3}))])
        self.assertEqual(r["ttft_s"], 0.1)
        self.assertEqual(r["reasoning_chunks"], 1)

    def test_aiter_arm_isolates_attention(self):
        env = run.AMD_ARMS["aiter_fa"][1]
        for k in ("VLLM_ROCM_USE_AITER_LINEAR", "VLLM_ROCM_USE_AITER_TRITON_GEMM", "VLLM_ROCM_USE_AITER_RMSNORM"):
            self.assertEqual(env[k], "0")


class UnifiedMemory(unittest.TestCase):
    def test_kv_bytes_only_on_arm(self):
        import platform, unittest.mock as um
        with um.patch.object(platform, "machine", lambda: "aarch64"):
            self.assertEqual(run.unified_memory_flags(), ["--kv-cache-memory-bytes", str(8 * 1024 ** 3)])
        with um.patch.object(platform, "machine", lambda: "x86_64"):
            self.assertEqual(run.unified_memory_flags(), [])


class Smi(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(logparse.smi_sample("2040, 6251, 71.52, 72.00\n"),
                         {"sm_mhz": 2040.0, "mem_mhz": 6251.0, "power_w": 71.52, "limit_w": 72.0})
        self.assertIsNone(logparse.smi_sample("[N/A], 6251, 71.5, 72"))

    def test_gpu_rows(self):
        rows = common.parse_nvidia_smi_gpus("NVIDIA L4, 580.82.07, 72.00, 40.00, 72.00\n")
        self.assertEqual(rows[0]["power_min_w"], "40.00")


class HfMap(unittest.TestCase):
    def test_same_layers_as_llama(self):
        dm = hf_offload.device_map(7)
        cpu = [n for n, d in dm.items() if d == "cpu"]
        self.assertEqual(cpu, [f"model.layers.{i}" for i in range(7)])
        self.assertEqual(dm["lm_head"], 0)


class Contract(unittest.TestCase):
    def test_ids_and_machines(self):
        self.assertEqual(sorted(run.BY_ID), [f"m{i:02d}" for i in range(1, 8)])
        self.assertEqual(run.ids_for("l4"), ["m04", "m01", "m03"])
        self.assertEqual(run.ids_for("spark"), ["m02", "m07"])   # m03 only records "unsupported" on the Spark; m07 is its version
        self.assertEqual(run.dry_checks(), [])

    def test_dry_run_every_id(self):
        for mid in run.BY_ID:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run.run_one(mid, dry=True)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("would run", buf.getvalue())

    def test_cli_list(self):
        p = subprocess.run([sys.executable, str(HERE / "run.py"), "--list"], capture_output=True, text=True)
        self.assertEqual(p.stdout.split(), ["m04", "m01", "m03"])


class ClockLock(unittest.TestCase):
    def test_clock_sample_tolerates_na_power(self):
        self.assertEqual(logparse.smi_clock_sample("2418, [N/A]"), {"sm_mhz": 2418.0, "power_w": None})
        self.assertEqual(logparse.smi_clock_sample("1400, 31.5"), {"sm_mhz": 1400.0, "power_w": 31.5})
        self.assertIsNone(logparse.smi_clock_sample("[N/A], 31.5"))
        self.assertIsNone(logparse.smi_clock_sample("1400"))

    def test_lock_commands(self):
        tail = lambda m: run.clock_cmd(m)[-3:] if m else run.clock_cmd(m)[-2:]
        self.assertEqual(tail(1400), ["nvidia-smi", "-lgc", "1400,1400"])
        self.assertEqual(tail(None), ["nvidia-smi", "-rgc"])
        self.assertEqual(run.SM_LOCKS_MHZ[0], None)   # the driver's own clock is measured first


class Compare(unittest.TestCase):
    def test_book_against_itself_matches_and_a_drift_is_caught(self):
        import tempfile, shutil
        book = HERE / "results"
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(book / "m02.json", d)
            self.assertEqual(run.compare("m02", d), 0)
            data = json.loads((pathlib.Path(d) / "m02.json").read_text())
            data["fields"]["decode_step_ms"] *= 1.5
            (pathlib.Path(d) / "m02.json").write_text(json.dumps(data))
            self.assertEqual(run.compare("m02", d), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
