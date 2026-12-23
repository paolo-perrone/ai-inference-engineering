#!/usr/bin/env python3
"""Tests for chapter 8's measurement code. No GPU, no engine, no network.

Log lines are each engine's own format strings, read at the pinned version, filled with
obviously synthetic values. They test the parsing, never a result. A small local HTTP
server stands in for each engine's streaming endpoint.

  python3 test_run.py
"""
import contextlib
import http.server
import io
import json
import pathlib
import sys
import tempfile
import threading
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import engines as E  # noqa: E402
import radix  # noqa: E402
import run  # noqa: E402
import session as S  # noqa: E402
import prompts  # noqa: E402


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
        because agent B's arrival evicts A's whole prompt node and the opening is an inner
        node B's own path still holds."""
        rows = radix.session(chunk=10**6, out=io.StringIO())
        self.assertEqual(rows[3][3], S.OPENING)

    def test_demo_runs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            radix.demo()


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


class Commands(unittest.TestCase):
    def configs(self):
        a = run.parser().parse_args(["m01"])
        return a, [E.Config("x", suffix=True, offload_gib=14, pool_tokens=1000, lora={"a": "/a"},
                            attention_backend="CUSTOM", sleep_mode=True, profile_dir="/t",
                            gpu_fraction=0.2, tokenizer="rust")]

    def test_every_flag_is_one_the_engine_has(self):
        a, cs = self.configs()
        for name, ad in run.adapters(a).items():
            for c in cs:
                argv, _ = ad.command(c, 8000)
                flags = {x for x in argv if isinstance(x, str) and x.startswith("--")}
                self.assertLessEqual(flags, ad.FLAGS, name)

    def test_pinned_pool_in_bytes(self):
        argv, _ = E.Vllm().command(E.Config("x", pool_tokens=206_704), 8000)
        self.assertIn(str(206_704 * 57_344), argv)

    def test_yarn_copy(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = pathlib.Path(d, "src"), pathlib.Path(d, "dst")
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"max_position_embeddings": 32768}))
            (src / "model.safetensors").write_text("x")
            run.write_yarn_copy(src, dst)
            cfg = json.loads((dst / "config.json").read_text())
            self.assertEqual(cfg["rope_scaling"]["factor"], 4.0)
            self.assertTrue((dst / "model.safetensors").is_symlink())

    def test_cpu_list_keeps_siblings(self):
        self.assertEqual(E.cpu_list(4, ["0,6", "1,7", "2,8"]), "0,1,6,7")
        self.assertIsNone(E.cpu_list(8, ["0", "1"]))

    def test_dry_run_every_subcommand(self):
        for i in run.ORDER + ["prepare"]:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run.main([i, "--dry-run"])
            self.assertTrue(out.getvalue().strip(), i)

    def test_fit_recovers_its_coefficients(self):
        pts = [(n, d, 0.2 * n / 1000 + 0.004 * ((d + n) ** 2 - d ** 2) / 1e6)
               for n, d in ((128_050, 0), (232, 128_048), (48_000, 80_000), (126_000, 2_048))]
        f = run.fit_prefill(pts)
        self.assertAlmostEqual(f["linear_s_per_1k"], 0.2, places=3)

    def test_summary_of_passes(self):
        p = [[{"turn": t, "prompt_tokens": 100, "cached_tokens": c, "ttft_s": 1.0}
              for t, c in (("A1", 0), ("A2", 50))] for _ in range(5)]
        s = run.summarize_session(p)
        self.assertEqual((s["hit_rate"], s["total_wait_s"]), (0.25, 2.0))


class Streams(unittest.TestCase):
    """The 2 streaming readers against a local server that speaks each engine's format."""

    @classmethod
    def setUpClass(cls):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                if self.path == "/generate":
                    for k in (1, 2, 3):
                        msg = {"text": "x" * k, "meta_info": {"completion_tokens": k,
                               "prompt_tokens": 42, "cached_tokens": 16}}
                        self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                else:
                    for k in range(3):
                        msg = {"choices": [{"text": "ab"[k % 2]}]}
                        self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                    usage = {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 3,
                             "prompt_tokens_details": {"cached_tokens": 32}}}
                    self.wfile.write(b"data: " + json.dumps(usage).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_openai(self):
        r = E.Vllm().request(self.url, [1, 2], E.Config("x"))
        self.assertEqual((r["cached_tokens"], r["prompt_tokens"], r["text"]), (32, 42, "aba"))

    def test_sglang(self):
        r = E.Sglang().request(self.url, [1, 2], E.Config("x", engine="sglang"))
        self.assertEqual((r["cached_tokens"], r["completion_tokens"], r["text"]), (16, 3, "xxx"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
