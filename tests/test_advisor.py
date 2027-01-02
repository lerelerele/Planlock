"""Contract checks for the optional advisor, without executing an external binary."""

import contextlib
import io
import json
import subprocess
import unittest
from unittest.mock import patch

from planlock import advisor, cli

MODEL = {
    "name": "openai/gpt-oss-20b",
    "ollama_name": "gpt-oss:20b",
    "estimated_tps": 50.0,
    "estimate_confidence": "estimated",
}


class AdvisorTests(unittest.TestCase):
    def test_unrunnable_estimate_is_not_presented_as_speed(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            advisor.show_models(
                {"system": {}, "models": [dict(MODEL, estimated_tps=187.5, runnable=False)]}
            )
        self.assertNotIn("187.5", stream.getvalue())
        self.assertIn("no lo considera ejecutable", stream.getvalue())

    def invoke(self, args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            status = cli.main(args)
        return status, json.loads(stream.getvalue())

    def test_recommend_does_not_load_model(self):
        answer = {"system": {"gpus": []}, "models": [dict(MODEL)]}
        with (
            patch.object(advisor, "executable", return_value="llmfit"),
            patch.object(advisor, "call", side_effect=["llmfit 1.1.28", json.dumps(answer)]) as call,
            patch.object(advisor, "catalog", return_value={"gpt-oss:20b": "local"}),
            patch.object(cli, "reserve", side_effect=AssertionError("must not reserve")),
        ):
            status, data = self.invoke(["recommend", "--coding", "--limit", "3", "--json"])
        self.assertEqual(status, 0)
        self.assertFalse(data["verified_by_planlock"])
        self.assertEqual(data["models"][0]["planlock_local_alias"], "gpt-oss:20b")
        self.assertEqual(
            call.call_args.args[1],
            [
                "--max-context",
                "2048",
                "recommend",
                "--json",
                "--codes",
                "--runtime",
                "llamacpp",
                "--limit",
                "3",
                "--use-case",
                "coding",
            ],
        )

    def test_compare_passes_exact_catalog_ids(self):
        answer = {"system": {}, "models": []}
        with (
            patch.object(advisor, "executable", return_value="llmfit"),
            patch.object(advisor, "call", side_effect=["llmfit 1.1.28", json.dumps(answer)]) as call,
            patch.object(advisor, "catalog", return_value={}),
        ):
            status, _ = self.invoke(["compare", "A/model", "B/model", "--json"])
        self.assertEqual(status, 0)
        self.assertIn("--models=A/model,B/model", call.call_args.args[1])
        self.assertNotIn("--limit", call.call_args.args[1])

    def test_upgrade_is_separate_simulation(self):
        real = {"system": {"total_ram_gb": 32}, "models": [dict(MODEL)]}
        sim = {"system": {"total_ram_gb": 128}, "models": [dict(MODEL)]}
        with (
            patch.object(advisor, "executable", return_value="llmfit"),
            patch.object(
                advisor, "call", side_effect=["llmfit 1.1.28", json.dumps(real), json.dumps(sim)]
            ) as call,
            patch.object(advisor, "catalog", return_value={}),
        ):
            status, data = self.invoke(["upgrade", "--ram", "128", "--json"])
        self.assertEqual(status, 0)
        self.assertEqual(data["current"]["system"]["total_ram_gb"], 32)
        self.assertEqual(data["simulated"]["system"]["total_ram_gb"], 128)
        self.assertEqual(call.call_args.args[1][0], "--ram=128G")
        self.assertFalse(data["verified_by_planlock"])

    def test_missing_dependency_is_explicit(self):
        with patch.object(advisor, "executable", side_effect=FileNotFoundError("missing")):
            status, data = self.invoke(["recommend", "--json"])
        self.assertEqual(status, 1)
        self.assertIn("missing", data["error"])

    def test_bad_json_shape_is_rejected(self):
        with (
            patch.object(advisor, "executable", return_value="llmfit"),
            patch.object(advisor, "call", side_effect=["llmfit 1.1.28", '{"system":{},"models":{}}']),
        ):
            status, data = self.invoke(["recommend", "--json"])
        self.assertEqual(status, 1)
        self.assertIn("models", data["error"])

    def test_nonzero_process_exit_and_no_shell(self):
        finished = subprocess.CompletedProcess(["llmfit"], 1, stdout="", stderr="failed")
        with patch.object(advisor.subprocess, "run", return_value=finished) as run:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                advisor.call("llmfit", ["recommend", "--json"])
        self.assertEqual(run.call_args.args[0], ["llmfit", "recommend", "--json"])
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_cluster_only_calls_read_only_planner(self):
        with (
            patch.object(advisor, "executable", return_value="llmfit"),
            patch.object(advisor, "call", side_effect=['{"variants":[]}', "llmfit 1.1.28"]) as call,
        ):
            status, data = self.invoke(["cluster", "GLM-5.3", "--users", "4", "--json"])
        self.assertEqual(status, 0)
        self.assertEqual(data["mode"], "read_only_cluster_plan")
        self.assertEqual(
            call.call_args_list[0].args[1],
            ["cluster", "plan", "--context", "8192", "--json", "--users", "4", "--", "GLM-5.3"],
        )
