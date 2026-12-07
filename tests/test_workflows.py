"""Exercise the conference CLI with deterministic replies and a real image kernel."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
EXAMPLES = PROJECT / "examples"
REFERENCE_REVISION = "092461ef085b39c4fe788183eac5e7487995fb2f"
SCRIPTS = {
    "a1": "experiments/single_agent/run_single_agent.py",
    "a2": "experiments/single_agent/run_single_agent.py",
    "b1": "experiments/orchestrator/run.py",
    "b2": "experiments/orchestrator/run.py",
    "direct": "experiments/orchestrator/run_zeroshot.py",
}


def model_reply(model, turn, mode):
    if model in ("judge", "qwen3.5-27b"):
        return "Score: 1"
    if model == "planner" and turn == 1:
        arguments = {"instruction": "Identify the color of the center square."}
        if mode == "b2":
            arguments["skill"] = "color_identification"
        action = {"call_id": "call_001", "tool_name": "delegate_agent", "arguments": arguments}
        return f"<tool_call>{json.dumps(action)}</tool_call>"
    if model in ("single", "worker") and turn == 1:
        code = "print('measured_width', original_image.width, 'center', original_image.getpixel((32, 24)))"
        if mode in ("a2", "b2"):
            code += ("\nfrom components.color_analyzer import analyze_dominant_color"
                     "\nprint('skill_color', analyze_dominant_color(original_image.crop((16, 8, 48, 40)))[0])")
        action = {"name": "code_interpreter", "arguments": {"code": code}}
        return f"<tool_call>{json.dumps(action)}</tool_call>"
    if model == "worker":
        return "<answer>final: FOUND | answer: blue | evidence: The center pixel is blue.</answer>"
    return "<answer>blue</answer>"


class ModelEndpoint(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls = self.server.calls
        calls.append(payload)
        model = payload["model"]
        turn = sum(call["model"] == model for call in calls)
        reply = model_reply(model, turn, self.server.mode)
        response = {"id": "example", "created": 1, "object": "chat.completion", "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": reply}}]}
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def archive_reference(checkout, destination):
    paths = ["eval", "experiments/orchestrator", "experiments/single_agent"]
    archive = destination / "source.tar"
    subprocess.run(["git", "-C", checkout, "archive", "-o", str(archive), REFERENCE_REVISION, *paths],
                   check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", destination], check=True)


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class EvaluationWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.reference = None
        if checkout := os.environ.get("SAGE_REFERENCE_TREE"):
            cls.reference = cls.root / "reference"
            cls.reference.mkdir()
            archive_reference(checkout, cls.reference)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), ModelEndpoint)
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.shutdown)

    def exercise(self, mode, reference=False, profile=None):
        self.server.mode = mode
        self.server.calls = []
        endpoint = f"http://127.0.0.1:{self.server.server_port}/v1"
        output = self.root / ("before" if reference else "after") / mode
        arguments = ["--input-file", str(EXAMPLES / "questions.jsonl"), "--image-folder", str(EXAMPLES),
                     "--output-dir", str(output), "--num-workers", "1"]
        if mode.startswith("b"):
            arguments += ["--orchestrator-model", "planner", "--orchestrator-endpoint", endpoint,
                          "--subagent-model", "worker", "--subagent-endpoint", endpoint]
            if profile:
                arguments += ["--profile", profile]
        else:
            arguments += ["--model", "direct" if mode == "direct" else "single", "--endpoint", endpoint]
        if reference:
            command = [sys.executable, SCRIPTS[mode]]
            if mode in ("a2", "b2"):
                arguments += ["--skill-library", str(self.reference / "experiments/orchestrator/skills")]
        else:
            command = [sys.executable, "-m", "sage", mode]
        # Isolate role endpoints, model aliases and proxy settings from local experiments.
        env = {k: v for k, v in os.environ.items()
               if not k.lower().endswith("_proxy")
               and not k.startswith(("SAGE_", "XSKILL_", "REASONING_", "VERIFIER_", "SUBAGENT_", "ORCHESTRATOR_", "PYTHONPATH"))}
        env.update({"NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1",
                    "PYTHONDONTWRITEBYTECODE": "1", "REASONING_API_KEY": "dummy", "VERIFIER_API_KEY": "dummy",
                    "VERIFIER_END_POINT": endpoint, "VERIFIER_MODEL_NAME": "judge", "XSKILL_API_MAX_RETRIES": "1",
                    "SAGE_WORK_DIR": str(self.root / "work"), "MPLCONFIGDIR": str(self.root / "mpl")})
        process = subprocess.run(command + arguments, cwd=self.reference if reference else PROJECT,
                                 env=env, capture_output=True, text=True, timeout=100)
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout[-3000:])
        result_file = output / "square/final_result.json"
        self.assertTrue(result_file.is_file(), process.stdout[-3000:] + process.stderr[-1000:])
        return json.loads(result_file.read_text()), self.server.calls

    def check_mode(self, mode):
        result, calls = self.exercise(mode)
        self.assertEqual(result["final_answer"], "blue")
        self.assertEqual(result["accuracy_score"], 1)
        roles = [call["model"] for call in calls]
        if mode == "direct":
            expected = ["direct", "judge"]
        elif mode.startswith("a"):
            expected = ["single", "single", "judge"]
            self.assertEqual(result["num_code_executions"], 1)
            self.assertEqual(result["matched_skill"], "color_identification" if mode == "a2" else None)
        else:
            expected = ["planner", "worker", "worker", "planner", "judge"]
            self.assertEqual(result["num_subtasks"], 1)
            self.assertEqual(result["subtask_execution_success_rate"], 1)
        self.assertEqual(roles, expected)
        if mode != "direct":
            tool_reply = json.dumps(calls[expected.index("worker" if mode.startswith("b") else "single") + 1]["messages"][-1])
            self.assertIn("measured_width 64 center (0, 0, 255)", tool_reply)
            if mode.endswith("2"):
                self.assertIn("skill_color blue", tool_reply)
        if self.reference:
            prior_result, prior_calls = self.exercise(mode, reference=True)
            self.assertEqual(result, prior_result)
            self.assertEqual(roles, [call["model"] for call in prior_calls])
            for i, (current, prior) in enumerate(zip(calls, prior_calls)):
                self.assertEqual(fingerprint(current), fingerprint(prior), f"{mode} request {i + 1} ({roles[i]})")

    def test_direct(self):
        self.check_mode("direct")

    def test_single_agent(self):
        self.check_mode("a1")

    def test_single_agent_with_skills(self):
        self.check_mode("a2")

    def test_delegation(self):
        self.check_mode("b1")

    def test_delegation_with_skills(self):
        self.check_mode("b2")

    def test_paper_decoding(self):
        result, calls = self.exercise("b2", profile="aaai27")
        self.assertEqual(result["accuracy_score"], 1)
        for call in calls[:-1]:
            self.assertEqual((call["temperature"], call["top_p"], call["top_k"], call["presence_penalty"]),
                             (0.6, 0.95, 20, 0.0))
            self.assertTrue(call["chat_template_kwargs"]["enable_thinking"])
        judge = calls[-1]
        self.assertEqual((judge["model"], judge["temperature"], judge["presence_penalty"]),
                         ("qwen3.5-27b", 0.0, 1.5))
        self.assertFalse(judge["chat_template_kwargs"]["enable_thinking"])
