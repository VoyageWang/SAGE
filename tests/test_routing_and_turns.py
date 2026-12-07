"""Regression cases at the boundary between routing, action parsing and kernel execution."""

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sage.library import SkillLoader
from sage.orchestration.actions import planner_action, worker_action
from sage.orchestration.controller import Orchestrator
from sage.orchestration.protocol import ICMTPackage, SubTaskResult
from sage.orchestration.subagent import SubAgent
from sage.runtime.images import pil_to_base64_data_uri, process_image
from sage.runtime.workspace import WorkerWorkspace
from sage.settings import SKILL_DIRECTORY


class RoutingTests(unittest.TestCase):
    def test_prompt_and_kernel_visibility(self):
        library = SkillLoader(str(SKILL_DIRECTORY))
        single = library.select_for_question("What color is the square?")
        delegated = library.select_for_delegation({"skill": " color_identification "})
        self.assertEqual(single.name, "color_identification")
        self.assertEqual(single.content, delegated.content)
        self.assertEqual(single.prompt_dirs, single.mount_dirs)
        self.assertEqual(single.prompt_dirs, delegated.prompt_dirs)
        self.assertGreater(len(delegated.mount_dirs), len(delegated.prompt_dirs))

        for task in ({"skill": "NONE"}, {"instruction": "What color is the square?"}):
            selection = library.select_for_delegation(task)
            self.assertIsNone(selection.name)
            self.assertIsNone(selection.content)
            self.assertEqual(selection.prompt_dirs, [])
            self.assertEqual(selection.mount_dirs, delegated.mount_dirs)

    def test_graph_propagates_one_hop_from_direct_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, tags in (("a", "[red_wheel]"), ("b", "[]"), ("c", "[]")):
                (root / name).mkdir()
                (root / name / "SKILL.md").write_text(f"---\ndomain_tags: {tags}\n---\nBody\n")
            graph = {"edges": [{"source": "a", "target": "b", "weight": 1.0},
                               {"source": "b", "target": "c", "weight": 1.0}]}
            (root / "skill_graph.json").write_text(json.dumps(graph))
            self.assertEqual(SkillLoader(tmp).route("a red wheel"), [("a", 1.0)])
            routed = SkillLoader(tmp, enable_graph=True).route("a red wheel", top_k=10)
            self.assertEqual(routed, [("a", 1.0), ("b", 0.3)])

    def test_component_mounts_reset_for_each_single_agent_question(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SAGE_WORK_DIR": tmp}):
            workspace = WorkerWorkspace()
            library = SkillLoader(str(SKILL_DIRECTORY))
            workspace.mount(library.select_for_delegation({"skill": "none"}).mount_dirs, replace=False)
            target = workspace.directory / "components"
            self.assertTrue((target / "pathfinder.py").is_file())
            workspace.mount(library.select_for_question("What color is the square?").mount_dirs, replace=True)
            self.assertEqual(sorted(p.name for p in target.glob("*.py")), ["__init__.py", "color_analyzer.py"])
            workspace.mount([], replace=True)
            self.assertEqual([p.name for p in target.glob("*.py")], ["__init__.py"])


class TurnTests(unittest.TestCase):
    def test_review_attaches_the_last_evidence_image_to_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop.png"
            image = Image.new("RGB", (64, 64), "blue")
            image.save(path)
            result = SubTaskResult(2, "inspect", new_images=[
                {"image_id": "first", "path": "unavailable"}, {"image_id": "last", "path": str(path)}
            ])
            planner = Orchestrator()
            picture, report = planner._review_message(result)
            self.assertEqual(picture["image_url"]["url"], pil_to_base64_data_uri(image))
            self.assertIn("- SubTask 2: last\n", report["text"])
            self.assertIn(result.to_orchestrator_context(), report["text"])
            path.unlink()
            self.assertIn(result.to_orchestrator_context(), planner._review_message(result))

    def test_planner_rejects_a_mixed_turn_before_accepting_its_answer(self):
        action = '<tool_call>{"tool_name":"delegate_agent","arguments":{"instruction":"inspect"}}</tool_call>'
        self.assertEqual(planner_action(action, "example"), ("delegate", {"instruction": "inspect"}))
        self.assertEqual(planner_action("<answer>B</answer>", "example"), ("answer", "B"))
        kind, feedback = planner_action(action + "<answer>B</answer>", "example")
        self.assertEqual(kind, "error")
        self.assertIn("exactly one action", feedback)
        kind, feedback = planner_action("<tool_response>blue</tool_response><answer>B</answer>", "example")
        self.assertEqual(kind, "error")
        self.assertIn("provided only by the environment", feedback)

    def test_worker_strictness_and_reasoning(self):
        hidden = "<think><answer>red</answer></think>"
        self.assertEqual(worker_action(hidden + "<answer>blue</answer>"), ("answer", "blue"))
        prose = "The pixel is blue. <answer>blue</answer>"
        self.assertEqual(worker_action(prose)[0], "error")
        self.assertEqual(worker_action(prose, strict=False), ("answer", "blue"))
        for strict in (True, False):
            self.assertEqual(worker_action("<answer>a</answer><answer>b</answer>", strict=strict)[0], "error")

    def test_provider_reply_forms_preserve_trace_ids_and_reasoning(self):
        tool = '<tool_call>{"name":"code_interpreter","arguments":{"code":"print(1)"}}</tool_call>'
        answer = "<answer>final: FOUND | answer: blue | evidence: center pixel</answer>"
        package = ICMTPackage("inspect", "", "worker", "http://localhost:1/v1", max_turns=3)
        for first, call_id in ((tool, "call_0"), ({"content": tool, "reasoning_content": "inspect"}, "call_0_tc")):
            with self.subTest(call_id=call_id), tempfile.TemporaryDirectory() as tmp:
                with patch("sage.orchestration.subagent.call_vision_api", side_effect=[first, answer]), \
                     patch("sage.orchestration.subagent._workspace.execute", return_value="1"):
                    result = SubAgent(preserve_assistant_thinking=False).execute(package, tmp)
                self.assertTrue(result.success)
                saved = json.loads((Path(tmp) / "subagent_history.json").read_text())
                first_reply = next(m for m in saved if m["role"] == "assistant")
                self.assertEqual(first_reply["content"], tool)
                self.assertEqual(first_reply.get("reasoning"), "inspect" if isinstance(first, dict) else None)
                self.assertEqual(next(m["tool_call_id"] for m in saved if m["role"] == "tool"), call_id)

    def test_format_repair_cannot_claim_found_without_a_tool_observation(self):
        package = ICMTPackage("inspect", "", "worker", "http://localhost:1/v1", max_turns=2)
        native = {"content": "", "tool_calls": [{"id": "x", "type": "function"}]}
        unsupported = "<answer>final: FOUND | answer: blue | evidence: center pixel</answer>"
        with tempfile.TemporaryDirectory() as tmp, patch(
            "sage.orchestration.subagent.call_vision_api", side_effect=[native, unsupported]
        ):
            result = SubAgent().execute(package, tmp)
            self.assertFalse(result.success)
            self.assertEqual(result.evidence_status, "inconclusive")
            self.assertEqual(result.structured["final"], "UNCERTAIN")
            saved = json.loads((Path(tmp) / "subagent_history.json").read_text())
            self.assertEqual(saved[2]["tool_calls"], native["tool_calls"])
            self.assertEqual(saved[-1]["content"], f"<answer>{result.answer}</answer>")


class ImageInputTests(unittest.TestCase):
    def test_sequential_resampling_and_transparent_jpeg_background(self):
        source = Image.frombytes("L", (200, 10), bytes(range(200)) * 10)
        for method in (Image.Resampling.LANCZOS, Image.Resampling.NEAREST):
            expected = source.resize((100, 5), method).resize((561, 29), method).convert("RGB")
            image = process_image(source, max_pixels=500, min_pixels=0, use_lanczos=method == Image.Resampling.LANCZOS)
            self.assertEqual(image.size, expected.size)
            self.assertEqual(image.tobytes(), expected.tobytes())

        transparent = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
        uri = pil_to_base64_data_uri(transparent, min_pixels=0)
        _, payload = uri.split(",", 1)
        with Image.open(io.BytesIO(base64.b64decode(payload))) as jpeg:
            self.assertEqual(jpeg.getpixel((32, 32)), (255, 255, 255))
