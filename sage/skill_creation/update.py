"""Skill updater: extract skills from trajectories and update the skill library.

Implements Trace2Skill-style skill extraction and GoS graph weight updates.
Reuses XSkill prompt templates for generation and merging.
"""

import json
import os
import re
import time
from typing import List, Dict, Optional, Any


from sage.runtime.api import call_vision_api
from sage.orchestration.protocol import SubTaskResult

# ---------------------------------------------------------------------------
# Prompt templates (aligned with XSkill's skill_prompts.py)
# ---------------------------------------------------------------------------

EXTRACT_SKILL_PROMPT = """\
You are a skilled AI agent architect. Analyze the trajectory below and extract a reusable Standard Operating Procedure (SOP).

### Guiding Principles:
1. **Learn from Success and Failure**: Compare the trajectory with the ground truth.
   - From successful patterns: Extract the effective workflows and tool sequences.
   - From failed attempts: Note what went wrong and why.
2. **Keep It General**: Use placeholders like `[TARGET]`, `[QUERY]` instead of specific values.
3. **Capture Executable Knowledge**: Extract core code logic as reusable templates.
4. **Brevity Matters**: Aim for ~600 words. Focus on what's actionable.

### Output Structure:
```
---
name: [skill_name_snake_case]
description: |
  [1-2 sentences on what this skill does and when to use it]
version: 1.0.0
domain_tags: [tag1, tag2, tag3]
tools: [code_interpreter]
triggers:
  - "trigger phrase 1"
  - "trigger phrase 2"
---

# [Skill Title]

## When to Use
- **Task patterns**: [what kinds of questions]
- **Visual signals**: [what the image might contain]

## Workflow
1. **[Phase]**: [Action and rationale]
2. ...

## Tool Templates
```python
# [Brief comment]
[code with placeholders]
```

## Watch Out For
- [Common mistake from the trajectory]
```

### Input:
<subtask_instruction>
{instruction}
</subtask_instruction>

<trajectory>
{trajectory}
</trajectory>

<ground_truth>
{ground_truth}
</ground_truth>

Output ONLY the SKILL.md content starting with `---`."""


MERGE_SKILL_PROMPT = """\
You are a knowledge architect. Merge the new skill observations into the existing skill document.

### Integration Strategy:
- **Better?** → Rewrite the existing version
- **Redundant?** → Delete it
- **Complementary?** → Merge into a more general form
- **Genuinely different?** → Add as a variant (max 4 variants)

### Quality Guidelines:
- Preserve concrete, reusable code templates
- Delete overly specific examples
- Consolidate similar trigger phrases
- Keep the frontmatter (name, description, version, domain_tags, triggers) updated
- Increment the patch version (e.g., 1.0.0 → 1.0.1)
- Target: ~800 words max

### Input:
<existing_skill>
{existing_skill}
</existing_skill>

<new_observations>
{new_observations}
</new_observations>

Output ONLY the merged SKILL.md starting with `---`. No preamble."""


class SkillUpdater:
    """Extract skills from SubAgent trajectories and update the skill library."""

    def __init__(
        self,
        skill_library_path: str,
        model: str = None,
        endpoint: str = None,
    ):
        self.skill_library_path = skill_library_path
        self.model = model or os.environ.get("REASONING_MODEL_NAME", "qwen3.5-9b")
        self.endpoint = endpoint or os.environ.get("REASONING_END_POINT", "http://localhost:8006/v1")
        # Use instruct mode for structured extraction
        self.sampling_params = {
            "temperature": 0.7,
            "top_p": 0.8,
            "max_tokens": 8192,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "top_k": 20,
                "presence_penalty": 1.5,
            },
        }

    def _call_llm(self, prompt: str) -> str:
        """Call LLM with instruct mode."""
        os.environ["REASONING_END_POINT"] = self.endpoint
        os.environ["REASONING_API_KEY"] = os.environ.get("REASONING_API_KEY", "dummy")
        messages = [{"role": "user", "content": prompt}]
        response = call_vision_api(self.model, messages, self.sampling_params)
        if response is None:
            return ""
        if isinstance(response, dict):
            return response.get("content", "")
        return str(response)

    def extract_from_trajectory(
        self,
        instruction: str,
        trajectory: List[dict],
        ground_truth: str = "",
    ) -> Optional[str]:
        """
        Extract a new skill from a SubAgent execution trajectory.

        Args:
            instruction: The subtask instruction
            trajectory: Conversation history from SubAgent
            ground_truth: Expected answer (if available)

        Returns:
            Raw SKILL.md content, or None on failure
        """
        # Format trajectory as text
        traj_text = ""
        for msg in trajectory:
            role = msg.get("role", "?")
            content = str(msg.get("content", ""))[:1500]
            traj_text += f"[{role}]: {content}\n\n"

        prompt = EXTRACT_SKILL_PROMPT.format(
            instruction=instruction,
            trajectory=traj_text,
            ground_truth=ground_truth or "[NOT PROVIDED]",
        )

        result = self._call_llm(prompt)
        if not result:
            return None

        # Clean markdown fences
        result = re.sub(r'^```(?:markdown|yaml)?\n', '', result)
        result = re.sub(r'\n```$', '', result)
        return result.strip()

    def update_skill(self, skill_name: str, new_content: str) -> bool:
        """
        Merge new skill observations into an existing skill package.

        Args:
            skill_name: Name of the skill to update
            new_content: New SKILL.md content to merge

        Returns:
            True if update succeeded
        """
        skill_dir = os.path.join(self.skill_library_path, skill_name)
        skill_path = os.path.join(skill_dir, "SKILL.md")

        if not os.path.exists(skill_path):
            # New skill — write directly
            os.makedirs(skill_dir, exist_ok=True)
            with open(skill_path, "w", encoding="utf-8") as f:
                f.write(new_content)
            print(f"  [SkillUpdater] Created new skill: {skill_name}")
            return True

        # Existing skill — merge
        with open(skill_path, "r", encoding="utf-8") as f:
            existing = f.read()

        prompt = MERGE_SKILL_PROMPT.format(
            existing_skill=existing,
            new_observations=new_content,
        )
        merged = self._call_llm(prompt)
        if not merged:
            print(f"  [SkillUpdater] Merge failed for {skill_name}")
            return False

        merged = re.sub(r'^```(?:markdown|yaml)?\n', '', merged)
        merged = re.sub(r'\n```$', '', merged)
        merged = merged.strip()

        # Save backup + write merged
        backup_path = os.path.join(skill_dir, f"SKILL_backup_{int(time.time())}.md")
        with open(backup_path, "w", encoding="utf-8") as f:
            f.write(existing)
        with open(skill_path, "w", encoding="utf-8") as f:
            f.write(merged)

        print(f"  [SkillUpdater] Updated skill: {skill_name} (backup: {os.path.basename(backup_path)})")
        return True

    def update_graph(self, co_occurring_skills: List[str]):
        """
        Update skill_graph.json edge weights based on co-occurrence.

        When skills are used together in the same sample, strengthen
        their workflow (wf) and semantic (sem) edges.
        """
        graph_path = os.path.join(self.skill_library_path, "skill_graph.json")
        if not os.path.exists(graph_path):
            return

        with open(graph_path, "r", encoding="utf-8") as f:
            graph = json.load(f)

        edges = graph.get("edges", [])
        edge_map = {}
        for i, e in enumerate(edges):
            key = (e["source"], e["target"])
            edge_map[key] = i

        # Strengthen edges between co-occurring skills
        for i, s1 in enumerate(co_occurring_skills):
            for s2 in co_occurring_skills[i + 1:]:
                for pair in [(s1, s2), (s2, s1)]:
                    if pair in edge_map:
                        idx = edge_map[pair]
                        edges[idx]["weight"] = min(1.0, edges[idx]["weight"] + 0.05)
                    else:
                        # Create new edge
                        new_edge = {
                            "source": pair[0],
                            "target": pair[1],
                            "type": "wf",
                            "weight": 0.3,
                            "description": "co-occurrence in evaluation",
                        }
                        edges.append(new_edge)
                        edge_map[pair] = len(edges) - 1

        graph["edges"] = edges
        with open(graph_path, "w", encoding="utf-8") as f:
            json.dump(graph, f, indent=2, ensure_ascii=False)

    def batch_update(self, results: List[Dict[str, Any]]):
        """
        Process a batch of evaluation results and update the skill library.

        For each successful subtask that used a skill:
        1. Extract refined skill from the trajectory
        2. Merge into the existing skill
        3. Update graph co-occurrence weights

        Args:
            results: List of sample result dicts from run.py
        """
        print(f"\n[SkillUpdater] Processing {len(results)} results for skill updates...")

        skill_observations: Dict[str, List[str]] = {}  # skill_name -> [new_contents]
        co_occurrences: List[List[str]] = []

        for result in results:
            qid = result.get("question_id", "?")
            save_dir = result.get("save_dir", "")
            if not save_dir or not os.path.isdir(save_dir):
                continue

            sample_skills = []

            # Scan subtask directories
            for entry in sorted(os.listdir(save_dir)):
                subtask_dir = os.path.join(save_dir, entry)
                if not entry.startswith("subtask_") or not os.path.isdir(subtask_dir):
                    continue

                # Load ICMT package to check if skill was used
                icmt_path = os.path.join(subtask_dir, "icmt_package.json")
                traj_path = os.path.join(subtask_dir, "trajectory.json")
                if not os.path.exists(icmt_path) or not os.path.exists(traj_path):
                    continue

                with open(icmt_path, "r") as f:
                    icmt = json.load(f)
                with open(traj_path, "r") as f:
                    trajectory = json.load(f)

                skill_used = icmt.get("skill")
                instruction = icmt.get("instruction", "")

                if not skill_used or not trajectory:
                    continue

                # Only extract from successful trajectories
                has_answer = any(
                    "<answer>" in str(msg.get("content", ""))
                    for msg in trajectory
                    if msg.get("role") == "assistant"
                )
                if not has_answer:
                    continue

                # Extract skill name from content (first line of skill)
                skill_name = self._identify_skill_name(skill_used)
                if skill_name:
                    sample_skills.append(skill_name)

                    # Extract refined skill from this trajectory
                    new_content = self.extract_from_trajectory(
                        instruction=instruction,
                        trajectory=trajectory,
                        ground_truth=result.get("ground_truth", ""),
                    )
                    if new_content:
                        skill_observations.setdefault(skill_name, []).append(new_content)
                        print(f"  [SkillUpdater] Extracted skill from {qid}/{entry} → {skill_name}")

            if len(sample_skills) > 1:
                co_occurrences.append(sample_skills)

        # Apply updates
        for skill_name, observations in skill_observations.items():
            # Merge all observations for this skill
            combined = "\n\n---\n\n".join(observations)
            self.update_skill(skill_name, combined)

        # Update graph
        for co_skills in co_occurrences:
            self.update_graph(co_skills)

        print(f"[SkillUpdater] Done. Updated {len(skill_observations)} skills, "
              f"{len(co_occurrences)} co-occurrence updates.")

    def _identify_skill_name(self, skill_content: str) -> Optional[str]:
        """Extract skill name from SKILL.md content or match to known packages."""
        # Try frontmatter name field
        m = re.search(r'^name:\s*(\S+)', skill_content, re.MULTILINE)
        if m:
            return m.group(1).strip()

        # Try matching against known skill directories
        for entry in os.listdir(self.skill_library_path):
            skill_dir = os.path.join(self.skill_library_path, entry)
            if os.path.isdir(skill_dir) and os.path.exists(os.path.join(skill_dir, "SKILL.md")):
                # Check if the content starts with this skill's content
                with open(os.path.join(skill_dir, "SKILL.md"), "r") as f:
                    existing = f.read()
                if existing[:100] in skill_content[:200]:
                    return entry

        return None
