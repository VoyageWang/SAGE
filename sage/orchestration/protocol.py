"""ICMTS data structures and communication protocol between Orchestrator and SubAgent."""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class ImageEntry:
    """A single image tracked by the registry."""
    image_id: str
    path: str
    source: str          # "original_input" | "generated_by_skill" | "generated_by_tool"
    description: str

    def to_dict(self) -> dict:
        return {"image_id": self.image_id, "path": self.path,
                "source": self.source, "description": self.description}


class ImageRegistry:
    """Tracks all images (original + intermediate) across the orchestrator pipeline."""

    def __init__(self):
        self._entries: List[ImageEntry] = []
        self._counter = 0

    def register(self, path: str, source: str, description: str) -> str:
        image_id = f"image_{self._counter}"
        self._entries.append(ImageEntry(image_id=image_id, path=path,
                                        source=source, description=description))
        self._counter += 1
        return image_id

    def get(self, image_id: str) -> Optional[ImageEntry]:
        for e in self._entries:
            if e.image_id == image_id:
                return e
        return None

    def to_list(self) -> list:
        return [e.to_dict() for e in self._entries]

    def __len__(self):
        return len(self._entries)


@dataclass
class ICMTPackage:
    """Instruction-Context-Model-Tools package sent from Orchestrator to SubAgent."""
    instruction: str
    context: str
    model: str
    endpoint: str
    tools: List[str] = field(default_factory=lambda: ["code_interpreter"])
    images: Dict[str, Any] = field(default_factory=dict)          # name -> PIL.Image
    image_api_content: list = field(default_factory=list)          # base64 API format
    skill: Optional[str] = None
    skill_component_dirs: List[str] = field(default_factory=list)       # ALL dirs (for disk mount)
    prompt_component_dirs: List[str] = field(default_factory=list)      # matched skill only (for prompt injection)
    max_turns: int = 15
    max_context_tokens: Optional[int] = None
    sampling_params: dict = field(default_factory=lambda: {
        "temperature": 0.6, "top_p": 0.95, "max_tokens": 8192,
    })
    model_alias: Optional[str] = None
    model_cost: float = 1.0


@dataclass
class SubTaskResult:
    """Result returned from SubAgent to Orchestrator."""
    task_id: int
    instruction: str
    answer: Optional[str] = None
    summary: str = ""
    success: bool = False  # SubAgent produced a usable answer candidate; not correctness.
    error: Optional[str] = None
    execution_success: bool = False
    # Neutral output status. The Orchestrator decides whether this observation
    # is sufficient for the final answer.
    evidence_status: str = "failed"  # completed | inconclusive | no_answer | failed | format_error
    status_reason: str = ""
    images_produced: Dict[str, Any] = field(default_factory=dict)  # downstream evidence images (default: final image only)
    turns_used: int = 0
    conversation_history: list = field(default_factory=list)
    # ICMTS schema fields
    new_images: List[dict] = field(default_factory=list)    # [{"image_id": "image_2", "path": "...", "description": "..."}]
    structured: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    skill_used: Optional[str] = None
    requested_model: Optional[str] = None
    resolved_model: Optional[str] = None
    endpoint: Optional[str] = None
    model_cost: float = 1.0

    def to_orchestrator_context(self) -> str:
        """Format result as concise, reviewable context for the orchestrator."""
        status = (self.evidence_status or ("completed" if self.success else "failed")).upper()
        lines = [f"[SubTask {self.task_id}] {status}"]
        if status == "COMPLETED":
            lines.append("Interpretation: candidate observation from SubAgent; not verified evidence.")
        if self.status_reason:
            lines.append(f"Status reason: {self.status_reason}")
        if self.instruction:
            lines.append(f"Task: {self.instruction}")

        if self.structured:
            final = self.structured.get("final")
            answer = self.structured.get("answer")
            evidence = self.structured.get("evidence")
            locations = self.structured.get("locations")
            if final and str(final).strip().upper() in {"FOUND", "NOT_FOUND", "UNCERTAIN"}:
                lines.append(f"SubAgent final status: {final}")
                if answer:
                    lines.append(f"Answer: {answer}")
            else:
                final = final or answer
                if final:
                    lines.append(f"Final: {final}")
                elif answer:
                    lines.append(f"Answer: {answer}")
            if evidence:
                lines.append(f"Evidence: {evidence}")
            if locations:
                lines.append(f"Locations: {locations}")

        if self.answer and not self.structured:
            lines.append(f"Answer: {self.answer}")
        elif self.summary and not self.answer:
            lines.append(f"Result: {self.summary}")
        if self.new_images:
            image_desc = ", ".join(img.get("image_id", "image") for img in self.new_images)
            lines.append(f"Evidence images: {image_desc}")
        if self.error:
            lines.append(f"Error: {self.error}")
        return "\n".join(lines)

    def to_training_format(self, call_id: str) -> str:
        """Generate new ICMTS schema <tool_response> for training data."""
        output = {
            "call_id": call_id,
            "tool_name": "delegate_agent",
            "status": self.evidence_status or ("completed" if self.success else "failed"),
            "success": self.success,
            "execution_success": self.execution_success,
            "output_status": self.evidence_status,
            "evidence_status": self.evidence_status,
            "status_reason": self.status_reason,
            "output": {
                "text": self.summary or self.answer or "",
                "new_images": self.new_images,
                "structured": self.structured or ({"answer": self.answer} if self.answer else {}),
            },
            "error": self.error,
        }
        img_tags = "".join(f"<image={img['image_id']}>" for img in self.new_images)
        return f"{img_tags}<tool_response>{json.dumps(output, ensure_ascii=False)}</tool_response>"

    def to_metadata(self) -> Dict[str, Any]:
        """Return runtime/debug metadata that must not be injected into model-visible history."""
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "skill_used": self.skill_used,
            "requested_model": self.requested_model,
            "resolved_model": self.resolved_model,
            "endpoint": self.endpoint,
            "model_cost": self.model_cost,
            "turns_used": self.turns_used,
            "success": self.success,
            "execution_success": self.execution_success,
            "evidence_status": self.evidence_status,
            "status_reason": self.status_reason,
            "new_images": self.new_images,
            "error": self.error,
        }
