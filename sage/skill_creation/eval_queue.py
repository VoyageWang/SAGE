"""Write reproducible eval queues for skill creator candidates."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path


def _split_items(value: str) -> list[str]:
    return [item for item in value.replace(",", " ").split() if item]


def _q(value: str) -> str:
    return shlex.quote(str(value))


def write_eval_queue(
    output: str | Path,
    skill_library: str | Path,
    tag: str,
    benches: str = "vstar",
    runs: int = 1,
    workers: int = 12,
    endpoints: str = "http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1",
    verifier_endpoints: str = "http://localhost:8004/v1",
    verifier_model: str = "qwen3.5-4b",
    max_samples: str | None = None,
) -> dict:
    """Write a serial shell queue for candidate skill-library evaluation.

    The script intentionally delegates to the canonical orchestrator runner so
    official sampling params and runtime protocol stay unchanged.
    """

    bench_list = _split_items(benches)
    if not bench_list:
        raise ValueError("benches must include at least one benchmark")
    runs = max(1, int(runs))
    workers = max(1, int(workers))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"cd {_q(Path.cwd())}",
        "",
        f"TAG={_q(tag)}",
        'ROOT="output/${TAG}"',
        "mkdir -p \"${ROOT}\" logs",
        "",
        "run_one() {",
        "  local run_id=\"$1\"",
        "  local bench=\"$2\"",
        '  local out="${ROOT}/run${run_id}_${bench}_b2"',
        '  local log="logs/${TAG}_run${run_id}_${bench}_b2.log"',
        "",
        '  echo "===== $(date -Is) run${run_id} ${bench} candidate b2 start ====="',
        f"  {_q(sys.executable)} -m sage b2 \\",
        "    --bench \"${bench}\" \\",
        f"    --skill-library {_q(skill_library)} \\",
        f"    --num-workers {workers} \\",
        "    --output-dir \"${out}\" \\",
    ]
    if max_samples and max_samples != "all":
        lines.append(f"    --max-samples {_q(max_samples)} \\")
    lines.extend([
        f"    --orchestrator-endpoints {_q(endpoints)} \\",
        f"    --subagent-endpoints {_q(endpoints)} \\",
        f"    --verifier-endpoints {_q(verifier_endpoints)} \\",
        f"    --verifier-model {_q(verifier_model)} --skip-completed 2>&1 | tee \"$log\"",
        '  echo "===== $(date -Is) run${run_id} ${bench} candidate b2 done ====="',
        "}",
        "",
    ])

    script = "\n".join(lines)
    for run_id in range(1, runs + 1):
        for bench in bench_list:
            script += f"run_one {run_id} {_q(bench)}\n"
    output.write_text(script.rstrip() + "\n")
    output.chmod(0o755)

    return {
        "queue": str(output),
        "skill_library": str(skill_library),
        "tag": tag,
        "benches": bench_list,
        "runs": runs,
        "workers": workers,
    }
