"""Local paths and settings shared by the conference runners."""

import os
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit


SKILL_DIRECTORY = Path(__file__).resolve().parent / "skills"
AAAI27_VERIFIER_SAMPLING = {
    "temperature": 0.0,
    "max_tokens": 8192,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False},
                   "presence_penalty": 1.5, "repetition_penalty": 1.0},
}


def parse_endpoints(value: str | None) -> list[str]:
    return [url.strip() for url in (value or "").split(",") if url.strip()]


def local_endpoint(url):
    return urlsplit(url).hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def add_skill_argument(parser, mode):
    if mode in ("a1", "b1"):
        parser.set_defaults(skill_library=None)
    else:
        default = str(SKILL_DIRECTORY) if mode in ("a2", "b2") else None
        parser.add_argument("--skill-library", default=default, help="Directory containing the routing guide and skill packages")


def validate_skill_library(parser, args):
    if args.skill_library is not None and not any(Path(args.skill_library).glob("*/SKILL.md")):
        parser.error(f"no skill cards found under {args.skill_library}")


def project_root() -> Path:
    return Path(os.environ.get("SAGE_PROJECT_ROOT", Path.cwd()))


def scratch_root() -> Path:
    directory = Path(os.environ.get("SAGE_WORK_DIR", Path(tempfile.gettempdir()) / f"sage-{os.getuid()}"))
    return directory.expanduser().resolve()


def worker_directory() -> str:
    return str(scratch_root() / f"code_interpreter_{os.getpid()}_{threading.get_ident()}")


def runtime_setting(name, default):
    # Keep previously exported experiment settings usable during migration.
    return os.environ.get(f"SAGE_{name}", os.environ.get(f"XSKILL_{name}", default))


def preserve_thinking() -> bool:
    return runtime_setting("PRESERVE_ASSISTANT_THINKING", "1").strip().lower() not in {"0", "false", "no", "off"}


def configure_verifier() -> None:
    """Use the reference runner's fallbacks when a role has no explicit configuration."""
    defaults = {
        "VERIFIER_MODEL_NAME": "qwen3.5-4b",
        "VERIFIER_API_KEY": "dummy",
        "VERIFIER_END_POINT": "http://localhost:8004/v1",
        "VERIFIER_TOP_P": "0.8",
        "VERIFIER_TOP_K": "20",
        "VERIFIER_PRESENCE_PENALTY": "1.5",
        "VERIFIER_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}, "top_k": 20, "presence_penalty": 1.5}',
    }
    for name, value in defaults.items():
        if not os.environ.get(name):
            os.environ[name] = value
