"""Render the component imports and call signatures a SAGE model can use."""

import re
from functools import lru_cache
from pathlib import Path


_FUNCTION = re.compile(
    r'^def\s+(\w+)\(([^)]*)\)(?:\s*->\s*[^:]+)?:\s*\n\s*"""(.*?)"""',
    re.MULTILINE | re.DOTALL,
)
_EXPORTS = re.compile(r"^__all__\s*=\s*\[([^\]]*)\]", re.MULTILINE | re.DOTALL)


def component_files(directory):
    """Visit importable source files in the order used in model prompts."""
    root = Path(directory)
    if root.is_dir():
        for path in sorted(root.glob("*.py")):
            if path.name != "__init__.py":
                yield path


def component_menu(directories) -> str:
    """Describe the first occurrence of each module in the visible skill directories."""
    entries = {}
    for directory in directories:
        for path in component_files(directory):
            name = path.name.replace(".py", "")
            if name in entries:
                continue
            description = ""
            with path.open(encoding="utf-8") as source:
                for line in map(str.strip, source):
                    if line.startswith(('"""', "'''")):
                        description = line.strip('"').strip("'").strip()
                        break
                    if line.startswith("#"):
                        description = line.lstrip("#").strip()
                        break
            entries[name] = f"- `from components.{name} import *` — {description}"
    return "\n".join(entries.values())


@lru_cache(maxsize=256)
def component_reference(filename: str, source: str) -> tuple[str, ...]:
    """Render a card's import block from source text without importing or executing the module."""
    exports = _EXPORTS.search(source)
    functions = _FUNCTION.findall(source)
    if exports:
        allowed = set(re.findall(r"""["']([^"']+)["']""", exports[1]))
        functions = [entry for entry in functions if entry[0] in allowed]
    else:
        functions = [entry for entry in functions if not entry[0].startswith("_")]
    if not functions:
        return ()

    module = "components." + filename.replace(".py", "")
    names = ", ".join(name for name, _, _ in functions)
    lines = [f"### `{module}`", f"```python\nfrom {module} import {names}"]
    for name, params, doc in functions:
        description = doc.strip().partition("\n")[0].strip()
        lines.extend([f"\n# {name}({params.strip()})", f"# {description}"])
    lines.append("```\n")
    return tuple(lines)
