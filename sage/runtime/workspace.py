"""The Python kernel and importable skill components assigned to one evaluation worker."""

import shutil
import threading
from pathlib import Path

from sage.components import component_files
from sage.settings import runtime_setting, worker_directory


class WorkerWorkspace(threading.local):
    """Keep a kernel per thread so parallel questions can use independent image variables."""

    def __init__(self):
        self._kernel = None

    @property
    def directory(self) -> Path:
        root = Path(worker_directory())
        root.mkdir(parents=True, exist_ok=True)
        return root

    def mount(self, directories, *, replace: bool):
        """Replace A's question-specific imports or overlay B's shared component library."""
        sources = [path for path in (directories or []) if path and Path(path).is_dir()]
        if not replace and not sources:
            return

        target = self.directory / "components"
        if target.is_symlink():
            target.unlink()
        elif replace and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(exist_ok=True)

        for directory in sources:
            for source in component_files(directory):
                shutil.copy2(source, target / source.name)

        # Import statements are sorted so duplicate exported names resolve consistently.
        exports = [f"from components.{module.stem} import *  # noqa" for module in component_files(target)]
        (target / "__init__.py").write_text("\n".join(exports) + "\n", encoding="utf-8")

    def execute(self, parameters: dict, images: dict, save_dir: str):
        from sage.runtime.interpreter import CodeInterpreter

        root = str(self.directory)
        if self._kernel is None:
            self._kernel = CodeInterpreter({
                "work_dir": root,
                "output_timeout": runtime_setting("CODE_OUTPUT_TIMEOUT", "300"),
            })
        if isinstance(parameters, dict) and "code" in parameters:
            preamble = f"import sys; sys.path.insert(0, {root!r}) if {root!r} not in sys.path else None\n"
            parameters = {**parameters, "code": preamble + parameters["code"]}
        return self._kernel.call(parameters, image_map=images, save_dir=save_dir)

    def clear_outputs(self):
        """Remove per-question files while keeping the kernel's launcher and connection file."""
        if self._kernel is None:
            return
        working = Path(self._kernel.work_dir)
        try:
            files = list(working.iterdir())
        except OSError:
            return
        for path in files:
            if path.name.startswith(("kernel_connection_file_", "launch_kernel_")):
                continue
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                elif path.is_dir() and path.name != "components":
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue
