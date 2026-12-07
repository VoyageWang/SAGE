"""Command-line entry point for the AAAI conference implementation."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="sage-vision", description="SAGE visual reasoning")
    parser.add_argument("command", choices=("a1", "a2", "b1", "b2", "direct", "skills"),
                        help="A = single agent, B = delegation, 2 = enable skills")
    if not argv:
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    options = argv[1:]
    if command == "skills":
        from sage.skill_creation.cli import main as run
        return run(options)
    if command == "direct":
        from sage.baselines.direct import main as run
        return run(options)

    if command in ("a1", "a2"):
        from sage.baselines.single import main as run
    else:
        from sage.orchestration.run import main as run
    from sage.runtime.interpreter import shutdown_all_kernels
    try:
        return run(options, mode=command)
    finally:
        shutdown_all_kernels()


if __name__ == "__main__":
    main()
