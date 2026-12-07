"""Question manifests shared by the single-agent and delegation runners."""

import json
from pathlib import Path


BENCHMARKS = {
    "vstar": "vstar_bench",
    "hr4k": "HR-Bench-4K",
    "hr8k": "HR-Bench-8K",
    "zoombench": "ZoomBench",
    "visualprobe_easy": "VisualProbe_Easy",
    "visualprobe_medium": "VisualProbe_Medium",
    "visualprobe_hard": "VisualProbe_Hard",
    "mvtoolbench": "MVToolBench",
    "chartqapro": "ChartQAPro",
    "tirbench": "TIR-Bench",
    "embspatial": "EmbSpatial-Bench",
}


def add_dataset_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-file", help="Question manifest in JSON or JSONL format")
    source.add_argument("--bench", choices=BENCHMARKS, help="Read <image-folder>/<benchmark>/val.json")
    parser.add_argument("--image-folder", default="benchmark", help="Root for image paths in the manifest")


def resolve_dataset(args):
    args.image_folder = str(Path(args.image_folder).expanduser().resolve())
    if args.bench:
        args.input_file = str(Path(args.image_folder) / BENCHMARKS[args.bench] / "val.json")


def load_dataset(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)
