"""Command line interface. Exit 0: no errors; 1: findings; 2: invalid input."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audit import audit
from .metadata import FormatError, read_source, parse_json, MAX_TEXT


def registry(path):
    if path is None:
        return None
    with path.open("rb") as stream:
        return set(parse_json(stream.read(MAX_TEXT + 1)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="comfyflowcheck", description="Offline ComfyUI workflow preflight")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Audit a workflow JSON or PNG")
    check.add_argument("file", type=Path)
    check.add_argument("--models-dir", type=Path, help="Local ComfyUI/models folder")
    check.add_argument("--object-info", type=Path, help="Previously saved ComfyUI /object_info JSON")
    check.add_argument("--json", action="store_true", help="Emit machine-readable report")
    check.add_argument("--strict", action="store_true", help="Exit 1 on warnings as well as errors")
    extract = sub.add_parser("extract", help="Recover embedded workflow/prompt from PNG")
    extract.add_argument("file", type=Path)
    extract.add_argument("--out", type=Path, required=True, help="New or existing output directory")
    args = parser.parse_args(argv)
    try:
        graphs = read_source(args.file)
        if args.command == "extract":
            if args.file.suffix.lower() != ".png":
                raise FormatError("Extract requires a PNG file")
            args.out.mkdir(parents=True, exist_ok=True)
            targets = [(args.out / f"{args.file.stem}.{kind}.json", graph) for kind, graph in sorted(graphs.items())]
            if any(path.exists() or path.is_symlink() for path, _ in targets):
                raise FormatError("Output exists; refusing to overwrite")
            for path, graph in targets:
                with path.open("x", encoding="utf-8") as file:
                    json.dump(graph, file, ensure_ascii=False, indent=2)
                    file.write("\n")
                print(path)
            return 0
        known = registry(args.object_info)
        reports = [audit(graph, kind, args.models_dir, known) for kind, graph in graphs.items()]
        if args.json:
            print(json.dumps({"reports": reports}, ensure_ascii=True, indent=2))
        else:
            for report in reports:
                print(f"{report['format']}: {report['node_count']} nodes, {report['link_count']} links")
                for name, count in report["node_types"].items():
                    print(f"  {name!r}: {count}")
                for model in report["model_references"]:
                    print(f"  model {model['name']!r}: {model['status']}")
                for model in report["visual_model_candidates"]:
                    print(f"  visual candidate {model['name']!r} (unverified)")
                for item in report["issues"]:
                    print(f"  {item['severity'].upper()} {item['code']}: {item['message']!r}")
        return int(any(i["severity"] == "error" or args.strict for r in reports for i in r["issues"]))
    except (OSError, FormatError, UnicodeError, RecursionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
