"""Command line: build the sample PDFs, ingest, ask, evaluate."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SAMPLES_DIR = Path("data/samples")


def _pipeline(args: argparse.Namespace):
    from .pipeline import Pipeline

    if getattr(args, "llm", None):
        os.environ["MMRAG_LLM"] = args.llm
    if getattr(args, "embedder", None):
        os.environ["MMRAG_EMBEDDER"] = args.embedder
    return Pipeline(index_dir=args.index)


def _print_report(report) -> None:
    cost = "unknown" if report.cost_per_page is None else f"${report.cost_per_page:.4f}"
    print(
        f"{report.source}: {report.pages} pages ({len(report.scanned_pages)} scanned) -> "
        f"{report.texts} passages, {report.tables} tables, {report.figures} figures | "
        f"parse {report.parse_seconds_per_page:.2f}s/page, describe {report.describe_seconds:.1f}s, "
        f"cost/page {cost}"
    )
    for warning in report.warnings:
        print(f"  warning: {warning}")


def cmd_make_samples(args: argparse.Namespace) -> int:
    from .samples import build_samples

    truth = build_samples(args.out)
    print(f"Wrote {', '.join(truth['files'])} and ground_truth.json to {args.out}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    print(f"describer: {pipeline.describer.name} | ocr: {getattr(pipeline.ocr, 'name', 'none')} | "
          f"embedder: {pipeline.index.embedder.name}")
    for path in args.pdfs:
        _print_report(pipeline.ingest(path))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    mode = "text_only" if args.text_only else "multimodal"
    answer = pipeline.ask(args.question, k=args.k, mode=mode)
    print(f"\n{answer.text}\n")
    if answer.value:
        print(f"value: {answer.value}")
    print(f"answerer: {answer.answerer} | mode: {mode} | {answer.seconds:.1f}s")
    for warning in answer.warnings:
        print(f"note: {warning}")
    print("\nsources used:")
    for element in answer.sources or [hit.element for hit in answer.hits[:3]]:
        original = element.csv or element.image or "(text)"
        print(f"  - {element.label}  [{element.kind}]  {original}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate
    from .samples import build_samples

    truth = build_samples(args.samples)
    pipeline = _pipeline(args)
    for name in truth["files"]:
        _print_report(pipeline.ingest(Path(args.samples) / name))
    results = evaluate.run(pipeline, k=args.k, truth=truth)
    paths = evaluate.save(results, pipeline, args.out)
    print()
    print(evaluate.render_report(results).split("## Per question")[0])
    print("Saved: " + ", ".join(str(p) for p in paths.values()))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    pipeline = _pipeline(args)
    print(json.dumps({"counts": pipeline.index.counts(), "documents": pipeline.index.documents}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mmrag", description=__doc__)
    parser.add_argument("--index", default=os.environ.get("MMRAG_INDEX", ".mmrag"), help="index directory")
    parser.add_argument("--llm", choices=["auto", "claude", "gemini", "offline"], help="vision/answer model")
    parser.add_argument("--embedder", choices=["auto", "minilm", "hashing"])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-samples", help="generate the synthetic test PDFs")
    p.add_argument("--out", default=str(SAMPLES_DIR))
    p.set_defaults(func=cmd_make_samples)

    p = sub.add_parser("ingest", help="parse and index PDFs")
    p.add_argument("pdfs", nargs="+")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=6)
    p.add_argument("--text-only", action="store_true", help="use the plain text-only baseline")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run the 20-question evaluation against the baseline")
    p.add_argument("--samples", default=str(SAMPLES_DIR))
    p.add_argument("--out", default="eval_results")
    p.add_argument("-k", type=int, default=6)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("stats", help="show what is in the index")
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
