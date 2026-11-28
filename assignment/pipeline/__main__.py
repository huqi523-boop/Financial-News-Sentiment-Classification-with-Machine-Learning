"""Two-level command line: one pipeline per dataset.

    python -m pipeline twitter    download|process|train|test|plots|all
    python -m pipeline phrasebank download|process|train|test|plots|all

Each dataset owns its own module, its own stages, its own artifacts:

    twitter     data/processed/twitter_*.csv          outputs/models/            outputs/reports/
    phrasebank  data/processed/phrasebank_<tier>.csv  outputs/dataset_comparison/<tier>/models/

`clean` is still accepted as an alias for `process`.

A single argument (e.g. `python -m pipeline train`) is interpreted as the twitter
pipeline, so the earlier command lines keep working.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python pipeline\__main__.py` in addition to `python -m pipeline`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import phrasebank, twitter  # noqa: E402
from pipeline.paths import ARTIFACT_DIR, OUTPUT_DIR  # noqa: E402

PIPELINES = {"twitter": twitter, "phrasebank": phrasebank}


def ensure_dirs() -> None:
    """Create the two output roots.

    `Path.write_text()`, `DataFrame.to_csv()` and `joblib.dump()` do not create
    parent directories; each stage creates its own subtree, but the roots are
    made once here so no stage depends on another having run first.
    """
    for directory in (OUTPUT_DIR, ARTIFACT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline",
        description="Run one stage of one dataset's pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m pipeline twitter train\n"
            "  python -m pipeline twitter test\n"
            "  python -m pipeline phrasebank train\n"
            "  python -m pipeline phrasebank all\n"
            "\n"
            "stage order: download -> process -> train -> test -> plots\n"
            "alias: clean = process; a single argument means the twitter pipeline"
        ),
    )
    parser.add_argument(
        "parts",
        nargs="+",
        metavar="DATASET [STAGE]",
        help=f"dataset ({' | '.join(PIPELINES)}) and stage, or just a stage for twitter",
    )
    args = parser.parse_args(argv)

    parts = args.parts
    if len(parts) == 1:
        dataset, stage = "twitter", parts[0]
    elif len(parts) == 2:
        dataset, stage = parts
    else:
        parser.error(f"expected DATASET [STAGE], got {len(parts)} arguments")

    if dataset not in PIPELINES:
        parser.error(f"unknown dataset {dataset!r}; choose from {', '.join(PIPELINES)}")

    module = PIPELINES[dataset]
    resolved = module.ALIASES.get(stage, stage)
    if resolved != stage:
        print(f"note: `{stage}` is an alias for `{resolved}`")

    if resolved != "all" and resolved not in module.STAGES:
        parser.error(
            f"unknown stage {stage!r} for {dataset}; "
            f"choose from {', '.join(module.STAGE_ORDER)}, all"
        )

    ensure_dirs()
    if resolved == "all":
        module.run_all()
    else:
        module.STAGES[resolved]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())