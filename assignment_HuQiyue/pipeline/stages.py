"""Backwards-compatible alias for `pipeline.twitter`.

The stage functions moved here when the pipeline grew a second dataset
(`pipeline.phrasebank`). Anything that did `from pipeline.stages import ...`
keeps working; new code should import `pipeline.twitter` or
`pipeline.phrasebank` directly.

This module can be deleted once nothing imports it.
"""
from __future__ import annotations

from pipeline.twitter import (  # noqa: F401
    ALIASES,
    STAGES,
    STAGE_ORDER,
    run_all,
    stage_download,
    stage_plots,
    stage_process,
    stage_test,
    stage_train,
)

# Names used by the single-dataset version of this module.
stage_clean = stage_process

__all__ = [
    "STAGE_ORDER",
    "STAGES",
    "ALIASES",
    "run_all",
    "stage_download",
    "stage_process",
    "stage_clean",
    "stage_train",
    "stage_test",
    "stage_plots",
]