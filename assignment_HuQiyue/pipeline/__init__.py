"""Staged execution of the financial-sentiment experiment.

This package adds *commands*, not behaviour: every stage calls into the existing
`data/`, `models/` and `reporting/` modules, so the experiment semantics are
unchanged and the verified numbers still hold.

See `pipeline/stages.py` for the input/output contract of each stage.
"""