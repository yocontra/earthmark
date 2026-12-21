"""Shared pytest setup."""

import os

# Typer forces rich terminal output (ANSI styles) when GITHUB_ACTIONS,
# FORCE_COLOR or PY_COLORS is set, and it reads that once at import. Tests
# that assert on CLI help text then see escape codes in CI. Turn the terminal
# off before any test module imports typer.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"
