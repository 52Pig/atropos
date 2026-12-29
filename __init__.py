"""Compatibility loader for imports from the historical project location.

The installable package lives under ``src/backtest``. Extending this package's
search path keeps ``import atropos`` working when the project parent is on
``sys.path`` (as in the existing Windows scheduled tasks).
"""

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parent / "src"
_BACKTEST_PACKAGE = _SOURCE_ROOT / "backtest"
sys.path.insert(0, str(_SOURCE_ROOT))
if "__path__" in globals():
    __path__.insert(0, str(_BACKTEST_PACKAGE))
    _BACKTEST_INIT = _BACKTEST_PACKAGE / "__init__.py"
    exec(
        compile(_BACKTEST_INIT.read_text(encoding="utf-8"), str(_BACKTEST_INIT), "exec"), globals()
    )
