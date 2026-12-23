"""everyrule: backtest every entry and exit threshold in one pass over the data."""
from .api import Surface, best, luck, one, overfit, sweep

__version__ = "0.1.0"
__all__ = ["sweep", "best", "luck", "overfit", "one", "Surface"]
