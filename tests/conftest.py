import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Make the modules in src/ importable as plain names (import etl), the way the app runs them,
# and the repo root too, for the gold set in evals/.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT))


def pytest_configure(config):
    # LangGraph 1.3 still calls asyncio.iscoroutinefunction, which Python 3.14 marks deprecated.
    config.addinivalue_line("filterwarnings", "ignore:.*asyncio.iscoroutinefunction.*:DeprecationWarning")
