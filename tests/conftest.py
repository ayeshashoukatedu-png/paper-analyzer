"""Test setup.

PyMuPDF (fitz) is only needed to open PDFs. The unit tests here exercise pure-Python
logic on synthetic data, so a stub module is injected when fitz is not installed.
Tests that need real PDFs, models or the Streamlit UI are NOT covered by this suite.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import fitz  # noqa: F401
except ImportError:
    sys.modules["fitz"] = types.ModuleType("fitz")
