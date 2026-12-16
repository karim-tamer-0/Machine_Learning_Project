"""Classification page (Member A, T13).

Run from the repo root:   streamlit run app/classification.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work

from src.app.classification_page import render  # noqa: E402

render()
