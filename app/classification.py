"""Classification page (Member A, T13).

Run from the repo root:   streamlit run app/classification.py
"""
import sys
from pathlib import Path

# Streamlit runs this file from the app/ folder; adding the repo folder (one level up) to the
# import path lets `from src...` work.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.classification_page import render  # noqa: E402

render()
