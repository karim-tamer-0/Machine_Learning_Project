"""Entry point of the project app: a home page where the user chooses the task.

Run from the repo root:   streamlit run app/home.py
(or:                      python main.py app)
"""
import sys
from pathlib import Path

# Streamlit runs this file from the app/ folder; adding the repo folder (one level up) to the
# import path lets `from src...` work.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.app.common import set_page_config_once  # noqa: E402
from src.app.home_page import build_navigation  # noqa: E402

# The first Streamlit command of the run; the task pages reuse this configuration.
set_page_config_once(page_title="Hotel booking ML", page_icon=":hotel:", layout="wide")
# Register the home and task pages, then hand navigation to Streamlit. The `_PAGES` mapping
# built here is also what lets each task's back link return to the home page.
build_navigation().run()
