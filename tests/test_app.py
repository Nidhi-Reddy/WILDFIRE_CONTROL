"""Headless dashboard smoke test: the app runs end to end with no exception."""
from streamlit.testing.v1 import AppTest


def test_dashboard_runs():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
