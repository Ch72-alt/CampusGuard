from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_unified_streamlit_app_starts():
    app = AppTest.from_file("app.py").run(timeout=30)
    assert len(app.exception) == 0
    assert len(app.radio) >= 1


def test_experiment_ablation_page_renders():
    app = AppTest.from_file("app.py").run(timeout=30)
    app.radio[0].set_value("实验结果与消融分析").run(timeout=30)
    assert len(app.exception) == 0
    assert len(app.tabs) == 5
