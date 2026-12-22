from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def test_demo_runs_and_follows_the_slider():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    first = int(app.metric[0].value.rstrip("%"))
    app.slider[0].set_value(70).run()
    assert not app.exception
    assert int(app.metric[0].value.rstrip("%")) > first + 15
