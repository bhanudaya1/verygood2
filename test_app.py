"""Smoke test: every page and main control renders without errors. Run: python test_app.py"""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=60).run()
pages = app.sidebar.radio[0].options
for page in pages:
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, (page, app.exception)
    assert not app.error, (page, app.error)
    print("ok:", page)

app.sidebar.radio[0].set_value("Forecast replay").run()
assert [m.value for m in app.metric][2:] == ["hidden", "hidden"]
app.toggle[0].set_value(True).run()
assert not app.exception and "hidden" not in [m.value for m in app.metric]
app.slider[0].set_value(0).run()
assert not app.exception
app.slider[0].set_value(app.slider[0].max).run()
assert not app.exception

app.sidebar.radio[0].set_value("Autoscaling").run()
next(r for r in app.radio if r.label == "Compare using").set_value("The same violation rate").run()
assert not app.exception
violations = {m.value for m in app.metric if m.label == "Violations"}
assert len(violations) == 1, f"matched mode must give every policy the same rate: {violations}"
print("all app checks passed")
