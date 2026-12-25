import html
import importlib.util
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "timesfm3", "serving", "static", "sample.csv")


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "partner_report", os.path.join(ROOT, "scripts", "partner_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script():
    return _load_script()


@pytest.fixture(scope="module")
def report_dir(script, tmp_path_factory, monkeypatch_module):
    monkeypatch_module.delenv("TIMESFM3_CHRONOS_MODELS", raising=False)
    out = tmp_path_factory.mktemp("partner") / "acme"
    assert script.main([SAMPLE, "--context", "96", "--horizon", "24", "--windows", "3",
                        "--out", str(out), "--prepared-for", "Acme"]) == 0
    return out


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_files_and_json_shape(report_dir):
    assert (report_dir / "report.json").is_file()
    assert (report_dir / "report.html").is_file()
    r = json.loads((report_dir / "report.json").read_text())
    for key in ("report_version", "generated_at", "timesfm3_version", "prepared_for", "data",
                "settings", "method", "models", "backtest", "headline"):
        assert key in r
    assert r["data"]["num_series"] == 7
    assert r["data"]["files"][0]["file"] == "sample.csv"  # basename, never a full path
    bt = r["backtest"]
    assert bt["reference"] == "last-value" and bt["metric"] == "mae"
    assert bt["context"] == 96 and bt["horizon"] == 24 and bt["windows_per_series"] == 3
    names = {s["model"] for s in bt["scores"]}
    assert {"last-value", "ewma", "drift"} <= names
    assert names == {m["name"] for m in r["models"]}
    for s in bt["scores"]:
        for key in ("model", "mean_loss", "ratio", "ci_low", "ci_high", "p_adjusted",
                    "win_rate", "n", "n_effective", "verdict"):
            assert key in s
        assert s["n"] == 7 * 3
        assert s["verdict"] in {"better", "worse", "no difference", "reference"}
    assert r["method"]["ci"] == "cluster_bootstrap_by_series"


def test_html_is_self_contained(report_dir):
    page = (report_dir / "report.html").read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page.lower()
    assert not re.search(r"""(src|href)\s*=""", page, re.I)
    assert "@import" not in page and "url(" not in page
    assert "http" not in page.lower()
    assert "prefers-color-scheme" in page and "<svg" in page
    assert "Acme" in page


def test_headline_matches_verdicts(report_dir):
    r = json.loads((report_dir / "report.json").read_text())
    head, scores = r["headline"], r["backtest"]["scores"]
    better = [s["model"] for s in scores if s["verdict"] == "better"]
    worse = [s["model"] for s in scores if s["verdict"] == "worse"]
    assert head["significantly_better"] == better
    assert head["significantly_worse"] == worse
    if better:
        assert head["kind"] == "better" and head["model"] == better[0]
        assert head["text"].startswith(f"On your data, {better[0]} ")
        assert "significant after Holm correction" in head["text"]
        ratio = next(s["ratio"] for s in scores if s["model"] == better[0])
        assert f"{(1 - ratio) * 100:.1f}%" in head["text"]
    else:
        assert head["kind"] == "none" and head["model"] is None
        assert "no model is significantly better than last-value" in head["text"]
    for m in worse:
        assert m in head["text"]
    page = (report_dir / "report.html").read_text()
    assert html.escape(head["text"], quote=True) in page


def test_headline_when_nothing_wins(script):
    bt = {"reference": "last-value", "scores": [
        {"model": "a", "ratio": 0.95, "p_adjusted": 0.4, "verdict": "no difference"},
        {"model": "last-value", "ratio": 1.0, "p_adjusted": None, "verdict": "reference"},
        {"model": "b", "ratio": 1.2, "p_adjusted": 0.01, "verdict": "worse"},
    ]}
    h = script.headline(bt)
    assert h["kind"] == "none"
    assert h["text"].startswith("On your data, no model is significantly better than last-value")
    assert "a (5.0% below last-value)" in h["text"] and "worse than last-value: b" in h["text"]


def test_refuses_to_overwrite(script, report_dir, capsys):
    assert script.main([SAMPLE, "--context", "96", "--horizon", "24", "--windows", "3",
                        "--out", str(report_dir)]) == 1
    assert "already holds a report" in capsys.readouterr().err
