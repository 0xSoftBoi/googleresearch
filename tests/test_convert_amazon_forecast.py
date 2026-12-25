"""scripts/convert_amazon_forecast.py: Forecast long CSV -> timesfm3 wide CSV."""

import csv
import importlib.util
import io
import math
import os

import pytest

from timesfm3.cli import main as cli_main
from timesfm3.tabular import parse_series_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "examples", "amazon_forecast_sample.csv")

_spec = importlib.util.spec_from_file_location(
    "convert_amazon_forecast", os.path.join(ROOT, "scripts", "convert_amazon_forecast.py")
)
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)


def _rows(text):
    return list(csv.reader(io.StringIO(text)))


def test_headerless_custom_domain_pivot():
    text = (
        "b,2024-01-02,5\n"
        "a,2024-01-01,1\n"
        "a,2024-01-02,2\n"
        "b,2024-01-01,4\n"
        "a,2024-01-03,3\n"
    )
    header, rows, notes = conv.convert(_rows(text))
    assert header == ["timestamp", "a", "b"]
    assert rows == [["2024-01-01", "1", "4"], ["2024-01-02", "2", "5"], ["2024-01-03", "3", ""]]
    assert "2 series x 3 timestamps (1 empty cells)" in notes[0]


def test_header_row_with_extra_dimension_and_named_target():
    # The RETAIL-domain example from the Forecast docs: timestamp, item_id, store, demand.
    text = (
        "timestamp,item_id,store,demand\n"
        "2019-01-01,socks,NYC,25\n"
        "2019-01-01,socks,SFO,45\n"
        "2019-01-02,socks,NYC,30\n"
        "2019-01-02,socks,SFO,\n"
    )
    header, rows, _ = conv.convert(_rows(text), target="demand")
    assert header == ["timestamp", "socks/NYC", "socks/SFO"]
    assert rows == [["2019-01-01", "25", "45"], ["2019-01-02", "30", ""]]


def test_explicit_schema_order_without_header():
    text = "2019-01-01 10:00:00,x,1.5\n2019-01-01 11:00:00,x,2.25\n"
    header, rows, _ = conv.convert(_rows(text), schema=["timestamp", "item_id", "target_value"])
    assert header == ["timestamp", "x"]
    assert rows == [["2019-01-01 10:00:00", "1.5"], ["2019-01-01 11:00:00", "2.25"]]


def test_duplicates_rejected_unless_combined():
    text = "a,2024-01-01,1\na,2024-01-01,2\na,2024-01-02,3\n"
    with pytest.raises(ValueError, match="more than once"):
        conv.convert(_rows(text))
    _, rows, notes = conv.convert(_rows(text), duplicates="sum")
    assert rows[0] == ["2024-01-01", "3"]
    _, rows, _ = conv.convert(_rows(text), duplicates="mean")
    assert rows[0] == ["2024-01-01", "1.5"]
    assert "combined 1 duplicates" in notes[0]


def test_gap_warning_and_fill():
    text = "a,2024-01-01,1\na,2024-01-02,2\na,2024-01-04,4\na,2024-01-05,5\n"
    _, rows, notes = conv.convert(_rows(text))
    assert len(rows) == 4 and any("--fill-gaps" in n for n in notes)
    _, rows, notes = conv.convert(_rows(text), fill_gaps=True)
    assert [r[0] for r in rows] == [f"2024-01-0{d}" for d in range(1, 6)]
    assert rows[2] == ["2024-01-03", ""]
    assert any("inserted 1 empty rows" in n for n in notes)


def test_monthly_spacing_is_regular():
    text = "a,2024-01-01,1\na,2024-02-01,2\na,2024-03-01,3\na,2024-04-01,4\n"
    _, rows, notes = conv.convert(_rows(text))
    assert len(rows) == 4 and len(notes) == 1


def test_bad_input_reports_line():
    with pytest.raises(ValueError, match="line 2"):
        conv.convert(_rows("a,2024-01-01,1\na,2024-01-02,lots\n"))
    with pytest.raises(ValueError, match="not found"):
        conv.convert(_rows("a,2024-01-01,1\n"), target="demand")


def test_sample_converts_and_backtests(tmp_path, capsys):
    out = tmp_path / "wide.csv"
    assert conv.main([SAMPLE, "-o", str(out)]) == 0
    table = parse_series_csv(out.read_text())
    assert table.names == ["sku_1001", "sku_1002", "sku_1003", "sku_1004"]
    assert table.values.shape == (4, 182)
    # sku_1003 starts nine days late and sku_1002 is missing one day.
    assert sum(math.isnan(v) for v in table.values.ravel()) == 10
    capsys.readouterr()
    assert cli_main(["backtest", str(out), "--context", "64", "--horizon", "14",
                     "--no-bundled", "--models", "ewma,ar4"]) == 0
    report = capsys.readouterr().out
    assert "4 series, 8 non-overlapping windows/series" in report
    assert "reference" in report
