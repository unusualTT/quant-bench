import csv
import json
from pathlib import Path

import pytest

from quantbench.cli import main
from quantbench.harness import load_config, run_experiment, validate_results, write_results

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "smoke.yaml"


@pytest.fixture(scope="module")
def results():
    return run_experiment(load_config(SMOKE), log=lambda *_: None)


def test_results_schema(results, tmp_path):
    validate_results(results)
    assert len(results["latency"]) == 3 * 2 * 1
    assert {"cpu_model", "numpy", "blas", "git_commit"} <= set(results["meta"])
    path = write_results(results, tmp_path)
    validate_results(json.loads(path.read_text()))
    assert (tmp_path / "latest.json").exists()
    rows = list(csv.DictReader(open(str(path).replace(".json", "-latency.csv"))))
    assert len(rows) == 6 and float(rows[0]["decode_ms_p50"]) > 0


def test_validate_rejects_bad(results):
    with pytest.raises(ValueError):
        validate_results({k: v for k, v in results.items() if k != "latency"})


def test_cli_run_report_roofline(tmp_path, capsys):
    assert main(["run", str(SMOKE), "--out", str(tmp_path / "res")]) == 0
    assert main(["report", str(tmp_path / "res" / "latest.json"), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "report.md").read_text().startswith("# quant-bench report")
    assert (tmp_path / "latency.png").stat().st_size > 0
    png = tmp_path / "roof.png"
    assert main(["roofline", "--model", str(ROOT / "configs/models/7b-like.yaml"),
                 "--hw", str(ROOT / "configs/hw/datacenter-gpu.yaml"), "--plot", str(png)]) == 0
    out = capsys.readouterr().out
    assert "memory" in out and png.exists()
