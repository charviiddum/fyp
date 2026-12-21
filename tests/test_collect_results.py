import json
from pathlib import Path

from scripts.collect_results import collect


def _w(p: Path, text: str = "{}") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_copies_summaries_and_skips_inputs(tmp_path):
    data = tmp_path / "data"
    _w(data / "erb_e2e" / "e2e_summary.json", '{"a": 1}')
    _w(data / "erb_xs" / "gnn_results.json")
    _w(data / "erb" / "subset_docs.jsonl", "x\n")
    _w(data / "erb" / "subset_plan.json")
    _w(data / "erb_eval" / "records.csv", "x" * 2048)
    _w(data / "erb_xs" / "feats.npy", "x")
    out = tmp_path / "results" / "2026-12-21"
    m = collect(data, out, repo=tmp_path, max_bytes=1024)
    copied = {c["file"] for c in m["copied"]}
    assert copied == {"erb_e2e/e2e_summary.json", "erb_xs/gnn_results.json"}
    assert {s["file"] for s in m["skipped"]} == {"erb/subset_plan.json", "erb_eval/records.csv"}
    assert (out / "outputs" / "erb_e2e" / "e2e_summary.json").read_text() == '{"a": 1}'
    man = json.loads((out / "MANIFEST.json").read_text())
    assert man["copied"][0]["sha256"] and "commit" in man["code"]


def test_only_and_dry_run_and_history(tmp_path):
    data = tmp_path / "data"
    _w(data / "erb_e2e" / "e2e_summary.json")
    _w(data / "wixqa_eval" / "summary.json")
    out = tmp_path / "r"
    m = collect(data, out, repo=tmp_path, max_bytes=1 << 20, only=["wixqa_eval"], dry_run=True)
    assert [c["file"] for c in m["copied"]] == ["wixqa_eval/summary.json"] and not out.exists()
    collect(data, out, repo=tmp_path, max_bytes=1 << 20, only=["erb_e2e"])
    collect(data, out, repo=tmp_path, max_bytes=1 << 20, only=["wixqa_eval"])
    man = json.loads((out / "MANIFEST.json").read_text())
    assert len(man["earlier"]) == 1 and man["earlier"][0]["copied"][0]["file"] == "erb_e2e/e2e_summary.json"
