import pandas as pd

from benchmark_analysis.io.ciena import check_run_folders, run_folder_name


def test_run_folder_name():
    assert run_folder_name("bestf1", "summary-expert") == "bestf1-summary-expert"


def test_check_run_folders(tmp_path):
    for name in ("m1-a", "m1-b", "m2-a", "m2-b"):
        (tmp_path / "detect" / name).mkdir(parents=True)
    (tmp_path / "detect" / "m1-a" / "summary.csv").write_text("")
    for name in ("m1-a", "m1-b", "m2-a", "stray"):
        (tmp_path / "classify" / name).mkdir(parents=True)
    (tmp_path / "classify" / "note.txt").write_text("")  # files at task level are ignored

    result = check_run_folders(tmp_path, {"detection": "detect", "classification": "classify"},
                               ["m1", "m2"], ["a", "b"])
    det = result[result["task"] == "detection"]
    assert det["status"].eq("ok").all() and len(det) == 4
    assert det.set_index("folder").loc["detect/m1-a", "files"] == 1
    cls = result[result["task"] == "classification"].set_index("folder")
    assert cls.loc["classify/m2-b", "status"] == "missing"
    assert cls.loc["classify/stray", ["status", "model"]].tolist() == ["unexpected", ""]
    assert (cls["status"] == "ok").sum() == 3


def test_check_run_folders_missing_task(tmp_path):
    result = check_run_folders(tmp_path, {"detection": "detect"}, ["m"], ["a"])
    assert result[["folder", "status"]].values.tolist() == [["detect/m-a", "missing"]]


def write_run(run_dir, rows, errors=None, excluded=()):
    import json
    run_dir.mkdir(parents=True)
    lines = ["article_filename,article_date,article_url,article_headline,article_extracted_data"]
    lines += [f'./data/x/json/{pid}.json,2000-01-01,u,h,"{out}"' for pid, out in rows]
    (run_dir / "summary.csv").write_text("\n".join(lines) + "\n")
    parsing = {"total": len(errors or {}), "extraction": {"total": 0, "parsing_errors": {}},
               "response_parsing": {"total": len(errors or {}),
                                    "parsing_errors": {f"./data/x/json/{k}.json": {"exception": v}
                                                       for k, v in (errors or {}).items()}}}
    (run_dir / "parsing_errors.json").write_text(json.dumps(parsing))
    (run_dir / "excluded_problematic_articles.csv").write_text(
        "filename,reason\n" + "".join(f"./data/x/json/{k}.json,{r}\n" for k, r in excluded))
    return run_dir


def test_read_run(tmp_path):
    from benchmark_analysis.io.ciena import read_run
    run = write_run(tmp_path / "m-a", [("a", "{'drought': True}"), ("b", "{'drought': None}")],
                    errors={"b": "Invalid json output"}, excluded=[("c", "too long")])
    out = read_run(run).set_index("file_name")
    assert out.index.tolist() == ["a", "b", "c"]
    assert out.loc["a", "raw_output"] == "{'drought': True}" and pd.isna(out.loc["a", "ciena_error"])
    assert out.loc["b", "ciena_error"] == "response_parsing: Invalid json output"
    assert pd.isna(out.loc["c", "raw_output"]) and out.loc["c", "excluded_reason"] == "too long"


def test_read_run_duplicate_page(tmp_path):
    import pytest
    from benchmark_analysis.io.ciena import read_run
    run = write_run(tmp_path / "m-a", [("a", "{'drought': True}"), ("a", "{'drought': False}")])
    with pytest.raises(ValueError):
        read_run(run)
