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
