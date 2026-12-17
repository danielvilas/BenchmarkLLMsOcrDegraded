"""Step 1: raw/dataset -> data/datasets/{detection,classification}/dataset.parquet"""
from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.datasets import (
    build_task_datasets,
    find_dataset_file,
    normalise_dataset,
    read_table,
    sanity_report,
)


def main() -> None:
    cfg = load_config()
    src = find_dataset_file(project_path(cfg["paths"]["raw_dataset"]), cfg["dataset"]["file"])
    raw = read_table(src)
    print(f"Loaded {src.name}: {len(raw)} rows, columns={list(raw.columns)}")

    df = normalise_dataset(raw, cfg["dataset"])
    tasks = build_task_datasets(df)

    out_root = project_path(cfg["paths"]["task_datasets"])
    for task in ("detection", "classification"):
        frame = getattr(tasks, task)
        path = out_root / task / "dataset.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        print(f"{task}: {len(frame)} rows -> {path}")

    labels = tasks.classification["labels"].explode().value_counts()
    print(f"\nDetection positive rate: {tasks.detection['has_event'].mean():.3f}")
    print(f"Classification: {labels.size} distinct labels, "
          f"mean {tasks.classification['labels'].str.len().mean():.2f} labels/text")
    print(labels.to_string())
    for w in sanity_report(df, tasks):
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
