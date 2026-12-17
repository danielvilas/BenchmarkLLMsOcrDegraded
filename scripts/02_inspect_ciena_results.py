"""Step 2: inventory of raw/ciena_results and JSON schema of each file type."""
from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import inventory, schema_examples


def main() -> None:
    cfg = load_config()
    base = project_path(cfg["paths"]["ciena_results"])
    inv = inventory(base)

    for title, schema in schema_examples(base, inv).items():
        print(f"\n=== {title} ===\n{schema}")

    out = project_path(cfg["paths"]["tables"]) / "ciena_inventory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out, index=False)
    print(f"\n{inv['folder'].nunique()} folders, {len(inv)} JSON files -> {out}")
    if len(inv):
        print(inv.groupby("folder")["file"].apply(list).to_string())


if __name__ == "__main__":
    main()
