# Run in Colab. Builds a clean GitHub-ready folder from Drive. Copies only; never deletes or modifies sources.
import json, shutil, zipfile
from pathlib import Path

PROJECT = Path("/content/drive/MyDrive/hybrid_activation_experiments")
REPO = Path("/content/hybrid-activation-mnist")
OUT = REPO / "results"
DRY_RUN = True   # first run: report only. Set to False to copy and zip.

RUN_FILES = ["history.csv", "summary.json", "diagnostics_initial.json",
             "diagnostics_selected.json", "selected_model.pt",
             "learning_curves.png", "learning_curves.pdf"]
TEST_FILES = ["mnist_test_results.csv", "mnist_test_summary.csv", "mnist_test_manifest.json"]
CONFIG_FILES = ["protocol_config.json", "environment.json", "setup_manifest.json"]

report, plan = [], []

def first(name, under=PROJECT):
    hits = [p for p in under.rglob(name) if OUT not in p.parents]
    return sorted(hits, key=lambda p: len(p.parts))[0] if hits else None

def add(src, dst_rel):
    plan.append((src, OUT / dst_rel))

runs_dir = next((p for p in PROJECT.rglob("experiment_runs") if p.is_dir()), None)
run_folders = sorted(d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("MNIST_")) if runs_dir else []
report.append(f"run folders found: {len(run_folders)} (expected 45 for all methods x 5 seeds)")
for d in run_folders:
    for f in RUN_FILES:
        if (d / f).is_file():
            add(d / f, Path("experiment_runs") / d.name / f)
        elif f in ("history.csv", "summary.json", "diagnostics_selected.json", "selected_model.pt"):
            report.append(f"MISSING {d.name}/{f}")

for d in sorted(p for p in PROJECT.rglob("MNIST_test_*") if p.is_dir()):
    for f in TEST_FILES:
        if (d / f).is_file():
            add(d / f, Path("test_evaluation") / d.name / f)
for f in CONFIG_FILES:
    p = first(f)
    report.append(f"config {f}: {p if p else 'NOT FOUND'}")
    if p: add(p, Path("config") / f)
p = first("MNIST_indices.pt")
report.append(f"splits: {p if p else 'NOT FOUND'}")
if p: add(p, Path("splits/MNIST_indices.pt"))

for p in sorted(PROJECT.rglob("mnist_*.csv")):
    if "test_evaluation" in p.parts or p.name == "mnist_test_results.csv" or OUT in p.parents or "MNIST_test_" in str(p):
        continue
    add(p, Path("summaries") / p.name)

total = sum(s.stat().st_size for s, _ in plan)
report.append(f"files to copy: {len(plan)}  total size: {total/1e6:.1f} MB")
print("\n".join(report))
print("\nSummary files collected under results/summaries/:")
for s, d in plan:
    if d.parts[-2] == "summaries":
        print("  ", d.name, "<-", s)

if DRY_RUN:
    print("\nDRY RUN only. Review the report, then set DRY_RUN = False and rerun.")
else:
    if OUT.exists():
        shutil.rmtree(OUT)
    for s, d in plan:
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    archive = Path("/content/hybrid-activation-mnist_results.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(REPO.parent))
    print("zip:", archive, f"{archive.stat().st_size/1e6:.1f} MB")
    try:
        from google.colab import files
        files.download(str(archive))
    except Exception as e:
        print("download manually:", archive)
