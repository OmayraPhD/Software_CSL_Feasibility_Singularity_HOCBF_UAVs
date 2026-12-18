"""Compare a newly executed December campaign with the frozen reference.
Usage: python verification/compare_december_rerun.py RERUN_REPO OUTPUT_DIR
The reference is the repository containing this script. No files are modified
in either campaign. PNGs are compared but are not required to be byte-identical.
Scientific output byte equality is a strict check for the pinned environment;
other platforms may produce small floating-point differences.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open(newline="") as f:
        return {r["name"]: r for r in csv.DictReader(f)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun_repo", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    ref = Path(__file__).resolve().parents[1] / "december"
    new = args.rerun_repo.resolve() / "december"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, trajectories = [], []
    for p in sorted(ref.rglob("*")):
        if p.suffix not in {".npz", ".npy", ".json", ".csv", ".png"}:
            continue
        rel = p.relative_to(ref)
        q = new / rel
        r = {"path": rel.as_posix(), "reference_sha256": sha(p),
             "rerun_sha256": sha(q) if q.is_file() else None}
        r["byte_equal"] = r["reference_sha256"] == r["rerun_sha256"]
        records.append(r)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as a, np.load(q, allow_pickle=False) as b:
                equal = set(a.files) == set(b.files) and all(
                    a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                    and np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
                d = {"case": p.stem, "campaign": rel.parts[0],
                   "samples": len(b["z"]), "agents": b["z"].shape[1],
                   "duration_s": float(b["log"][-1,0]),
                   "min_separation_m": float(b["log"][:,1].min()),
                   "arrays": len(b.files), "all_arrays_exact_equal": equal,
                   "byte_equal":r["byte_equal"]}
                trajectories.append(d)
    numeric = [r for r in records if not r["path"].endswith(".png")]
    result = {"scientific_files": len(numeric), "scientific_files_byte_equal": sum(r["byte_equal"] for r in numeric),
              "plot_files":len(records)-len(numeric),
              "plot_files_byte_equal":sum(r["byte_equal"] for r in records if r["path"].endswith(".png")),
              "trajectories":len(trajectories),
              "trajectories_all_arrays_exact_equal": sum(r["all_arrays_exact_equal"] for r in trajectories),
              "trajectory_samples":sum(r["samples"] for r in trajectories),
              "file_counts":dict(Counter(Path(r["path"]).suffix for r in records)),
              "files":records}
    (args.output_dir/"december_rerun_comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output_dir/"december_rerun_trajectories.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(trajectories[0]))
        w.writeheader(); w.writerows(trajectories)
    print({k:v for k,v in result.items() if k != "files"})
    assert len(trajectories)==29 and result["trajectory_samples"]==78029
    assert len(numeric)==58 and all(r["byte_equal"] for r in numeric)
    assert all(r["all_arrays_exact_equal"] and r["duration_s"]==10 for r in trajectories)
    print("PASS: all scientific files and trajectory arrays are identical.")
if __name__=="__main__":
    main()
