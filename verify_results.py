"""Verify immutable archived data and main reported numerical values; no integration."""
from pathlib import Path
import hashlib
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
NOV = ROOT / "november"
DEC = ROOT / "december" / "LCSS_validation_v2"
EXT = ROOT / "december" / "new"

def close(name, actual, expected, atol=1e-8):
    actual = float(actual)
    if not np.isclose(actual, expected, atol=atol, rtol=0):
        raise AssertionError(f"{name}: {actual} != {expected} (atol={atol})")
    print(f"PASS {name}: {actual:.12g}")

def record(path):
    return json.loads(path.read_text(encoding="utf-8"))

def table(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {r["name"]: r for r in csv.DictReader(file)}

def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        file = ROOT / rel
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA256 mismatch: {rel}")
    print("PASS archive SHA256 manifest")
    with np.load(NOV / "comparison_runs.npz", allow_pickle=False) as data:
        close("nominal separation", data["nom_d"].min(), 0.3001727851125345)
        close("thrust-only QP failure time", data["failure_t"], 4.53)
        close("distance at failure", data["failure_d"], 1.6725963417868863)
        close("aggregate margin at failure", data["failure_margin"], -2.8151948843535184)
        close("thrust row norm at failure", data["failure_rows"].min(), 0.49275560927065487)
        close("extended separation", data["fourth_d"].min(), 0.8215902130995989)
        close("extended aggregate margin", data["fourth_margin"], 5278.600747083745)
    for name in ("original_gp_trajectory.npz", "gp_robust_results.npz"):
        with np.load(NOV / name, allow_pickle=False) as data:
            assert len(data["t"]) == 2001
            close(f"{name} separation", data["dist"].min(), 0.8951255254851658)
            close(f"{name} margin", data["Gamma"].min(), 5528.581971995121, 1e-6)
            close(f"{name} max coverage ratio", data["coverage_ratio"].max(), 0.335460685287964)
            assert np.min(data["f"]) >= 1 and np.max(data["f"]) <= 25
            assert np.max(np.abs(data["nu"])) <= 100 + 1e-8
            assert np.max(np.abs(data["tau"])) <= 2.5 + 1e-8
    fit = record(NOV / "gp_sensitivity_results.json")["model_comparison"]
    assert len(fit) == 8
    close("minimum of sensitivity maximum ratios", min(r["max_ratio"] for r in fit), 0.20578383476035442)
    close("maximum of sensitivity maximum ratios", max(r["max_ratio"] for r in fit), 0.7754923119150057)
    close("joint conflict margin", record(NOV / "joint_conflict_results.json")["aggregate_margin"], -136.0554066919359)
    close("two-agent relaxed separation (1 ms)", record(NOV / "relaxation_results.json")["outcomes"][0]["min_distance"], 0.8623646518971994)
    assert record(NOV / "integral_gp_results.json")["windows"] == 37
    print("PASS 37 integral GP windows")
    off = table(DEC / "offline.csv")
    for run, cov in (("broad_D1", 0.8696666666666667), ("broad_D2", 0.6531111111111111), ("broad_retrained_D1", 0.9972222222222222)):
        assert int(off[run]["edge_samples"]) == 9000
        close(f"{run} coverage", off[run]["coverage"], cov)
    assert int(off["broad_D1"]["residual_bound_violations"]) == 1063
    assert int(off["broad_D1"]["envelope_violations"]) == 1173
    base = table(DEC / "closed_loop.csv")
    ext = table(EXT / "closed_loop_v3.csv")
    assert len(base) == 16 and len(ext) == 13
    for folder, rows in ((DEC, base), (EXT, ext)):
        for name, row in rows.items():
            with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
                assert len(data["z"]) == int(row["steps"])
                assert data["log"].shape[0] == len(data["z"])
                assert np.isclose(data["log"][:, 1].min(), float(row["dmin"]), atol=1e-9, rtol=0)
    for name, d in (("hetero_GP", 1.0439377350855348), ("stagger4_GP", 1.0719427321910848), ("stagger6_GP", 0.9288854131579453)):
        close(name, base[name]["dmin"], d)
        assert int(base[name]["relaxed_steps"]) == 0
    assert sum(int(x["steps"]) for x in [*base.values(), *ext.values()]) == 78029
    interior = table(EXT / "intersample.csv")
    assert len(interior) == 13
    assert sum(int(x["interior_samples"]) for x in interior.values()) == 138000
    print("PASS December campaign counts and recorded minima")
    print("All frozen-data checks passed. This is not a continuous-time safety certificate.")

if __name__ == "__main__":
    main()
