"""Compact progress report of the pipeline (run on the pod): uv run python scripts/status.py"""
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from ood_ssl import paths
from ood_ssl.experiments.config import RunConfig

ROOT = Path(__file__).resolve().parents[1]


def manifest(name):
    f = ROOT / "configs" / name
    return [RunConfig.from_dict(json.loads(l)) for l in f.read_text().splitlines() if l.strip()]


def main():
    log = paths.LOGS / "pipeline.log"
    stages = re.findall(r"^=== (\S+) (.+)$", log.read_text(), re.M) if log.exists() else []
    running = subprocess.run(["pgrep", "-f", "scripts/pipeline"], capture_output=True).returncode == 0
    print(f"pipeline: {'RUNNING' if running else 'NOT RUNNING'}; stage: "
          f"{stages[-1][1] + ' since ' + stages[-1][0][11:19] if stages else '-'}")

    res = {f.stem: json.loads(f.read_text()) for f in paths.RESULTS.glob("*.json")}
    failed = list((paths.LOGS / "failed").glob("*.txt")) if (paths.LOGS / "failed").exists() else []
    for name in ("hpsearch.jsonl", "main.jsonl", "extra_hpsearch.jsonl", "extra_main.jsonl"):
        if not (ROOT / "configs" / name).exists():
            continue
        runs = manifest(name)
        done = [r for r in runs if r.run_id in res]
        by_mode = Counter(r.mode for r in done)
        tot_mode = Counter(r.mode for r in runs)
        secs = sum(res[r.run_id].get("wall_seconds", 0) for r in done)
        print(f"{name.split('.')[0]:14s} {len(done):4d}/{len(runs)}  "
              + "  ".join(f"{m} {by_mode[m]}/{tot_mode[m]}" for m in sorted(tot_mode))
              + f"  ({secs / 3600:.1f} h of runs)")
    fail_ids = {f.stem for f in failed} - set(res)
    print(f"failed (not yet succeeded): {len(fail_ids)}" + (f"  e.g. {sorted(fail_ids)[:3]}" if fail_ids else ""))

    for ds in ("eurosat", "dermamnist_c"):
        csv = paths.LOGS / f"mae_cont__{ds}.csv"
        if csv.exists():
            last = csv.read_text().strip().splitlines()[-1]
            print(f"mae_cont {ds}: last log row {last}  ckpt={'yes' if (paths.CHECKPOINTS / f'mae_cont__{ds}.pt').exists() else 'no'}")

    # primary metric so far, main phase, mean over available seeds
    prim = {"eurosat": "f1_macro", "dermamnist_c": "bal_acc"}
    agg = defaultdict(list)
    for r in res.values():
        c = r["config"]
        if c["phase"] == "main":
            key = (c["dataset"], c["model"] + ("+reg" if c["regul"] else ""), c["mode"], c["k"])
            agg[key].append(r["metrics"][prim[c["dataset"]]])
    if agg:
        print("main results so far (primary metric, mean over seeds done):")
        for ds in ("eurosat", "dermamnist_c"):
            rows = sorted(k for k in agg if k[0] == ds)
            ks = sorted({k[3] for k in rows})
            models = sorted({(k[1], k[2]) for k in rows})
            print(f"  {ds} [{prim[ds]}]  k=" + " ".join(f"{k:>9}" for k in ks))
            for m, mode in models:
                cells = []
                for k in ks:
                    v = agg.get((ds, m, mode, k))
                    cells.append(f"{100 * sum(v) / len(v):5.1f}({len(v)})" if v else "        -")
                print(f"    {m + ' ' + mode:26s} " + " ".join(f"{c:>9}" for c in cells))
    print(time.strftime("as of %Y-%m-%d %H:%M:%S %Z"))


if __name__ == "__main__":
    main()
