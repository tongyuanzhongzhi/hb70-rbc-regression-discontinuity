"""Honest intervals and untimed-note bounds for the Zigong replication.

The cutoff stays 7.0 g/dL. Untimed notes are not given a clock time. Each note stays
on the admission that contains it. One calculation counts an untimed note as an
in-window start only below 7.0 g/dL. The other counts it only at or above 7.0 g/dL.
This script does not rewrite results.json or zigong_rd.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import analysis
import posthoc

ROOT = Path(__file__).resolve().parent
RAW = Path(analysis.data_dir("ZIGONG_DIR")) / "DataTables" / "dtNursingChart.csv"
OUT = ROOT / "output"
LOCKED_ITT = -0.017722070335625117
M_READ = 1.0
SEEDS = {
    "untimed_as_in_window_below_6h": 20261302,
    "untimed_as_in_window_above_6h": 20261303,
    "untimed_as_in_window_below_24h": 20261304,
    "untimed_as_in_window_above_24h": 20261305,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def untimed_ids() -> set[str]:
    con = duckdb.connect()
    frame = con.execute(
        f"""
        SELECT DISTINCT INP_NO AS inp_no
        FROM read_csv('{RAW}', header=true, encoding='utf-8', sample_size=-1,
                      nullstr='NA', ignore_errors=true,
                      types={{'INP_NO': 'VARCHAR', 'ChartTime': 'VARCHAR', 'NURSING_DESC': 'VARCHAR'}})
        WHERE NURSING_DESC LIKE '%输入%'
          AND NURSING_DESC LIKE '%悬浮红细胞%'
          AND try_cast(ChartTime AS DOUBLE) IS NULL
        """
    ).fetchdf()
    con.close()
    return set(frame["inp_no"].astype(str))


def honest_row(point: float, se: float, abs_sum: float) -> dict:
    rows = posthoc.honest_block(
        point,
        se,
        abs_sum,
        [(M_READ, "second derivative at most 1 per (g/dL)^2, the bound read for MIMIC-IV")],
    )
    if len(rows) != 1:
        raise SystemExit("honest interval did not return the M=1 row")
    return rows[0]


def strip_ratio(fit: dict) -> dict:
    kept = dict(fit)
    kept["late"] = None
    kept["late_ci"] = [None, None]
    return kept


def main() -> None:
    stored = json.loads((OUT / "zigong_rd.json").read_text())
    cohort = pd.read_csv(OUT / "zigong_cohort.csv")
    cohort["inp_no"] = cohort["inp_no"].astype(str)
    eligible = cohort[cohort["rbc_prior_6h"] != 1].copy()
    band = eligible[np.abs(eligible["hb_gdl"] - 7.0) <= 0.5 + 1e-9].copy()
    r = band["hb_gdl"].to_numpy(float) - 7.0
    factors = posthoc.curvature_factors(r, analysis.H_PRIMARY)
    primary = stored["hospital_mortality_6h"]
    day = stored["hospital_mortality_24h"]
    if primary["n"] != day["n"]:
        raise SystemExit("6-hour and 24-hour samples differ")
    honest = {
        "abs_sum_of_r2_intercepts": factors["abs_sum"],
        "support_below": factors["support_below"],
        "support_above": factors["support_above"],
        "n_positive_weight_below": factors["n_below"],
        "n_positive_weight_above": factors["n_above"],
        "hospital_mortality": honest_row(primary["itt"], primary["itt_se_hc1"], factors["abs_sum"]),
        "red_cell_start_6h": honest_row(primary["first_stage"], primary["first_stage_se_hc1"], factors["abs_sum"]),
        "red_cell_start_24h": honest_row(day["first_stage"], day["first_stage_se_hc1"], factors["abs_sum"]),
    }
    log(
        f"honest M=1 mortality {honest['hospital_mortality']['ci']} "
        f"tx6 {honest['red_cell_start_6h']['ci']} tx24 {honest['red_cell_start_24h']['ci']}"
    )

    missing = untimed_ids()
    flag = band["inp_no"].isin(missing).to_numpy()
    below = band["hb_gdl"].to_numpy(float) < 7.0
    y = band["dead_hosp"].to_numpy(float)
    counts = {
        "bandwidth_admissions_with_untimed_note": int(flag.sum()),
        "below_7": int((flag & below).sum()),
        "at_or_above_7": int((flag & ~below).sum()),
        "below_and_not_already_treated_6h": int((flag & below & (band["tx_6h"].to_numpy() == 0)).sum()),
        "above_and_not_already_treated_6h": int((flag & ~below & (band["tx_6h"].to_numpy() == 0)).sum()),
        "below_and_not_already_treated_24h": int((flag & below & (band["tx_24h"].to_numpy() == 0)).sum()),
        "above_and_not_already_treated_24h": int((flag & ~below & (band["tx_24h"].to_numpy() == 0)).sum()),
    }
    log(f"untimed in bandwidth {counts}")

    fits = {}
    for window, column in (("6h", "tx_6h"), ("24h", "tx_24h")):
        base = band[column].to_numpy(float)
        for side in ("below", "above"):
            treated = base.copy()
            if side == "below":
                treated[flag & below] = 1.0
            else:
                treated[flag & ~below] = 1.0
            key = f"untimed_as_in_window_{side}_{window}"
            fit = analysis.summarize(
                key, y, treated, r, analysis.H_PRIMARY, n_boot=analysis.N_BOOT, seed=SEEDS[key]
            )
            if abs(fit["itt"] - primary["itt"]) > 1e-12:
                raise SystemExit("mortality jump changed when only the treatment indicator changed")
            fits[key] = strip_ratio(fit)
            fits[key]["events_in_bandwidth_rows"] = int(treated.sum())

    payload = {
        "label": "Zigong honest interval and untimed-note bounds; not a new primary estimate",
        "prespecified": False,
        "cutoff_moved": False,
        "pooled": False,
        "ratio_reported": False,
        "clock_times_in_the_note_were_not_used": True,
        "hemoglobin_was_not_reassigned": True,
        "honest_interval": honest,
        "untimed_counts": counts,
        "assignments": fits,
        "seeds": SEEDS,
    }

    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            if not np.isfinite(obj):
                return None
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    (OUT / "zigong_bounds.json").write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2) + "\n")
    locked = json.loads((OUT / "results.json").read_text())
    if locked["primary_6h"]["itt"] != LOCKED_ITT:
        raise SystemExit("results.json was modified")
    again = json.loads((OUT / "zigong_rd.json").read_text())
    if again["hospital_mortality_6h"]["first_stage"] != primary["first_stage"]:
        raise SystemExit("zigong_rd.json was modified")
    log("zigong_bounds.json written")


if __name__ == "__main__":
    main()
