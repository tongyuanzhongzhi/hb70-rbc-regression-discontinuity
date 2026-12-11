#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-hoc subgroups and later outcomes in the eICU replication.

Runs only after eicu_rd.py has written eicu_rd.json. Does not pool with
MIMIC-IV, does not write results.json, and does not refit the MIMIC
primary bootstrap. A ratio is stored only for hospital mortality, and
only when the same F and bootstrap rule as the MIMIC lock is met.

These splits were specified after the MIMIC primary result. They are not
a preregistration, and the eICU definitions are not the MIMIC definitions.
"""

from __future__ import annotations

import json
import time
from math import erfc
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

import analysis

EICU = Path(analysis.data_dir("EICU_DIR"))
OUT = analysis.OUT
FIG = analysis.FIG
H = analysis.H_PRIMARY
N_BOOT = analysis.N_BOOT
SEED0 = 20261270
SURGICAL_UNITS = ("SICU", "CSICU", "CTICU")
PRESSOR_KEYS = (
    "norepinephrine",
    "levophed",
    "epinephrine",
    "adrenalin",
    "vasopressin",
    "dopamine",
    "phenylephrine",
    "neo-synephrine",
    "neosynephrine",
)


def log(msg: str) -> None:
    analysis.log(msg)


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def wait_for_primary() -> None:
    cohort = OUT / "eicu_cohort.csv"
    result = OUT / "eicu_rd.json"
    treat = EICU / "treatment.csv.gz"
    side = EICU / "treatment.csv.gz.aria2"
    while True:
        ready = (
            cohort.exists()
            and result.exists()
            and treat.exists()
            and treat.stat().st_size > 0
            and not side.exists()
        )
        if ready:
            size = treat.stat().st_size
            time.sleep(5)
            if treat.stat().st_size == size and not side.exists():
                log("eICU primary outputs and treatment file are ready")
                return
        log("waiting for eicu_rd.json, eicu_cohort.csv, and a closed treatment.csv.gz")
        time.sleep(30)


def _record(name: str, res: dict, y_label: str, mask_n: int, ratio_ok: bool) -> dict:
    report = bool(ratio_ok and res["interpret_late"])
    return {
        "name": name,
        "outcome": y_label,
        "n_rows": int(mask_n),
        "n": res["n"],
        "n_boot_kept": res["n_boot_kept"],
        "itt": res["itt"],
        "itt_se_hc1": res["itt_se_hc1"],
        "itt_ci": res["itt_ci"],
        "first_stage": res["first_stage"],
        "first_stage_se_hc1": res["first_stage_se_hc1"],
        "first_stage_ci": res["first_stage_ci"],
        "f_stat": res["f_stat"],
        "boot_share_first_stage_nonpositive": res["boot_share_first_stage_nonpositive"],
        "rule_met": bool(res["interpret_late"]),
        "interpret_late": report,
        "late": res["late"] if report else None,
        "late_ci": res["late_ci"] if report else [None, None],
    }


def _fit(name: str, y, d, r, mask, seed: int, y_label: str, ratio_ok: bool) -> dict:
    mask = np.asarray(mask, dtype=bool) & np.isfinite(y)
    res = analysis.summarize(name, y[mask], d[mask], r[mask], H, n_boot=N_BOOT, seed=seed)
    packed = _record(name, res, y_label, int(mask.sum()), ratio_ok)
    below = r[mask] < 0
    packed["n_below_including_zero_weight"] = int(below.sum())
    packed["n_above_including_zero_weight"] = int((~below).sum())
    return packed


def _indicator_jump(name: str, y, r) -> dict:
    est, se, n = analysis._jump(y, r, H)
    z = est / se if se and np.isfinite(se) and se > 0 else np.nan
    p = float(erfc(abs(z) / np.sqrt(2.0))) if np.isfinite(z) else None
    return {
        "name": name,
        "jump": None if not np.isfinite(est) else float(est),
        "se_hc1": None if not np.isfinite(se) else float(se),
        "p": p,
        "n": int(n),
        "prevalence": None if len(y) == 0 else float(np.nanmean(y)),
    }


def _median_gap(y, hb, seed: int) -> dict:
    below = (hb >= 6.9) & (hb < 7.0) & np.isfinite(y)
    above = (hb >= 7.0) & (hb < 7.1) & np.isfinite(y)
    yb = y[below]
    ya = y[above]
    if len(yb) < 30 or len(ya) < 30:
        return {"difference": None, "n_below": int(below.sum()), "n_above": int(above.sum())}
    point = float(np.median(yb) - np.median(ya))
    rng = np.random.default_rng(seed)
    draws = np.empty(N_BOOT)
    for i in range(N_BOOT):
        draws[i] = np.median(rng.choice(yb, len(yb), replace=True)) - np.median(
            rng.choice(ya, len(ya), replace=True)
        )
    return {
        "median_below": float(np.median(yb)),
        "median_above": float(np.median(ya)),
        "difference": point,
        "ci": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "n_below": int(below.sum()),
        "n_above": int(above.sum()),
        "seed": seed,
    }


def _flags(ids: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")
    con.register("ids", ids)
    treat = str(EICU / "treatment.csv.gz")
    diag = str(EICU / "diagnosis.csv.gz")
    inf = str(EICU / "infusionDrug.csv.gz")
    aps = str(EICU / "apacheApsVar.csv.gz")
    apache = str(EICU / "apachePredVar.csv.gz")

    vent_strings = con.execute(
        f"""
        SELECT treatmentstring, count(*) n
        FROM read_csv_auto('{treat}')
        WHERE lower(treatmentstring) LIKE '%ventilat%'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 40
        """
    ).fetchall()
    for row in vent_strings:
        log(f"  vent string n={row[1]:,}: {row[0]}")
    if not any("mechanical ventilation" in str(row[0]).lower() for row in vent_strings):
        raise RuntimeError("no mechanical-ventilation treatment string; refusing to switch definitions")

    dialysis_strings = con.execute(
        f"""
        SELECT treatmentstring, count(*) n
        FROM read_csv_auto('{treat}')
        WHERE lower(treatmentstring) LIKE '%dialys%'
           OR lower(treatmentstring) LIKE '%crrt%'
           OR lower(treatmentstring) LIKE '%cvvh%'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 40
        """
    ).fetchall()
    for row in dialysis_strings:
        log(f"  dialysis string n={row[1]:,}: {row[0]}")

    frame = con.execute(
        f"""
        WITH base AS (
          SELECT patientunitstayid, index_off, unitdischargeoffset
          FROM ids
        ),
        sepsis AS (
          SELECT b.patientunitstayid,
            MAX(CASE
              WHEN d.diagnosisoffset <= b.index_off
               AND (
                    lower(d.diagnosisstring) LIKE '%sepsis%'
                 OR lower(d.diagnosisstring) LIKE '%septic%'
                 OR left(replace(d.icd9code, '.', ''), 3) = '038'
                 OR replace(d.icd9code, '.', '') IN ('99591', '99592', '78552')
               )
              THEN 1 ELSE 0 END) AS sepsis_by_index,
            MAX(CASE
              WHEN lower(d.diagnosisstring) LIKE '%sepsis%'
                OR lower(d.diagnosisstring) LIKE '%septic%'
                OR left(replace(d.icd9code, '.', ''), 3) = '038'
                OR replace(d.icd9code, '.', '') IN ('99591', '99592', '78552')
              THEN 1 ELSE 0 END) AS sepsis_any
          FROM base b
          LEFT JOIN read_csv_auto('{diag}') d
            ON b.patientunitstayid = d.patientunitstayid
          GROUP BY b.patientunitstayid
        ),
        vent AS (
          SELECT b.patientunitstayid,
            MAX(CASE
              WHEN t.treatmentoffset <= b.index_off
               AND lower(t.treatmentstring) LIKE '%mechanical ventilation%'
              THEN 1 ELSE 0 END) AS vent_by_index
          FROM base b
          LEFT JOIN read_csv_auto('{treat}') t
            ON b.patientunitstayid = t.patientunitstayid
          GROUP BY b.patientunitstayid
        ),
        rrt AS (
          SELECT b.patientunitstayid,
            MAX(CASE
              WHEN t.treatmentoffset <= b.index_off
               AND t.treatmentoffset >= b.index_off - 360
               AND { _rrt_sql("t.treatmentstring") }
              THEN 1 ELSE 0 END) AS rrt_recent,
            MAX(CASE
              WHEN t.treatmentoffset <= b.index_off
               AND { _rrt_sql("t.treatmentstring") }
              THEN 1 ELSE 0 END) AS rrt_by_index,
            MAX(CASE
              WHEN t.treatmentoffset > b.index_off
               AND t.treatmentoffset <= b.index_off + 7 * 24 * 60
               AND t.treatmentoffset <= b.unitdischargeoffset
               AND { _rrt_sql("t.treatmentstring") }
              THEN 1 ELSE 0 END) AS rrt_incident_7d
          FROM base b
          LEFT JOIN read_csv_auto('{treat}') t
            ON b.patientunitstayid = t.patientunitstayid
          GROUP BY b.patientunitstayid
        ),
        aps_vent AS (
          SELECT patientunitstayid,
                 1 AS apache_row,
                 MAX(CASE WHEN vent = 1 OR intubated = 1 THEN 1 ELSE 0 END) AS apache_vent
          FROM read_csv_auto('{aps}')
          GROUP BY 1
        ),
        surg AS (
          SELECT patientunitstayid,
                 1 AS apache_pred_row,
                 MAX(CASE WHEN admitdiagnosis LIKE 'S-%' THEN 1 ELSE 0 END) AS operative_dx
          FROM read_csv_auto('{apache}')
          WHERE sicuday = 1
          GROUP BY 1
        )
        SELECT b.patientunitstayid,
               COALESCE(s.sepsis_by_index, 0) AS sepsis_by_index,
               COALESCE(s.sepsis_any, 0) AS sepsis_any,
               COALESCE(v.vent_by_index, 0) AS vent_by_index,
               COALESCE(a.apache_row, 0) AS apache_row,
               COALESCE(a.apache_vent, 0) AS apache_vent,
               COALESCE(g.apache_pred_row, 0) AS apache_pred_row,
               COALESCE(g.operative_dx, 0) AS operative_dx,
               COALESCE(r.rrt_recent, 0) AS rrt_recent,
               COALESCE(r.rrt_by_index, 0) AS rrt_by_index,
               COALESCE(r.rrt_incident_7d, 0) AS rrt_incident_7d
        FROM base b
        LEFT JOIN sepsis s USING (patientunitstayid)
        LEFT JOIN vent v USING (patientunitstayid)
        LEFT JOIN rrt r USING (patientunitstayid)
        LEFT JOIN aps_vent a USING (patientunitstayid)
        LEFT JOIN surg g USING (patientunitstayid)
        """
    ).df()

    pressor = con.execute(
        f"""
        SELECT patientunitstayid, infusionoffset, lower(drugname) AS drugname
        FROM read_csv_auto('{inf}')
        WHERE patientunitstayid IN (SELECT patientunitstayid FROM ids)
        """
    ).df()
    con.close()
    pressor["is_pressor"] = pressor["drugname"].fillna("").map(_is_pressor)
    pressor = pressor[pressor["is_pressor"]]
    merged = ids.merge(frame, on="patientunitstayid", how="left", validate="one_to_one")
    for col in (
        "sepsis_by_index",
        "sepsis_any",
        "vent_by_index",
        "apache_row",
        "apache_vent",
        "apache_pred_row",
        "operative_dx",
        "rrt_recent",
        "rrt_by_index",
        "rrt_incident_7d",
    ):
        merged[col] = merged[col].fillna(0).astype(int)
    vaso = _vaso_flags(merged, pressor)
    merged = merged.merge(vaso, on="patientunitstayid", how="left", validate="one_to_one")
    merged["vaso_start_24h"] = merged["vaso_start_24h"].fillna(0).astype(int)
    merged["vaso_started_by_index"] = merged["vaso_started_by_index"].fillna(0).astype(int)
    merged["vent_strings"] = json.dumps([(a, int(b)) for a, b in vent_strings])
    merged["dialysis_strings"] = json.dumps([(a, int(b)) for a, b in dialysis_strings])
    return merged


def _rrt_sql(column: str) -> str:
    return f"""(
      (
           lower({column}) LIKE '%hemodialysis%'
        OR lower({column}) LIKE '%crrt%'
        OR lower({column}) LIKE '%peritoneal dialysis%'
        OR lower({column}) LIKE '%sled%'
        OR lower({column}) LIKE '%cvvh%'
        OR lower({column}) LIKE '%continuous renal replacement%'
      )
      AND lower({column}) NOT LIKE '%catheter%'
      AND lower({column}) NOT LIKE '%filter%'
    )"""


def _is_pressor(name: str) -> bool:
    return any(key in name for key in PRESSOR_KEYS)


def _vaso_flags(ids: pd.DataFrame, pressor: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = {int(k): g["infusionoffset"].to_numpy(float) for k, g in pressor.groupby("patientunitstayid")}
    for stay, index_off, out_off in ids[["patientunitstayid", "index_off", "unitdischargeoffset"]].itertuples(index=False):
        offsets = grouped.get(int(stay))
        if offsets is None or len(offsets) == 0:
            rows.append((int(stay), 0, 0))
            continue
        end = index_off + 24 * 60
        if pd.notna(out_off):
            end = min(end, float(out_off))
        started_by_index = bool(np.any(offsets <= index_off))
        started_after = bool(np.any((offsets > index_off) & (offsets <= end)))
        rows.append((int(stay), int(started_by_index), int(started_after)))
    return pd.DataFrame(rows, columns=["patientunitstayid", "vaso_started_by_index", "vaso_start_24h"])


def forest(subgroups: dict, outcomes: dict) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6), constrained_layout=True)

    def panel(ax, rows, xlabel, title):
        labels, est, lo, hi = [], [], [], []
        for label, row in rows:
            if row.get("itt") is None or row.get("itt_ci") is None or row["itt_ci"][0] is None:
                continue
            labels.append(label)
            est.append(100 * row["itt"])
            lo.append(100 * row["itt_ci"][0])
            hi.append(100 * row["itt_ci"][1])
        if not labels:
            ax.set_axis_off()
            return
        y = np.arange(len(labels))[::-1]
        for yi, e, a, b in zip(y, est, lo, hi):
            ax.plot([a, b], [yi, yi], color="#0072B2", lw=1.2, zorder=2)
            ax.plot(e, yi, "o", color="#0072B2", ms=4.5, zorder=3)
        ax.axvline(0, color="0.35", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        pad = max(1.5, 0.06 * (max(hi) - min(lo)))
        ax.set_xlim(min(lo) - pad, max(hi) + pad)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=10, loc="left")

    panel(
        axes[0],
        [
            ("Age 65 years or older", subgroups["age_ge_65"]),
            ("Age under 65 years", subgroups["age_lt_65"]),
            ("Sepsis diagnosis by the index", subgroups["sepsis_by_index"]),
            ("No sepsis diagnosis by the index", subgroups["sepsis_by_index_no"]),
            ("Mechanical ventilation by the index", subgroups["vent_by_index"]),
            ("No mechanical ventilation by the index", subgroups["vent_by_index_no"]),
            ("Surgical ICU", subgroups["surgical_icu"]),
            ("Not a surgical ICU", subgroups["surgical_icu_no"]),
        ],
        "Hospital mortality jump, percentage points",
        "A  Hospital mortality",
    )
    panel(
        axes[1],
        [
            ("New dialysis within 7 days", outcomes["rrt_incident_7d"]),
            ("Vasopressor start within 24 h", outcomes["vaso_start_24h"]),
        ],
        "Outcome jump, percentage points",
        "B  Later organ support",
    )
    fig.savefig(FIG / "fig7_eicu_posthoc.png", dpi=300)
    fig.savefig(FIG / "fig7_eicu_posthoc.pdf")
    plt.close()
    log("figure 7 written")


def main() -> None:
    wait_for_primary()
    locked = json.loads((OUT / "results.json").read_text())
    if locked["primary_6h"]["itt"] != -0.017722070335625117:
        raise RuntimeError("results.json was modified")
    primary = json.loads((OUT / "eicu_rd.json").read_text())
    df = pd.read_csv(OUT / "eicu_cohort.csv")
    eligible = df[(df["elective"] != 1) & (df["rbc_prior_6h"] != 1)].copy()
    band = eligible[np.abs(eligible["hb_gdl"] - 7.0) <= 0.5 + 1e-9].copy()
    if len(band) != primary["n_bandwidth"]:
        raise RuntimeError("bandwidth row count does not match eicu_rd.json")
    log(f"bandwidth stays {len(band):,}")
    flags = _flags(band[["patientunitstayid", "index_off", "unitdischargeoffset"]].copy())
    # string inventories are constant; keep one copy in the payload, not on every row
    vent_strings = json.loads(flags["vent_strings"].iloc[0])
    dialysis_strings = json.loads(flags["dialysis_strings"].iloc[0])
    flags = flags.drop(columns=["vent_strings", "dialysis_strings", "index_off", "unitdischargeoffset"])
    band = band.merge(flags, on="patientunitstayid", how="left", validate="one_to_one")
    band["surgical_icu"] = band["unittype"].isin(SURGICAL_UNITS).astype(int)
    band["hosp_los_days"] = (band["hospitaldischargeoffset"] - band["index_off"]) / 1440.0
    band["icu_los_days"] = (band["unitdischargeoffset"] - band["index_off"]) / 1440.0
    band.loc[band["hosp_los_days"] < 0, "hosp_los_days"] = np.nan
    band.loc[band["icu_los_days"] < 0, "icu_los_days"] = np.nan

    r = band["hb_gdl"].to_numpy(float) - 7.0
    d = band["tx_6h"].to_numpy(float)
    y = band["dead_hosp"].to_numpy(float)
    age65 = band["age_years"].to_numpy(float) >= 65
    sepsis = band["sepsis_by_index"].to_numpy(int) == 1
    sepsis_any = band["sepsis_any"].to_numpy(int) == 1
    vent = band["vent_by_index"].to_numpy(int) == 1
    apache_vent = band["apache_vent"].to_numpy(int) == 1
    surgical = band["surgical_icu"].to_numpy(int) == 1
    operative = band["operative_dx"].to_numpy(int) == 1
    rrt_free = band["rrt_by_index"].to_numpy(int) == 0
    vaso_free = band["vaso_started_by_index"].to_numpy(int) == 0

    seed = SEED0
    subgroups = {}

    def take(key, mask, label):
        nonlocal seed
        subgroups[key] = _fit(key, y, d, r, mask, seed, label, True)
        seed += 1

    take("age_ge_65", age65, "hospital mortality")
    take("age_lt_65", ~age65, "hospital mortality")
    take("sepsis_by_index", sepsis, "hospital mortality")
    take("sepsis_by_index_no", ~sepsis, "hospital mortality")
    take("sepsis_any", sepsis_any, "hospital mortality")
    take("sepsis_any_no", ~sepsis_any, "hospital mortality")
    take("vent_by_index", vent, "hospital mortality")
    take("vent_by_index_no", ~vent, "hospital mortality")
    take("apache_vent", apache_vent, "hospital mortality")
    take("apache_vent_no", ~apache_vent, "hospital mortality")
    take("surgical_icu", surgical, "hospital mortality")
    take("surgical_icu_no", ~surgical, "hospital mortality")
    take("operative_dx", operative, "hospital mortality")
    take("operative_dx_no", ~operative, "hospital mortality")

    outcomes = {}

    def take_y(key, outcome, mask, label):
        nonlocal seed
        outcomes[key] = _fit(key, outcome, d, r, mask, seed, label, False)
        seed += 1

    take_y("hosp_los_days", band["hosp_los_days"].to_numpy(float), np.ones(len(band), dtype=bool), "days")
    alive = band["dead_hosp"].to_numpy(int) == 0
    take_y("hosp_los_days_survived", band["hosp_los_days"].to_numpy(float), alive, "days")
    take_y("icu_los_days", band["icu_los_days"].to_numpy(float), np.ones(len(band), dtype=bool), "days")
    take_y(
        "rrt_incident_7d",
        band["rrt_incident_7d"].to_numpy(float),
        rrt_free,
        "incident dialysis",
    )
    take_y(
        "vaso_start_24h",
        band["vaso_start_24h"].to_numpy(float),
        vaso_free,
        "vasopressor start",
    )
    take_y(
        "vaso_start_24h_any",
        band["vaso_start_24h"].to_numpy(float),
        np.ones(len(band), dtype=bool),
        "vasopressor start, full sample",
    )

    medians = {
        "hosp_los_6.9_vs_7.0": _median_gap(band["hosp_los_days"].to_numpy(float), band["hb_gdl"].to_numpy(float), seed),
        "icu_los_6.9_vs_7.0": _median_gap(band["icu_los_days"].to_numpy(float), band["hb_gdl"].to_numpy(float), seed + 1),
    }
    continuity = {
        "age_ge_65": _indicator_jump("age_ge_65", age65.astype(float), r),
        "sepsis_by_index": _indicator_jump("sepsis_by_index", sepsis.astype(float), r),
        "sepsis_any": _indicator_jump("sepsis_any", sepsis_any.astype(float), r),
        "vent_by_index": _indicator_jump("vent_by_index", vent.astype(float), r),
        "apache_vent": _indicator_jump("apache_vent", apache_vent.astype(float), r),
        "surgical_icu": _indicator_jump("surgical_icu", surgical.astype(float), r),
        "operative_dx": _indicator_jump("operative_dx", operative.astype(float), r),
        "rrt_by_index": _indicator_jump("rrt_by_index", band["rrt_by_index"].to_numpy(float), r),
        "vaso_started_by_index": _indicator_jump(
            "vaso_started_by_index", band["vaso_started_by_index"].to_numpy(float), r
        ),
    }
    rates = {
        "sepsis_by_index": int(sepsis.sum()),
        "sepsis_any": int(sepsis_any.sum()),
        "vent_by_index": int(vent.sum()),
        "apache_row": int(band["apache_row"].sum()),
        "apache_vent": int(apache_vent.sum()),
        "apache_pred_row": int(band["apache_pred_row"].sum()),
        "surgical_icu": int(surgical.sum()),
        "operative_dx": int(operative.sum()),
        "rrt_by_index": int((~rrt_free).sum()),
        "rrt_incident_events": int(band.loc[rrt_free, "rrt_incident_7d"].sum()),
        "rrt_incident_n": int(rrt_free.sum()),
        "vaso_started_by_index": int((~vaso_free).sum()),
        "vaso_start_events_among_free": int(band.loc[vaso_free, "vaso_start_24h"].sum()),
        "vaso_free_n": int(vaso_free.sum()),
        "vaso_start_events_any": int(band["vaso_start_24h"].sum()),
        "hosp_los_mean": float(np.nanmean(band["hosp_los_days"])),
        "hosp_los_median": float(np.nanmedian(band["hosp_los_days"])),
        "icu_los_mean": float(np.nanmean(band["icu_los_days"])),
        "icu_los_median": float(np.nanmedian(band["icu_los_days"])),
        "unittype": {str(k): int(v) for k, v in band["unittype"].fillna("(missing)").value_counts().items()},
    }
    payload = {
        "label": "eICU post-hoc subgroups and outcomes; not pooled; not in the MIMIC lock",
        "seeds": f"{SEED0} through {seed + 1}",
        "definitions": {
            "sepsis_by_index": "diagnosis string sepsis/septic, or ICD-9 038 / 995.91 / 995.92 / 785.52, with diagnosisoffset at or before the index. Not Sepsis-3 and not the MIMIC culture-antibiotic rule.",
            "vent_by_index": "treatmentstring contains mechanical ventilation at or before the index. Non-invasive ventilation is not included. Not a ventilator-setting chart.",
            "apache_vent": "APACHE APS vent=1 or intubated=1. One row per stay, not timed to the index, so it includes ventilation after the index on the first ICU day.",
            "surgical_icu": "unittype SICU, CSICU, or CTICU. Med-Surg ICU and CCU-CTICU are not counted as surgical.",
            "operative_dx": "day-1 APACHE admitdiagnosis starts with S-. Almost all elective surgeries carry this prefix and are already excluded.",
            "los": "minutes from the index to discharge, divided by 1440. Death shortens the stay. Survivors are patients discharged alive. Deaths after hospital discharge are unobserved.",
            "rrt": "treatment string is hemodialysis, CRRT, CVVH, peritoneal dialysis, SLED, or continuous renal replacement, and is not a catheter or a filter. Incident starts after the index, within 7 days, and not after unit discharge. Stays with any such treatment at or before the index are omitted.",
            "vasopressor": "infusion drug name contains norepinephrine, epinephrine, vasopressin, dopamine, phenylephrine, levophed, or neo-synephrine. The table has a start offset and no stop time, so a start is not proof that the infusion was still running.",
        },
        "string_inventory": {"ventilation": vent_strings, "dialysis": dialysis_strings},
        "rates": rates,
        "continuity": continuity,
        "subgroups": subgroups,
        "outcomes": outcomes,
        "medians": medians,
    }
    (OUT / "eicu_extend.json").write_text(json.dumps(_clean(payload), indent=2) + "\n")
    forest(subgroups, outcomes)
    if locked["primary_6h"]["itt"] != -0.017722070335625117:
        raise RuntimeError("results.json changed during the eICU extension")
    log("eicu_extend.json written")


if __name__ == "__main__":
    main()
