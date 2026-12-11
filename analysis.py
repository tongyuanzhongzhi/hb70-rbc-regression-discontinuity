#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fuzzy regression discontinuity at a 70 g/L red-cell threshold. MIMIC-IV v3.1.

Locked before outcome models are fit
--------------------------------------
Unit: each patient's first adult ICU stay.
Index: first laboratory hemoglobin (itemid 51222, g/dL) during that stay
       that falls in [6.0, 8.0).
Cutoff: 7.0 g/dL (70 g/L). Below = hemoglobin < 7.0.
Running variable r = hemoglobin - 7.0, in g/dL.
Primary bandwidth: |r| <= 0.5 (65–75 g/L).
Primary treatment: ICU packed red cells (itemid 225168, amount > 0,
       status not Rewritten) started in (index, index + 6 hours].
Primary outcome: dead by 30 days from the index, if either patients.dod
       falls on or before the index date + 30 days, or deathtime falls
       within 30 days. Patients with neither are coded alive.
Estimator: local linear regression, triangular kernel. The jump is the
       coefficient on 1{r < 0}. Fuzzy estimand = mortality jump / transfusion
       jump. Interpret the fuzzy estimand only when the first-stage F
       statistic, (jump / HC1 SE)^2, is at least 10 and the bootstrap
       first stage does not cross zero in more than 5% of draws.
       Otherwise the lead result is the intention-to-treat jump.
No covariate adjustment in the primary model.
Covariates are used only for continuity tests.

Exclusions, applied in order to the first stay:
  1. No laboratory hemoglobin in [6.0, 8.0) during the stay.
  2. Admission type ELECTIVE or SURGICAL SAME DAY ADMISSION.
  3. Any packed red cells (225168, 226368, 227070) starting in the
     6 hours before the index.
  4. Operating-room or post-anesthesia red cells (226368, 227070)
     starting from 12 hours before the index through 12 hours after.
  5. High-dose vasopressor at the index time: norepinephrine
     >= 0.2 mcg/kg/min, or any epinephrine, or any vasopressin,
     with the infusion interval covering the index time.

Prespecified sensitivities: 24-hour treatment window; bandwidths 0.2 and
1.0 g/dL; drop hemoglobin within 0.05 g/dL of 7.0; local quadratic;
keep same-day surgical admissions; do not apply the operating-room
exclusion; extend the pre-index transfusion ban from 6 to 12 hours;
dod-only and in-hospital-only outcomes; age and sex added as regressors;
acute coronary syndrome subgroup (ICD-10 I20–I22, I24; ICD-9 410, 411, 413).

Bootstrap: 2000 patient resamples with replacement, seed 20261209.
Percentile intervals. Rows drawn more than once are kept with multiplicity.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

def data_dir(name: str) -> str:
    """Return a local credentialed extract. PhysioNet files are not in this repository."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"Set {name} to a local credentialed PhysioNet extract. "
            "Individual-level records are not included in this repository."
        )
    return value


DATA = os.environ.get("MIMIC_IV_DIR", "").strip()
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261209
N_BOOT = 2000
CUTOFF = 7.0  # g/dL
H_PRIMARY = 0.5

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def build_cohort() -> None:
    if not DATA:
        data_dir("MIMIC_IV_DIR")
    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=6")
    con.execute("SET preserve_insertion_order=false")

    log("stays, patients, admissions")
    con.execute(
        f"""
        CREATE TABLE first_stay AS
        WITH stays AS (
          SELECT subject_id, hadm_id, stay_id, intime, outtime,
                 ROW_NUMBER() OVER (
                   PARTITION BY subject_id ORDER BY intime, stay_id
                 ) AS rn
          FROM read_csv_auto('{DATA}/icu/icustays.csv.gz')
        ),
        one AS (SELECT * FROM stays WHERE rn = 1)
        SELECT o.subject_id, o.hadm_id, o.stay_id, o.intime, o.outtime,
               p.gender,
               p.anchor_age
                 + EXTRACT(YEAR FROM o.intime) - p.anchor_year AS age,
               p.dod,
               a.admission_type, a.deathtime, a.admittime
        FROM one o
        JOIN read_csv_auto('{DATA}/hosp/patients.csv.gz') p
          ON o.subject_id = p.subject_id
        JOIN read_csv_auto('{DATA}/hosp/admissions.csv.gz') a
          ON o.hadm_id = a.hadm_id
        WHERE p.anchor_age
                + EXTRACT(YEAR FROM o.intime) - p.anchor_year >= 18
          AND o.intime IS NOT NULL
          AND o.outtime IS NOT NULL
        """
    )
    n_first = con.execute("SELECT COUNT(*) FROM first_stay").fetchone()[0]
    log(f"first adult ICU stays: {n_first:,}")

    log("laboratory hemoglobin 51222")
    uom = con.execute(
        f"""
        SELECT valueuom, COUNT(*) n
        FROM read_csv_auto('{DATA}/hosp/labevents.csv.gz')
        WHERE itemid = 51222 AND valuenum IS NOT NULL
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 5
        """
    ).fetchall()
    log(f"51222 valueuom: {uom}")

    con.execute(
        f"""
        CREATE TABLE index_hb AS
        WITH hb AS (
          SELECT hadm_id, charttime, valuenum AS hb
          FROM read_csv_auto('{DATA}/hosp/labevents.csv.gz')
          WHERE itemid = 51222
            AND valuenum BETWEEN 3 AND 20
        ),
        hit AS (
          SELECT s.stay_id, h.charttime, h.hb,
                 ROW_NUMBER() OVER (
                   PARTITION BY s.stay_id ORDER BY h.charttime
                 ) AS rn
          FROM first_stay s
          JOIN hb h ON s.hadm_id = h.hadm_id
          WHERE h.charttime BETWEEN s.intime AND s.outtime
            AND h.hb >= 6.0 AND h.hb < 8.0
        )
        SELECT stay_id, charttime AS index_time, hb AS hb_gdl
        FROM hit WHERE rn = 1
        """
    )
    log(f"stays with index Hb in [6.0, 8.0): {con.execute('SELECT COUNT(*) FROM index_hb').fetchone()[0]:,}")

    log("red cells and vasopressors")
    con.execute(
        f"""
        CREATE TABLE vaso_uom AS
        SELECT rateuom, COUNT(*) n
        FROM read_csv_auto('{DATA}/icu/inputevents.csv.gz')
        WHERE itemid = 221906 AND rate IS NOT NULL
        GROUP BY 1
        ORDER BY n DESC
        """
    )
    log("norepinephrine rateuom: " + str(con.execute("SELECT * FROM vaso_uom").fetchall()))

    con.execute(
        f"""
        CREATE TABLE infusions AS
        SELECT stay_id, itemid, starttime, endtime, amount, rate, rateuom,
               patientweight, statusdescription
        FROM read_csv_auto('{DATA}/icu/inputevents.csv.gz')
        WHERE itemid IN (225168, 226368, 227070, 221906, 221289, 222315, 221662, 221749)
          AND COALESCE(statusdescription, '') <> 'Rewritten'
        """
    )

    con.execute(
        """
        CREATE TABLE rbc_flags AS
        SELECT i.stay_id,
          MAX(CASE
                WHEN f.itemid IN (225168, 226368, 227070)
                 AND f.amount > 0
                 AND f.starttime >= i.index_time - INTERVAL '6 hours'
                 AND f.starttime < i.index_time
                THEN 1 ELSE 0 END) AS rbc_prior_6h,
          MAX(CASE
                WHEN f.itemid IN (225168, 226368, 227070)
                 AND f.amount > 0
                 AND f.starttime >= i.index_time - INTERVAL '12 hours'
                 AND f.starttime < i.index_time
                THEN 1 ELSE 0 END) AS rbc_prior_12h,
          COALESCE(SUM(CASE
                WHEN f.itemid IN (225168, 226368, 227070)
                 AND f.amount > 0
                 AND f.starttime >= i.index_time - INTERVAL '6 hours'
                 AND f.starttime < i.index_time
                THEN f.amount ELSE 0 END), 0) AS rbc_prior_6h_ml,
          MAX(CASE
                WHEN f.itemid IN (226368, 227070)
                 AND f.amount > 0
                 AND f.starttime >= i.index_time - INTERVAL '12 hours'
                 AND f.starttime < i.index_time + INTERVAL '12 hours'
                THEN 1 ELSE 0 END) AS or_pacu_12h,
          MAX(CASE
                WHEN f.itemid = 225168
                 AND f.amount > 0
                 AND f.starttime >= i.index_time
                 AND f.starttime <= i.index_time + INTERVAL '6 hours'
                THEN 1 ELSE 0 END) AS tx_6h,
          MAX(CASE
                WHEN f.itemid = 225168
                 AND f.amount > 0
                 AND f.starttime >= i.index_time
                 AND f.starttime <= i.index_time + INTERVAL '24 hours'
                THEN 1 ELSE 0 END) AS tx_24h,
          COALESCE(SUM(CASE
                WHEN f.itemid = 225168
                 AND f.amount > 0
                 AND f.starttime >= i.index_time
                 AND f.starttime <= i.index_time + INTERVAL '6 hours'
                THEN f.amount ELSE 0 END), 0) AS tx_6h_ml
        FROM index_hb i
        LEFT JOIN infusions f ON i.stay_id = f.stay_id
        GROUP BY i.stay_id
        """
    )

    con.execute(
        """
        CREATE TABLE pressor_flags AS
        SELECT i.stay_id,
          MAX(CASE
                WHEN f.itemid = 221906
                 AND f.starttime <= i.index_time
                 AND f.endtime >= i.index_time
                 AND f.rate > 0
                 AND (
                   (lower(COALESCE(f.rateuom, '')) LIKE '%kg%' AND f.rate >= 0.2)
                   OR (
                     lower(COALESCE(f.rateuom, '')) NOT LIKE '%kg%'
                     AND f.patientweight > 20
                     AND f.rate / f.patientweight >= 0.2
                   )
                 )
                THEN 1 ELSE 0 END) AS high_norepi,
          MAX(CASE
                WHEN f.itemid IN (221289, 222315)
                 AND f.starttime <= i.index_time
                 AND f.endtime >= i.index_time
                 AND (f.rate > 0 OR f.amount > 0)
                THEN 1 ELSE 0 END) AS epi_or_vasopressin,
          MAX(CASE
                WHEN f.itemid IN (221906, 221289, 222315, 221662, 221749)
                 AND f.starttime <= i.index_time
                 AND f.endtime >= i.index_time
                 AND (f.rate > 0 OR f.amount > 0)
                THEN 1 ELSE 0 END) AS any_pressor
        FROM index_hb i
        LEFT JOIN infusions f ON i.stay_id = f.stay_id
        GROUP BY i.stay_id
        """
    )

    log("labs near the index: lactate, creatinine")
    con.execute(
        f"""
        CREATE TABLE lab_cov AS
        WITH lab AS (
          SELECT hadm_id, itemid, charttime, valuenum
          FROM read_csv_auto('{DATA}/hosp/labevents.csv.gz')
          WHERE itemid IN (50813, 50912)
            AND valuenum IS NOT NULL
        ),
        joined AS (
          SELECT i.stay_id, lab.itemid, lab.valuenum, lab.charttime,
                 ROW_NUMBER() OVER (
                   PARTITION BY i.stay_id, lab.itemid
                   ORDER BY lab.charttime DESC
                 ) AS rn
          FROM index_hb i
          JOIN first_stay s ON i.stay_id = s.stay_id
          JOIN lab ON s.hadm_id = lab.hadm_id
          WHERE lab.charttime BETWEEN i.index_time - INTERVAL '6 hours' AND i.index_time
            AND (
              (lab.itemid = 50813 AND lab.valuenum BETWEEN 0 AND 30)
              OR (lab.itemid = 50912 AND lab.valuenum BETWEEN 0.1 AND 25)
            )
        )
        SELECT stay_id,
          MAX(CASE WHEN itemid = 50813 AND rn = 1 THEN valuenum END) AS lactate,
          MAX(CASE WHEN itemid = 50912 AND rn = 1 THEN valuenum END) AS creatinine
        FROM joined
        GROUP BY stay_id
        """
    )

    log("chart covariates: heart rate, MAP, ventilation")
    con.execute(
        f"""
        CREATE TABLE chart_cov AS
        WITH ch AS (
          SELECT stay_id, itemid, charttime, valuenum
          FROM read_csv_auto('{DATA}/icu/chartevents.csv.gz')
          WHERE itemid IN (220045, 220052, 220050, 220051, 220339, 223849, 229314)
        ),
        num AS (
          SELECT i.stay_id, ch.itemid, ch.valuenum, ch.charttime,
                 ROW_NUMBER() OVER (
                   PARTITION BY i.stay_id, ch.itemid
                   ORDER BY ch.charttime DESC
                 ) AS rn
          FROM index_hb i
          JOIN ch ON i.stay_id = ch.stay_id
          WHERE ch.charttime BETWEEN i.index_time - INTERVAL '6 hours' AND i.index_time
            AND ch.valuenum IS NOT NULL
            AND (
              (ch.itemid = 220045 AND ch.valuenum BETWEEN 20 AND 250)
              OR (ch.itemid = 220052 AND ch.valuenum BETWEEN 20 AND 200)
              OR (ch.itemid = 220050 AND ch.valuenum BETWEEN 40 AND 280)
              OR (ch.itemid = 220051 AND ch.valuenum BETWEEN 20 AND 200)
            )
        ),
        vent AS (
          SELECT i.stay_id, 1 AS ventilated
          FROM index_hb i
          JOIN ch ON i.stay_id = ch.stay_id
          WHERE ch.itemid IN (220339, 223849, 229314)
            AND ch.charttime BETWEEN i.index_time - INTERVAL '6 hours' AND i.index_time
          GROUP BY i.stay_id
        )
        SELECT i.stay_id,
          MAX(CASE WHEN num.itemid = 220045 AND num.rn = 1 THEN num.valuenum END) AS heart_rate,
          MAX(CASE WHEN num.itemid = 220052 AND num.rn = 1 THEN num.valuenum END) AS map_direct,
          MAX(CASE WHEN num.itemid = 220050 AND num.rn = 1 THEN num.valuenum END) AS sbp,
          MAX(CASE WHEN num.itemid = 220051 AND num.rn = 1 THEN num.valuenum END) AS dbp,
          COALESCE(MAX(vent.ventilated), 0) AS ventilated
        FROM index_hb i
        LEFT JOIN num ON i.stay_id = num.stay_id
        LEFT JOIN vent ON i.stay_id = vent.stay_id
        GROUP BY i.stay_id
        """
    )

    log("ACS diagnoses")
    con.execute(
        f"""
        CREATE TABLE acs AS
        SELECT DISTINCT hadm_id
        FROM read_csv_auto('{DATA}/hosp/diagnoses_icd.csv.gz')
        WHERE (icd_version = 10 AND (
                 icd_code LIKE 'I20%' OR icd_code LIKE 'I21%'
              OR icd_code LIKE 'I22%' OR icd_code LIKE 'I24%'))
           OR (icd_version = 9 AND (
                 icd_code LIKE '410%' OR icd_code LIKE '411%'
              OR icd_code LIKE '413%'))
        """
    )

    log("assemble cohort")
    con.execute(
        f"""
        COPY (
          SELECT s.subject_id, s.hadm_id, s.stay_id, s.intime, s.admission_type,
                 s.age, s.gender,
                 i.index_time, i.hb_gdl,
                 s.dod, s.deathtime,
                 CASE WHEN s.dod IS NOT NULL
                       AND s.dod <= CAST(i.index_time AS DATE) + INTERVAL '30 days'
                      THEN 1 ELSE 0 END AS dead_dod_30,
                 CASE WHEN s.deathtime IS NOT NULL
                       AND s.deathtime <= i.index_time + INTERVAL '30 days'
                      THEN 1 ELSE 0 END AS dead_hosp_30,
                 CASE WHEN
                       (s.dod IS NOT NULL
                        AND s.dod <= CAST(i.index_time AS DATE) + INTERVAL '30 days')
                    OR (s.deathtime IS NOT NULL
                        AND s.deathtime <= i.index_time + INTERVAL '30 days')
                      THEN 1 ELSE 0 END AS dead_30,
                 COALESCE(r.rbc_prior_6h, 0) AS rbc_prior_6h,
                 COALESCE(r.rbc_prior_12h, 0) AS rbc_prior_12h,
                 COALESCE(r.rbc_prior_6h_ml, 0) AS rbc_prior_6h_ml,
                 COALESCE(r.or_pacu_12h, 0) AS or_pacu_12h,
                 COALESCE(r.tx_6h, 0) AS tx_6h,
                 COALESCE(r.tx_24h, 0) AS tx_24h,
                 COALESCE(r.tx_6h_ml, 0) AS tx_6h_ml,
                 COALESCE(p.high_norepi, 0) AS high_norepi,
                 COALESCE(p.epi_or_vasopressin, 0) AS epi_or_vasopressin,
                 COALESCE(p.any_pressor, 0) AS any_pressor,
                 CASE WHEN COALESCE(p.high_norepi, 0) = 1
                        OR COALESCE(p.epi_or_vasopressin, 0) = 1
                      THEN 1 ELSE 0 END AS high_dose_pressor,
                 l.lactate, l.creatinine,
                 c.heart_rate,
                 COALESCE(c.map_direct, (c.sbp + 2 * c.dbp) / 3.0) AS map,
                 COALESCE(c.ventilated, 0) AS ventilated,
                 CASE WHEN a.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS acs,
                 CASE WHEN s.gender = 'M' THEN 1 ELSE 0 END AS male
          FROM index_hb i
          JOIN first_stay s ON i.stay_id = s.stay_id
          LEFT JOIN rbc_flags r ON i.stay_id = r.stay_id
          LEFT JOIN pressor_flags p ON i.stay_id = p.stay_id
          LEFT JOIN lab_cov l ON i.stay_id = l.stay_id
          LEFT JOIN chart_cov c ON i.stay_id = c.stay_id
          LEFT JOIN acs a ON s.hadm_id = a.hadm_id
        ) TO '{OUT / "cohort_wide.csv"}' (HEADER, DELIMITER ',')
        """
    )
    con.close()
    log(f"wrote {OUT / 'cohort_wide.csv'}")


def _design(r: np.ndarray, quadratic: bool, extra: np.ndarray | None) -> np.ndarray:
    below = (r < 0).astype(float)
    cols = [np.ones(len(r)), below, r, below * r]
    if quadratic:
        cols.extend([r ** 2, below * r ** 2])
    if extra is not None:
        cols.append(extra)
    return np.column_stack(cols)


def _jump(y: np.ndarray, r: np.ndarray, h: float, quadratic: bool = False,
          extra: np.ndarray | None = None) -> tuple[float, float, int]:
    """Local polynomial jump (below minus above) and HC1 SE. Triangular kernel."""
    m = np.abs(r) <= h + 1e-12
    rr = r[m]
    yy = np.asarray(y, dtype=float)[m]
    if extra is not None:
        ee = np.asarray(extra, dtype=float)[m]
        # drop rows with missing covariate in adjusted fits
        ok = np.isfinite(ee) & np.isfinite(yy)
        rr, yy, ee = rr[ok], yy[ok], ee[ok]
        ex = ee
    else:
        ok = np.isfinite(yy)
        rr, yy = rr[ok], yy[ok]
        ex = None
    n = len(yy)
    if n < 80 or np.sum(rr < 0) < 30 or np.sum(rr >= 0) < 30:
        return np.nan, np.nan, n
    x = _design(rr, quadratic, ex)
    w = np.clip(1.0 - np.abs(rr) / h, 0, None)
    # rows with zero weight do not contribute
    keep = w > 0
    x, yy, w = x[keep], yy[keep], w[keep]
    n = len(yy)
    k = x.shape[1]
    xtwx = x.T @ (x * w[:, None])
    try:
        bread = np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, n
    beta = bread @ (x.T @ (w * yy))
    resid = yy - x @ beta
    xu = x * (w * resid)[:, None]
    meat = xu.T @ xu
    # HC1 finite-sample factor
    scale = n / max(n - k, 1)
    var = bread @ meat @ bread * scale
    se = float(np.sqrt(max(var[1, 1], 0.0)))
    return float(beta[1]), se, n


def _jumps_on_index(y, d, r, h, ix, quadratic=False):
    return (
        _jump(y[ix], r[ix], h, quadratic)[0],
        _jump(d[ix], r[ix], h, quadratic)[0],
    )


def bootstrap(y, d, r, h, quadratic=False, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((n_boot, 3))
    kept = 0
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        itt, fs = _jumps_on_index(y, d, r, h, ix, quadratic)
        if not np.isfinite(itt) or not np.isfinite(fs):
            continue
        late = itt / fs if abs(fs) > 1e-6 else np.nan
        out[kept] = (itt, fs, late)
        kept += 1
    out = out[:kept]
    return out


def summarize(name: str, y, d, r, h, quadratic=False, n_boot=N_BOOT, seed=SEED) -> dict:
    itt, itt_se, n = _jump(y, r, h, quadratic)
    fs, fs_se, n_d = _jump(d, r, h, quadratic)
    f_stat = (fs / fs_se) ** 2 if fs_se and np.isfinite(fs_se) and fs_se > 0 else np.nan
    late = itt / fs if np.isfinite(fs) and abs(fs) > 1e-6 else np.nan
    log(f"  {name}: n={n} ITT={itt:.4f} FS={fs:.4f} F={f_stat:.1f} LATE={late if np.isfinite(late) else float('nan'):.4f}")
    draws = bootstrap(y, d, r, h, quadratic, n_boot, seed)
    def pct(col):
        v = draws[:, col]
        v = v[np.isfinite(v)]
        if len(v) < 100:
            return [np.nan, np.nan]
        return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    fs_draws = draws[:, 1]
    weak_boot = float(np.mean(fs_draws <= 0)) if len(fs_draws) else np.nan
    late_ok = bool(np.isfinite(f_stat) and f_stat >= 10 and weak_boot <= 0.05)
    return {
        "name": name,
        "n": int(n),
        "n_boot_kept": int(len(draws)),
        "itt": itt,
        "itt_se_hc1": itt_se,
        "itt_ci": pct(0),
        "first_stage": fs,
        "first_stage_se_hc1": fs_se,
        "first_stage_ci": pct(1),
        "f_stat": None if not np.isfinite(f_stat) else float(f_stat),
        "late": None if not np.isfinite(late) else float(late),
        "late_ci": pct(2) if late_ok else [None, None],
        "boot_share_first_stage_nonpositive": weak_boot,
        "interpret_late": late_ok,
        "quadratic": quadratic,
        "h_gdl": h,
    }


def bin_contrast(df, lo: float, cut: float, hi: float, seed: int = SEED) -> dict:
    """Difference in means, below [lo, cut) minus above [cut, hi). Bootstrap CI."""
    below = df[(df["hb_gdl"] >= lo) & (df["hb_gdl"] < cut)]
    above = df[(df["hb_gdl"] >= cut) & (df["hb_gdl"] < hi)]
    yb = below["dead_30"].to_numpy(float)
    ya = above["dead_30"].to_numpy(float)
    db = below["tx_6h"].to_numpy(float)
    da = above["tx_6h"].to_numpy(float)
    d24b = below["tx_24h"].to_numpy(float)
    d24a = above["tx_24h"].to_numpy(float)

    def diff(a, b):
        return float(a.mean() - b.mean()) if len(a) and len(b) else np.nan

    itt, fs, fs24 = diff(yb, ya), diff(db, da), diff(d24b, d24a)
    rng = np.random.default_rng(seed)
    draws = np.empty((N_BOOT, 3))
    nb, na = len(yb), len(ya)
    for i in range(N_BOOT):
        ib = rng.integers(0, nb, nb)
        ia = rng.integers(0, na, na)
        draws[i, 0] = yb[ib].mean() - ya[ia].mean()
        draws[i, 1] = db[ib].mean() - da[ia].mean()
        draws[i, 2] = d24b[ib].mean() - d24a[ia].mean()

    def pct(col):
        return [float(np.quantile(draws[:, col], 0.025)), float(np.quantile(draws[:, col], 0.975))]

    f_stat = None
    # two-sample SE for the first stage, for a comparable F statistic
    if nb > 1 and na > 1:
        se = np.sqrt(db.var(ddof=1) / nb + da.var(ddof=1) / na)
        f_stat = float((fs / se) ** 2) if se > 0 else None
    log(f"  adjacent bin [{lo},{cut}) vs [{cut},{hi}): n={nb}+{na} ITT={itt:.4f} FS6={fs:.4f} FS24={fs24:.4f}")
    return {
        "name": "adjacent_bin_6.9_vs_7.0",
        "estimator": "difference in means, not local linear; local linear is not identified at this width",
        "n_below": int(nb),
        "n_above": int(na),
        "n": int(nb + na),
        "itt": itt,
        "itt_ci": pct(0),
        "first_stage": fs,
        "first_stage_ci": pct(1),
        "first_stage_24h": fs24,
        "first_stage_24h_ci": pct(2),
        "f_stat": f_stat,
        "late": None,
        "late_ci": [None, None],
        "interpret_late": False,
        "n_boot_kept": N_BOOT,
    }


def continuity(name: str, x, r, h) -> dict:
    # missing covariate: fit on observed values only, and report missingness jump separately
    obs = np.isfinite(x)
    jump, se, n = _jump(np.where(obs, x, np.nan), r, h)
    # The _jump drops non-finite y. Missingness itself:
    miss_jump, miss_se, n_all = _jump((~obs).astype(float), r, h)
    z = jump / se if se and np.isfinite(se) and se > 0 else np.nan
    # two-sided normal p
    from math import erfc
    p = float(erfc(abs(z) / np.sqrt(2))) if np.isfinite(z) else None
    return {
        "covariate": name,
        "n_observed": int(n),
        "jump": None if not np.isfinite(jump) else float(jump),
        "se": None if not np.isfinite(se) else float(se),
        "p": p,
        "missing_jump": None if not np.isfinite(miss_jump) else float(miss_jump),
        "missing_se": None if not np.isfinite(miss_se) else float(miss_se),
        "n_all": int(n_all),
    }


def binned(hb, y, d) -> list:
    rows = []
    edges = np.round(np.arange(6.0, 8.01, 0.1), 2)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # last bin includes 8.0 only if present; index is < 8
        m = (hb >= lo) & (hb < hi + (1e-9 if hi >= 8 else 0))
        if hi >= 8:
            m = (hb >= lo) & (hb < 8.0)
        nn = int(m.sum())
        if nn == 0:
            continue
        rows.append({
            "hb_lo": float(lo),
            "hb_mid": float((lo + min(hi, 8.0)) / 2),
            "n": nn,
            "tx_6h": float(d[m].mean()),
            "dead_30": float(y[m].mean()),
        })
    return rows


def narrow_table(df_primary_source, mask) -> dict:
    sub = df_primary_source.loc[mask]
    below = sub[sub["hb_gdl"] < 7.0]
    above = sub[(sub["hb_gdl"] >= 7.0) & (sub["hb_gdl"] < 7.1)]
    # caller passes the narrow slice already split? We'll compute inside estimate.
    return {}


def _pp_annot(est: float, ci) -> str:
    """Percentage-point jump for a figure annotation. Unicode minus."""

    def one(x: float) -> str:
        v = 100.0 * float(x)
        body = f"{abs(v):.1f}"
        if v < -0.05:
            return "\u2212" + body
        if v > 0.05:
            return "+" + body
        return "0.0"

    return f"{one(est)} pp ({one(ci[0])} to {one(ci[1])})"


def make_figures(bins, primary, r, y, d, jumps=None, density: bool = True) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    blue, verm = "#0072B2", "#D55E00"
    mids = np.array([b["hb_mid"] for b in bins])
    ns = np.array([b["n"] for b in bins])
    tx = np.array([b["tx_6h"] for b in bins])
    dead = np.array([b["dead_30"] for b in bins])
    # Wilson-ish normal SE for display
    tx_se = np.sqrt(np.clip(tx * (1 - tx) / ns, 0, None))
    dead_se = np.sqrt(np.clip(dead * (1 - dead) / ns, 0, None))

    def fit_line(side_mask_r, outcome):
        h = H_PRIMARY
        m = (np.abs(r) <= h) & side_mask_r
        rr = r[m]
        yy = outcome[m]
        w = np.clip(1 - np.abs(rr) / h, 0, None)
        x = np.column_stack([np.ones(len(rr)), rr])
        xtwx = x.T @ (x * w[:, None])
        beta = np.linalg.inv(xtwx) @ (x.T @ (w * yy))
        grid = np.linspace(rr.min(), rr.max(), 50)
        return grid + CUTOFF, beta[0] + beta[1] * grid

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    panels = [
        (axes[0], tx, tx_se, d, "Transfused within 6 hours", "Proportion"),
        (axes[1], dead, dead_se, y, "Dead by 30 days", "Proportion"),
    ]
    letters = "AB"
    for ax, est, se, outcome, title, ylab in (
        (axes[0], tx, tx_se, d, "Transfused within 6 hours", "Proportion"),
        (axes[1], dead, dead_se, y, "Dead by 30 days", "Proportion"),
    ):
        ax.errorbar(
            mids, est, yerr=1.96 * se, fmt="o", ms=3.5, color="0.25",
            ecolor="0.45", elinewidth=0.6, capsize=0, lw=0, zorder=2,
        )
        for side, color in (((r < 0), blue), ((r >= 0), verm)):
            gx, gy = fit_line(side, outcome)
            ax.plot(gx, gy, color=color, lw=1.6, zorder=3)
        ax.axvline(7.0, color="0.4", lw=0.7, ls="--")
        ax.set_xlim(6.0, 8.0)
        ax.set_ylim(0, 0.75 if ax is axes[0] else 0.55)
        ax.set_xlabel("Laboratory hemoglobin, g/dL")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11, loc="left")
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].text(-0.12, 1.06, "A", transform=axes[0].transAxes, fontsize=13, fontweight="bold")
    axes[1].text(-0.12, 1.06, "B", transform=axes[1].transAxes, fontsize=13, fontweight="bold")
    if jumps is not None:
        axes[0].text(
            0.98, 0.04, _pp_annot(jumps["first_stage"], jumps["first_stage_ci"]),
            transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8, color="0.15",
        )
        axes[1].text(
            0.98, 0.04, _pp_annot(jumps["itt"], jumps["itt_ci"]),
            transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, color="0.15",
        )
    # unused
    del panels, letters
    fig.savefig(FIG / "fig1_rd.png", dpi=300)
    fig.savefig(FIG / "fig1_rd.pdf")
    plt.close()

    if not density:
        log("figure 1 written")
        return

    # density
    fig, ax = plt.subplots(figsize=(4.6, 3.3), constrained_layout=True)
    counts = ns
    ax.bar(mids, counts, width=0.08, color="#0072B2", edgecolor="none")
    ax.axvline(7.0, color="0.3", lw=0.7, ls="--")
    ax.set_xlabel("Laboratory hemoglobin, g/dL")
    ax.set_ylabel("ICU stays")
    ax.set_xlim(6.0, 8.0)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(FIG / "fig2_density.png", dpi=300)
    fig.savefig(FIG / "fig2_density.pdf")
    plt.close()
    log("figures written")


def estimate() -> None:
    import pandas as pd

    wide = pd.read_csv(OUT / "cohort_wide.csv")
    log(f"wide cohort rows: {len(wide):,}")
    # sequential exclusions
    flow = [{"step": "first adult ICU stay with laboratory Hb in [6.0, 8.0)", "n": int(len(wide))}]
    s = wide.copy()
    steps = [
        ("not elective and not same-day surgical",
         ~s["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])),
        ("no red cells in the 6 hours before the index", s["rbc_prior_6h"] == 0),
        ("no operating-room or PACU red cells within 12 hours", s["or_pacu_12h"] == 0),
        ("no high-dose vasopressor at the index time", s["high_dose_pressor"] == 0),
    ]
    # recompute masks on the shrinking frame
    s = wide
    flow_rows = [flow[0]]
    mask_elective = ~s["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])
    s1 = s.loc[mask_elective]
    flow_rows.append({"step": "not elective and not same-day surgical", "n": int(len(s1))})
    s2 = s1.loc[s1["rbc_prior_6h"] == 0]
    flow_rows.append({"step": "no red cells in the 6 hours before the index", "n": int(len(s2))})
    s3 = s2.loc[s2["or_pacu_12h"] == 0]
    flow_rows.append({"step": "no operating-room or PACU red cells within 12 hours", "n": int(len(s3))})
    eligible = s3.loc[s3["high_dose_pressor"] == 0].copy()
    flow_rows.append({"step": "no high-dose vasopressor at the index time", "n": int(len(eligible))})
    primary = eligible.loc[(eligible["hb_gdl"] >= 6.5) & (eligible["hb_gdl"] < 7.5)].copy()
    flow_rows.append({"step": "primary bandwidth, hemoglobin [6.5, 7.5)", "n": int(len(primary))})
    log("flow: " + json.dumps(flow_rows))

    # sensitivity cohorts
    keep_sameday = wide.loc[
        (wide["admission_type"] != "ELECTIVE")
        & (wide["rbc_prior_6h"] == 0)
        & (wide["or_pacu_12h"] == 0)
        & (wide["high_dose_pressor"] == 0)
        & (wide["hb_gdl"] >= 6.5) & (wide["hb_gdl"] < 7.5)
    ].copy()
    # same-day surgical was excluded in primary; keep_sameday above still excludes it
    # because admission filter only dropped ELECTIVE. Wait, primary dropped both.
    # Rebuild include-same-day from s2 logic:
    incl_sd = wide.loc[
        (wide["admission_type"] != "ELECTIVE")
        & (wide["rbc_prior_6h"] == 0)
        & (wide["or_pacu_12h"] == 0)
        & (wide["high_dose_pressor"] == 0)
        & (wide["hb_gdl"] >= 6.5) & (wide["hb_gdl"] < 7.5)
    ].copy()
    no_or_excl = wide.loc[
        ~wide["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])
        & (wide["rbc_prior_6h"] == 0)
        & (wide["high_dose_pressor"] == 0)
        & (wide["hb_gdl"] >= 6.5) & (wide["hb_gdl"] < 7.5)
    ].copy()
    prior12 = wide.loc[
        ~wide["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])
        & (wide["rbc_prior_12h"] == 0)
        & (wide["or_pacu_12h"] == 0)
        & (wide["high_dose_pressor"] == 0)
        & (wide["hb_gdl"] >= 6.5) & (wide["hb_gdl"] < 7.5)
    ].copy()

    def arrays(df):
        hb = df["hb_gdl"].to_numpy(float)
        r = hb - CUTOFF
        y = df["dead_30"].to_numpy(float)
        d6 = df["tx_6h"].to_numpy(float)
        d24 = df["tx_24h"].to_numpy(float)
        return hb, r, y, d6, d24

    hb_e, r_e, y_e, d6_e, d24_e = arrays(eligible)
    hb, r, y, d6, d24 = arrays(primary)

    log("primary models")
    primary_6 = summarize("primary_6h", y, d6, r, H_PRIMARY, seed=SEED)
    primary_24 = summarize("primary_24h", y, d24, r, H_PRIMARY, seed=SEED + 1)
    # Local linear at ±0.2 g/dL is not identified: hemoglobin is recorded to
    # 0.1 g/dL and the triangular kernel puts zero weight on the boundary,
    # leaving a single support point on the left. The prespecified narrow
    # window is therefore the adjacent-bin contrast, [6.9, 7.0) versus [7.0, 7.1).
    h02 = bin_contrast(primary, 6.9, 7.0, 7.1, seed=SEED + 2)
    # h=1 uses the wider eligible sample
    h10 = summarize("h_1.0_6h", y_e, d6_e, r_e, 1.0, seed=SEED + 3)
    donut = np.abs(hb - 7.0) >= 0.05
    donut_res = summarize("donut_6h", y[donut], d6[donut], r[donut], H_PRIMARY, seed=SEED + 4)
    quad = summarize("quadratic_6h", y, d6, r, H_PRIMARY, quadratic=True, seed=SEED + 5)
    y_dod = primary["dead_dod_30"].to_numpy(float)
    y_hosp = primary["dead_hosp_30"].to_numpy(float)
    dod_res = summarize("dod_only_6h", y_dod, d6, r, H_PRIMARY, seed=SEED + 6)
    hosp_res = summarize("hosp_only_6h", y_hosp, d6, r, H_PRIMARY, seed=SEED + 7)

    hb3, r3, y3, d63, _ = arrays(no_or_excl)
    no_or = summarize("no_or_exclusion_6h", y3, d63, r3, H_PRIMARY, seed=SEED + 9)
    hb4, r4, y4, d64, _ = arrays(prior12)
    p12 = summarize("prior_rbc_12h_6h", y4, d64, r4, H_PRIMARY, seed=SEED + 10)

    # age and sex adjusted, point estimate only plus HC1, no extra bootstrap of the ratio
    age = primary["age"].to_numpy(float)
    male = primary["male"].to_numpy(float)
    # stack as two extras by residualizing is messier; fit with a combined regression
    # implemented as sequential: pass age only and male only is not the joint model.
    # Joint model: extend _jump via a small local function here.
    def jump_adjusted(outcome):
        m = np.abs(r) <= H_PRIMARY
        rr, yy = r[m], outcome[m]
        aa, mm_ = age[m], male[m]
        below = (rr < 0).astype(float)
        x = np.column_stack([np.ones(len(rr)), below, rr, below * rr, aa, mm_])
        w = np.clip(1 - np.abs(rr) / H_PRIMARY, 0, None)
        xtwx = x.T @ (x * w[:, None])
        beta = np.linalg.inv(xtwx) @ (x.T @ (w * yy))
        resid = yy - x @ beta
        bread = np.linalg.inv(xtwx)
        xu = x * (w * resid)[:, None]
        var = bread @ (xu.T @ xu) @ bread * (len(yy) / (len(yy) - x.shape[1]))
        return float(beta[1]), float(np.sqrt(var[1, 1]))

    itt_a, itt_a_se = jump_adjusted(y)
    fs_a, fs_a_se = jump_adjusted(d6)
    adjusted = {
        "itt": itt_a, "itt_se_hc1": itt_a_se,
        "first_stage": fs_a, "first_stage_se_hc1": fs_a_se,
        "f_stat": (fs_a / fs_a_se) ** 2,
        "late": itt_a / fs_a if abs(fs_a) > 1e-6 else None,
    }
    log(f"  adjusted ITT={itt_a:.4f} FS={fs_a:.4f}")

    acs = primary["acs"].to_numpy(int) == 1
    acs_res = summarize("acs_6h", y[acs], d6[acs], r[acs], H_PRIMARY, n_boot=2000, seed=SEED + 11)
    non_acs = summarize("non_acs_6h", y[~acs], d6[~acs], r[~acs], H_PRIMARY, seed=SEED + 12)

    covariates = {
        "age": primary["age"].to_numpy(float),
        "male": primary["male"].to_numpy(float),
        "lactate": primary["lactate"].to_numpy(float),
        "creatinine": primary["creatinine"].to_numpy(float),
        "heart_rate": primary["heart_rate"].to_numpy(float),
        "map": primary["map"].to_numpy(float),
        "any_pressor": primary["any_pressor"].to_numpy(float),
        "ventilated": primary["ventilated"].to_numpy(float),
        "acs": primary["acs"].to_numpy(float),
    }
    balance = [continuity(k, v, r, H_PRIMARY) for k, v in covariates.items()]
    log("balance jumps: " + ", ".join(
        f"{b['covariate']}={b['jump']}" for b in balance
    ))

    # descriptive narrow window [6.9, 7.1)
    def side_stats(df):
        def mean_sd(series):
            x = series.to_numpy(float)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                return None, None, 0
            return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, int(len(x))
        out = {"n": int(len(df))}
        for col, label in [
            ("age", "age"), ("male", "male"), ("tx_6h", "tx_6h"), ("tx_24h", "tx_24h"),
            ("dead_30", "dead_30"), ("dead_dod_30", "dead_dod_30"),
            ("dead_hosp_30", "dead_hosp_30"), ("lactate", "lactate"),
            ("creatinine", "creatinine"), ("heart_rate", "heart_rate"),
            ("map", "map"), ("any_pressor", "any_pressor"),
            ("ventilated", "ventilated"), ("acs", "acs"),
            ("tx_6h_ml", "tx_6h_ml"), ("hb_gdl", "hb_gdl"),
        ]:
            mu, sd, nobs = mean_sd(df[col])
            out[label] = {"mean": mu, "sd": sd, "n": nobs}
        return out

    below = primary[(primary["hb_gdl"] >= 6.9) & (primary["hb_gdl"] < 7.0)]
    above = primary[(primary["hb_gdl"] >= 7.0) & (primary["hb_gdl"] < 7.1)]
    narrow = {"below_6.9_to_7.0": side_stats(below), "above_7.0_to_7.1": side_stats(above)}

    # heaping
    n_exact_7 = int(np.sum(np.abs(hb - 7.0) < 0.05))
    n_69 = int(np.sum((hb >= 6.9) & (hb < 7.0)))
    n_71 = int(np.sum((hb >= 7.1) & (hb < 7.2)))

    bins = binned(hb_e, y_e, d6_e)
    make_figures(bins, primary, r, y, d6, jumps={
        "first_stage": primary_6["first_stage"],
        "first_stage_ci": primary_6["first_stage_ci"],
        "itt": primary_6["itt"],
        "itt_ci": primary_6["itt_ci"],
    })

    # admission mix and dose
    adm = (
        primary["admission_type"].value_counts(normalize=False).to_dict()
    )
    con = duckdb.connect()
    stays = con.execute(
        f"SELECT stay_id, outtime FROM read_csv_auto('{DATA}/icu/icustays.csv.gz')"
    ).fetchdf()
    con.close()
    timed = primary.merge(stays, on="stay_id", how="left")
    timed["index_time"] = pd.to_datetime(timed["index_time"])
    timed["outtime"] = pd.to_datetime(timed["outtime"])
    hours_left = (timed["outtime"] - timed["index_time"]).dt.total_seconds() / 3600
    n_left_6h = int((hours_left < 6).sum())
    n_left_24h = int((hours_left < 24).sum())
    result = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "cutoff_gdl": CUTOFF,
        "primary_bandwidth_gdl": H_PRIMARY,
        "flow": flow_rows,
        "n_eligible_6_to_8": int(len(eligible)),
        "n_primary": int(len(primary)),
        "n_left_icu_within_6h": n_left_6h,
        "n_left_icu_within_24h": n_left_24h,
        "n_below_primary": int((primary["hb_gdl"] < 7).sum()),
        "n_above_primary": int((primary["hb_gdl"] >= 7).sum()),
        "n_exact_7": n_exact_7,
        "n_bin_6.9": n_69,
        "n_bin_7.1": n_71,
        "dead_30_primary": float(primary["dead_30"].mean()),
        "tx_6h_primary": float(primary["tx_6h"].mean()),
        "tx_24h_primary": float(primary["tx_24h"].mean()),
        "acs_n": int(primary["acs"].sum()),
        "acs_share": float(primary["acs"].mean()),
        "high_norepi_share_of_excluded": None,
        "admission_type_counts": {str(k): int(v) for k, v in adm.items()},
        "primary_6h": primary_6,
        "primary_24h": primary_24,
        "sensitivity": {
            "h_0.2": h02,
            "h_1.0": h10,
            "donut": donut_res,
            "quadratic": quad,
            "dod_only": dod_res,
            "hosp_only": hosp_res,
            "include_same_day_surgical": None,
            "no_or_pacu_exclusion": no_or,
            "prior_transfusion_ban_12h": p12,
            "age_sex_adjusted_hc1": adjusted,
            "acs": acs_res,
            "non_acs": non_acs,
        },
        "balance": balance,
        "narrow_window": narrow,
        "bins": bins,
        "definitions": {
            "hemoglobin": "itemid 51222, g/dL, first value in [6.0, 8.0) during the first adult ICU stay",
            "treatment_6h": "itemid 225168 started in (index, index+6h], amount>0, not Rewritten",
            "outcome": "dod on or before index date + 30 days, or deathtime within 30 days",
            "high_dose_pressor": "norepinephrine >=0.2 mcg/kg/min, or any epinephrine, or any vasopressin, infusion covering the index time",
        },
    }
    # fix include_same_day: the frame incl_sd still excluded same-day surgical.
    # Rebuild properly and replace that sensitivity.
    same = wide.loc[
        (wide["admission_type"] != "ELECTIVE")
        & (wide["rbc_prior_6h"] == 0)
        & (wide["or_pacu_12h"] == 0)
        & (wide["high_dose_pressor"] == 0)
        & (wide["hb_gdl"] >= 6.5) & (wide["hb_gdl"] < 7.5)
    ]
    # This INCLUDES same-day surgical because only ELECTIVE is dropped.
    # Primary excluded both. Confirm same-day count.
    result["n_include_same_day"] = int(len(same))
    result["n_same_day_in_that_set"] = int((same["admission_type"] == "SURGICAL SAME DAY ADMISSION").sum())
    if len(same) != len(primary):
        log("re-estimating include-same-day on the corrected cohort")
        hb_s, r_s, y_s, d_s, _ = arrays(same)
        result["sensitivity"]["include_same_day_surgical"] = summarize(
            "include_same_day_6h", y_s, d_s, r_s, H_PRIMARY, seed=SEED + 8
        )
    else:
        log("WARNING: same-day cohort equals primary; check admission types")

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    with open(OUT / "results.json", "w") as f:
        json.dump(conv(result), f, indent=2)
    primary.to_csv(OUT / "cohort_primary.csv", index=False)
    log(f"wrote {OUT / 'results.json'}")


def main() -> None:
    cohort_path = OUT / "cohort_wide.csv"
    if not cohort_path.exists():
        build_cohort()
    else:
        log(f"using existing {cohort_path}")
    estimate()


if __name__ == "__main__":
    main()
