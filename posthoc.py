#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-hoc checks for the locked 7.0 g/dL regression discontinuity.

Does not refit the primary bootstrap and does not write results.json.
Every estimate written here was computed after the primary result was locked.

Added checks
------------
1. Continuity of blood-gas hemoglobin (lab item 50811) and bedside chart
   hemoglobin (chart item 220228): any in-range value in [index-6h, index],
   and the last in-range value among stays that have one. Neither item
   replaces laboratory hemoglobin 51222.
2. Local-linear jumps in packed red-cell volume (mL) at 6 hours and at
   24 hours. Descriptive. Not a new first stage for a ratio.
3. Cumulative incidence of the first intensive care packed red-cell
   transfusion through 24 hours in the adjacent bins 6.9 and 7.0 g/dL,
   censored at ICU discharge. Ward transfusions are not in the record.
4. Continuity of a pre-index troponin T measurement (item 51003, last
   value in [index-24h, index]), and mortality and 6-hour transfusion
   jumps in the elevated and not-elevated groups. Elevated means the last
   value is greater than 0.01 ng/mL. Unmeasured stays count as not
   elevated. This is myocardial injury, not acute coronary syndrome.
   No ratio is formed in either group.
5. Honest confidence intervals for the locked mortality jump and the
   locked 6-hour transfusion jump, under a bound on the second derivative
   (Kolesár and Rothe, AER 2018). Standard errors are not clustered by
   the recorded hemoglobin value.

Bootstrap seed block: 20261209 + 20, plus one for each bootstrapped jump.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

import analysis

DATA = analysis.DATA
ROOT = analysis.ROOT
OUT = analysis.OUT
FIG = analysis.FIG
H = analysis.H_PRIMARY
CUTOFF = analysis.CUTOFF
N_BOOT = analysis.N_BOOT
SEED0 = analysis.SEED + 20
TNT_URL = 0.01  # ng/mL, Troponin T item 51003

STAY_CSV = OUT / "posthoc_stay.csv"
JSON_PATH = OUT / "posthoc.json"


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def honest_halfwidth(se: float, bias_bound: float) -> float:
    """Smallest half-width with 95% coverage for |bias| <= bias_bound.

    Solves Phi((chi - B) / se) - Phi((-chi - B) / se) = 0.95.
    The interval is centered at the point estimate. It is not bias-corrected.
    """
    if not np.isfinite(se) or se <= 0 or not np.isfinite(bias_bound) or bias_bound < 0:
        return float("nan")
    z95 = 1.959963984540054  # Phi(z) - Phi(-z) = 0.95

    def coverage_gap(chi: float) -> float:
        return (
            _phi((chi - bias_bound) / se)
            - _phi((-chi - bias_bound) / se)
            - 0.95
        )

    lo = z95 * se
    hi = bias_bound + 4.0 * se + z95 * se
    if coverage_gap(hi) < 0:
        hi = bias_bound + 20.0 * se
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if coverage_gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _side_intercept(g: np.ndarray, r: np.ndarray, h: float) -> float:
    """Triangular-kernel local-linear intercept at 0, one side only."""
    w = np.clip(1.0 - np.abs(r) / h, 0, None)
    keep = w > 0
    rr = np.asarray(r, dtype=float)[keep]
    gg = np.asarray(g, dtype=float)[keep]
    ww = w[keep]
    if len(rr) < 2 or np.unique(rr).size < 2:
        return float("nan")
    x = np.column_stack([np.ones(len(rr)), rr])
    beta = np.linalg.solve(x.T @ (x * ww[:, None]), x.T @ (ww * gg))
    return float(beta[0])


def curvature_factors(r: np.ndarray, h: float) -> dict:
    """Worst-case jump bias is (M/2) * (|I_below(r^2)| + |I_above(r^2)|).

    One-sided local linear is exactly unbiased for linear functions.
    Opposite signs of curvature are allowed on the two sides.
    """
    below = r[(r < 0) & (np.abs(r) <= h + 1e-12)]
    above = r[(r >= 0) & (np.abs(r) <= h + 1e-12)]
    ib = _side_intercept(below ** 2, below, h)
    ia = _side_intercept(above ** 2, above, h)
    return {
        "I_r2_below": ib,
        "I_r2_above": ia,
        "abs_sum": abs(ib) + abs(ia),
        "n_below": int(np.sum(np.abs(below) < h - 1e-12)),
        "n_above": int(np.sum(np.abs(above) < h - 1e-12)),
        "support_below": [float(v) for v in sorted(np.unique(np.round(below[np.abs(below) < h - 1e-12], 5)))],
        "support_above": [float(v) for v in sorted(np.unique(np.round(above[np.abs(above) < h - 1e-12], 5)))],
    }


def bias_bound(abs_sum: float, second_derivative_bound: float) -> float:
    return 0.5 * second_derivative_bound * abs_sum


def _unit_tests() -> None:
    rng = np.random.default_rng(0)
    r_below = np.repeat(-np.array([0.1, 0.2, 0.3, 0.4]), 40)
    y_lin = 0.2 + 0.5 * r_below
    got = _side_intercept(y_lin, r_below, 0.5)
    if abs(got - 0.2) > 1e-8:
        raise SystemExit(f"linear intercept test failed: {got}")
    r_above = np.repeat(np.array([0.0, 0.1, 0.2, 0.3, 0.4]), 40)
    y_lin_a = 0.2 + 0.5 * r_above
    got_a = _side_intercept(y_lin_a, r_above, 0.5)
    if abs(got_a - 0.2) > 1e-8:
        raise SystemExit(f"linear intercept test failed on the right: {got_a}")

    # A pure jump of 0.05 on top of a continuous linear function.
    r = np.concatenate([r_below, r_above])
    y = 0.2 + 0.5 * r + 0.05 * (r < 0)
    jump, se, n = analysis._jump(y, r, 0.5)
    if abs(jump - 0.05) > 1e-8 or n < 80:
        raise SystemExit(f"jump recovery test failed: {jump} n={n}")
    del se

    factors = curvature_factors(r, 0.5)
    if not np.isfinite(factors["abs_sum"]) or factors["abs_sum"] <= 0:
        raise SystemExit(f"r^2 bias factor was not positive: {factors}")

    se0 = 0.04
    hw0 = honest_halfwidth(se0, 0.0)
    if abs(hw0 / se0 - 1.959963984540054) > 1e-3:
        raise SystemExit(f"B=0 half-width is not 1.96 se: {hw0}")
    hw_big = honest_halfwidth(se0, 10 * se0)
    target = 10 * se0 + 1.6448536269514722 * se0
    if abs(hw_big - target) / se0 > 0.05:
        raise SystemExit(f"large-bias half-width is off: {hw_big} vs {target}")
    # The solved half-width must sit on the 0.95 coverage contour.
    for B in (0.0, 0.02, 0.15):
        chi = honest_halfwidth(se0, B)
        cov = _phi((chi - B) / se0) - _phi((-chi - B) / se0)
        if abs(cov - 0.95) > 1e-4:
            raise SystemExit(f"coverage equation failed at B={B}: {cov}")
    # Same-sign quadratic jump is inside the opposite-sign bound.
    m = 0.5 * 1.0 * r ** 2
    jb, _, _ = analysis._jump(m, r, 0.5)
    bound = bias_bound(factors["abs_sum"], 1.0)
    if abs(jb) - bound > 1e-8:
        raise SystemExit(f"same-sign quadratic jump {jb} exceeded bound {bound}")
    del rng


def _conv(o):
    if isinstance(o, dict):
        return {k: _conv(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_conv(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _pct(draws: np.ndarray) -> list:
    v = draws[np.isfinite(draws)]
    if len(v) < 100:
        return [None, None]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def boot_jump(y: np.ndarray, r: np.ndarray, h: float, seed: int) -> dict:
    point, se, n = analysis._jump(y, r, h)
    rng = np.random.default_rng(seed)
    n_obs = len(y)
    draws = np.empty(N_BOOT)
    kept = 0
    for _ in range(N_BOOT):
        ix = rng.integers(0, n_obs, n_obs)
        j, _, _ = analysis._jump(y[ix], r[ix], h)
        if np.isfinite(j):
            draws[kept] = j
            kept += 1
    return {
        "jump": None if not np.isfinite(point) else float(point),
        "se_hc1": None if not np.isfinite(se) else float(se),
        "n": int(n),
        "ci": _pct(draws[:kept]),
        "n_boot_kept": int(kept),
        "seed": int(seed),
        "estimable": bool(np.isfinite(point) and kept >= 100),
    }


def positive_weight_counts(r: np.ndarray, h: float = H) -> dict:
    w = np.clip(1.0 - np.abs(r) / h, 0, None)
    pos = w > 0
    return {
        "n_bandwidth": int(len(r)),
        "n_positive_weight": int(pos.sum()),
        "n_below": int(np.sum(pos & (r < 0))),
        "n_above": int(np.sum(pos & (r >= 0))),
    }


def extract_stay_table(primary: pd.DataFrame) -> pd.DataFrame:
    if STAY_CSV.exists():
        got = pd.read_csv(STAY_CSV)
        need = {
            "stay_id", "bg_any", "bg_hb", "bg_oor", "chart_any", "chart_hb",
            "chart_oor", "tnt_measured", "tnt_last", "tx_24h_ml",
            "hours_to_first_tx", "hours_icu",
        }
        if need.issubset(got.columns) and len(got) == len(primary):
            analysis.log(f"using existing {STAY_CSV}")
            return got
        analysis.log(f"{STAY_CSV} is incomplete; rebuilding")

    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    primary_path = OUT / "cohort_primary.csv"
    analysis.log("indexing the primary bandwidth stays")
    con.execute(
        f"""
        CREATE TABLE stays AS
        SELECT stay_id, hadm_id,
               CAST(index_time AS TIMESTAMP) AS index_time
        FROM read_csv_auto('{primary_path}')
        """
    )
    n_stay = con.execute("SELECT COUNT(*), COUNT(DISTINCT stay_id), COUNT(DISTINCT hadm_id) FROM stays").fetchone()
    analysis.log(f"stays, distinct stay_id, distinct hadm_id: {n_stay}")
    if n_stay[0] != n_stay[1] or n_stay[0] != n_stay[2]:
        raise SystemExit(f"primary stay or admission ids are not unique: {n_stay}")

    con.execute(
        f"""
        CREATE TABLE icu AS
        SELECT stay_id, CAST(outtime AS TIMESTAMP) AS outtime
        FROM read_csv_auto('{DATA}/icu/icustays.csv.gz')
        """
    )

    analysis.log("labevents items 50811, 51002, 51003, 52642")
    con.execute(
        f"""
        CREATE TABLE labs AS
        SELECT l.hadm_id, l.itemid, CAST(l.charttime AS TIMESTAMP) AS charttime,
               l.valuenum, l.valueuom, l.ref_range_upper
        FROM read_csv_auto('{DATA}/hosp/labevents.csv.gz') l
        SEMI JOIN stays s ON l.hadm_id = s.hadm_id
        WHERE l.itemid IN (50811, 51002, 51003, 52642)
          AND l.valuenum IS NOT NULL
        """
    )
    counts = con.execute(
        """
        SELECT itemid, valueuom, COUNT(*) n,
               MIN(valuenum) lo, MEDIAN(valuenum) med, MAX(valuenum) hi
        FROM labs GROUP BY 1, 2 ORDER BY 1, 3 DESC
        """
    ).fetchall()
    analysis.log(f"matched lab rows: {counts}")
    tnt_ref = con.execute(
        """
        SELECT ref_range_upper, COUNT(*) n
        FROM labs WHERE itemid = 51003
        GROUP BY 1 ORDER BY n DESC LIMIT 8
        """
    ).fetchall()
    analysis.log(f"troponin T ref_range_upper: {tnt_ref}")
    rare = con.execute(
        """
        SELECT itemid, COUNT(*) n FROM labs
        WHERE itemid IN (51002, 52642) GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    analysis.log(f"troponin I numeric rows inside these admissions: {rare}")

    analysis.log("chartevents hemoglobin 220228")
    con.execute(
        f"""
        CREATE TABLE chart AS
        SELECT c.stay_id, CAST(c.charttime AS TIMESTAMP) AS charttime,
               c.valuenum, c.valueuom
        FROM read_csv_auto('{DATA}/icu/chartevents.csv.gz') c
        SEMI JOIN stays s ON c.stay_id = s.stay_id
        WHERE c.itemid = 220228
          AND c.valuenum IS NOT NULL
        """
    )
    chart_uom = con.execute(
        """
        SELECT valueuom, COUNT(*) n, MEDIAN(valuenum) med
        FROM chart GROUP BY 1 ORDER BY n DESC LIMIT 6
        """
    ).fetchall()
    analysis.log(f"chart hemoglobin units: {chart_uom}")

    analysis.log("inputevents packed red cells 225168")
    con.execute(
        f"""
        CREATE TABLE rbc AS
        SELECT f.stay_id, CAST(f.starttime AS TIMESTAMP) AS starttime,
               f.amount, f.amountuom
        FROM read_csv_auto('{DATA}/icu/inputevents.csv.gz') f
        SEMI JOIN stays s ON f.stay_id = s.stay_id
        WHERE f.itemid = 225168
          AND f.amount > 0
          AND COALESCE(f.statusdescription, '') <> 'Rewritten'
        """
    )
    amount_uom = con.execute(
        """
        SELECT amountuom, COUNT(*) n, MEDIAN(amount) med
        FROM rbc GROUP BY 1 ORDER BY n DESC LIMIT 6
        """
    ).fetchall()
    analysis.log(f"RBC amount units: {amount_uom}")
    if not amount_uom or str(amount_uom[0][0]).lower() != "ml":
        raise SystemExit(f"packed red-cell amount is not in mL: {amount_uom}")
    if amount_uom[0][2] is None or float(amount_uom[0][2]) < 20:
        raise SystemExit(f"packed red-cell amounts do not look like milliliters: {amount_uom}")

    analysis.log("collapsing to one row per stay")
    frame = con.execute(
        """
        WITH bg_last AS (
          SELECT stay_id, valuenum AS bg_hb FROM (
            SELECT s.stay_id, l.valuenum,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.stay_id
                     ORDER BY l.charttime DESC, l.valuenum DESC
                   ) AS rn
            FROM stays s
            JOIN labs l ON s.hadm_id = l.hadm_id
            WHERE l.itemid = 50811
              AND l.valuenum BETWEEN 3 AND 20
              AND l.charttime BETWEEN s.index_time - INTERVAL '6 hours' AND s.index_time
          ) q WHERE rn = 1
        ),
        bg_flag AS (
          SELECT s.stay_id,
                 MAX(CASE WHEN l.valuenum BETWEEN 3 AND 20 THEN 1 ELSE 0 END) AS bg_any,
                 MAX(CASE WHEN l.valuenum NOT BETWEEN 3 AND 20 THEN 1 ELSE 0 END) AS bg_oor
          FROM stays s
          JOIN labs l ON s.hadm_id = l.hadm_id
          WHERE l.itemid = 50811
            AND l.charttime BETWEEN s.index_time - INTERVAL '6 hours' AND s.index_time
          GROUP BY s.stay_id
        ),
        ch_last AS (
          SELECT stay_id, valuenum AS chart_hb FROM (
            SELECT s.stay_id, c.valuenum,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.stay_id
                     ORDER BY c.charttime DESC, c.valuenum DESC
                   ) AS rn
            FROM stays s
            JOIN chart c ON s.stay_id = c.stay_id
            WHERE c.valuenum BETWEEN 3 AND 20
              AND lower(COALESCE(c.valueuom, 'g/dl')) IN ('g/dl', 'g/dl ')
              AND c.charttime BETWEEN s.index_time - INTERVAL '6 hours' AND s.index_time
          ) q WHERE rn = 1
        ),
        ch_flag AS (
          SELECT s.stay_id,
                 MAX(CASE WHEN c.valuenum BETWEEN 3 AND 20
                           AND lower(COALESCE(c.valueuom, 'g/dl')) IN ('g/dl', 'g/dl ')
                          THEN 1 ELSE 0 END) AS chart_any,
                 MAX(CASE WHEN c.valuenum NOT BETWEEN 3 AND 20 THEN 1 ELSE 0 END) AS chart_oor
          FROM stays s
          JOIN chart c ON s.stay_id = c.stay_id
          WHERE c.charttime BETWEEN s.index_time - INTERVAL '6 hours' AND s.index_time
          GROUP BY s.stay_id
        ),
        tnt_last AS (
          SELECT stay_id, valuenum AS tnt_last FROM (
            SELECT s.stay_id, l.valuenum,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.stay_id
                     ORDER BY l.charttime DESC, l.valuenum DESC
                   ) AS rn
            FROM stays s
            JOIN labs l ON s.hadm_id = l.hadm_id
            WHERE l.itemid = 51003
              AND l.charttime BETWEEN s.index_time - INTERVAL '24 hours' AND s.index_time
          ) q WHERE rn = 1
        ),
        rbc_agg AS (
          SELECT s.stay_id,
                 COALESCE(SUM(CASE
                   WHEN f.starttime >= s.index_time
                    AND f.starttime <= s.index_time + INTERVAL '24 hours'
                    AND f.starttime <= i.outtime
                   THEN f.amount ELSE 0 END), 0) AS tx_24h_ml,
                 MIN(CASE
                   WHEN f.starttime >= s.index_time AND f.starttime <= i.outtime
                   THEN f.starttime END) AS first_tx
          FROM stays s
          JOIN icu i ON s.stay_id = i.stay_id
          LEFT JOIN rbc f ON s.stay_id = f.stay_id
          GROUP BY s.stay_id
        )
        SELECT s.stay_id,
               COALESCE(bf.bg_any, 0) AS bg_any,
               bl.bg_hb,
               COALESCE(bf.bg_oor, 0) AS bg_oor,
               COALESCE(cf.chart_any, 0) AS chart_any,
               cl.chart_hb,
               COALESCE(cf.chart_oor, 0) AS chart_oor,
               CASE WHEN tn.tnt_last IS NOT NULL THEN 1 ELSE 0 END AS tnt_measured,
               tn.tnt_last,
               COALESCE(ra.tx_24h_ml, 0) AS tx_24h_ml,
               CASE WHEN ra.first_tx IS NOT NULL
                    THEN (epoch(ra.first_tx) - epoch(s.index_time)) / 3600.0
               END AS hours_to_first_tx,
               (epoch(i.outtime) - epoch(s.index_time)) / 3600.0 AS hours_icu
        FROM stays s
        JOIN icu i ON s.stay_id = i.stay_id
        LEFT JOIN bg_last bl ON s.stay_id = bl.stay_id
        LEFT JOIN bg_flag bf ON s.stay_id = bf.stay_id
        LEFT JOIN ch_last cl ON s.stay_id = cl.stay_id
        LEFT JOIN ch_flag cf ON s.stay_id = cf.stay_id
        LEFT JOIN tnt_last tn ON s.stay_id = tn.stay_id
        LEFT JOIN rbc_agg ra ON s.stay_id = ra.stay_id
        ORDER BY s.stay_id
        """
    ).fetchdf()
    con.close()
    if len(frame) != len(primary):
        raise SystemExit(f"extract rows {len(frame)} != primary rows {len(primary)}")
    frame.to_csv(STAY_CSV, index=False)
    analysis.log(f"wrote {STAY_CSV}")
    meta = {
        "lab_item_summaries": [list(map(_jsonable, row)) for row in counts],
        "troponin_t_ref_range_upper": [list(map(_jsonable, row)) for row in tnt_ref],
        "troponin_i_numeric_in_these_admissions": [list(map(_jsonable, row)) for row in rare],
        "chart_valueuom": [list(map(_jsonable, row)) for row in chart_uom],
        "rbc_amountuom": [list(map(_jsonable, row)) for row in amount_uom],
    }
    (OUT / "posthoc_extract_meta.json").write_text(json.dumps(meta, indent=2))
    return frame


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def _quad_curvature(r: np.ndarray, y: np.ndarray) -> dict:
    """OLS of y on 1, r, r^2. Returns m'' = 2c and an HC1 SE."""
    ok = np.isfinite(r) & np.isfinite(y)
    rr, yy = r[ok], y[ok]
    n = int(len(yy))
    if n < 80:
        return {"n": n, "m_second": None, "se": None}
    x = np.column_stack([np.ones(n), rr, rr ** 2])
    beta = np.linalg.lstsq(x, yy, rcond=None)[0]
    resid = yy - x @ beta
    bread = np.linalg.inv(x.T @ x)
    xu = x * resid[:, None]
    var = bread @ (xu.T @ xu) @ bread * (n / (n - 3))
    m2 = float(2.0 * beta[2])
    se = float(2.0 * math.sqrt(max(var[2, 2], 0.0)))
    return {"n": n, "m_second": m2, "se": se}


def _second_differences(bins: list, key: str, min_n: int) -> dict:
    """Absolute second differences of bin means, away from the cutoff."""
    lo = np.array([b["hb_lo"] for b in bins], dtype=float)
    mid = np.array([b["hb_mid"] for b in bins], dtype=float)
    nn = np.array([b["n"] for b in bins], dtype=int)
    yy = np.array([b[key] for b in bins], dtype=float)
    forbidden = {6.8, 6.9, 7.0, 7.1}
    rows = []
    for i in range(1, len(bins) - 1):
        trio = {round(lo[i - 1], 1), round(lo[i], 1), round(lo[i + 1], 1)}
        if trio & forbidden:
            continue
        if nn[i - 1] < min_n or nn[i] < min_n or nn[i + 1] < min_n:
            continue
        delta = mid[i + 1] - mid[i]
        delta_l = mid[i] - mid[i - 1]
        if abs(delta - 0.1) > 1e-6 or abs(delta_l - 0.1) > 1e-6:
            continue
        d2 = (yy[i + 1] - 2 * yy[i] + yy[i - 1]) / (0.1 ** 2)
        # rough SE, treating bin means as independent
        def se_mean(j):
            p = min(max(yy[j], 1e-6), 1 - 1e-6)
            return math.sqrt(p * (1 - p) / nn[j])
        se = math.sqrt(se_mean(i - 1) ** 2 + 4 * se_mean(i) ** 2 + se_mean(i + 1) ** 2) / 0.01
        rows.append({
            "center_hb": float(lo[i]),
            "second_difference": float(d2),
            "se": float(se),
            "n": [int(nn[i - 1]), int(nn[i]), int(nn[i + 1])],
        })
    abs_d = np.array([abs(row["second_difference"]) for row in rows], dtype=float)
    return {
        "min_n": min_n,
        "n_triples": len(rows),
        "triples": rows,
        "p90_abs": None if len(abs_d) == 0 else float(np.quantile(abs_d, 0.9)),
        "max_abs": None if len(abs_d) == 0 else float(np.max(abs_d)),
        "median_se": None if not rows else float(np.median([row["se"] for row in rows])),
    }


def km_risk(time: np.ndarray, event: np.ndarray, t_query: float) -> dict:
    """Cumulative incidence at t_query. Greenwood SE. Events precede ties with censoring."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    ok = np.isfinite(time) & (time >= 0)
    time, event = time[ok], event[ok]
    # Sort by time, events before censorings at the same time.
    order = np.lexsort((1 - event, time))
    time, event = time[order], event[order]
    n = len(time)
    survival = 1.0
    green = 0.0
    i = 0
    while i < n and time[i] <= t_query + 1e-9:
        t = time[i]
        j = i + 1
        while j < n and time[j] == t:
            j += 1
        d = int(event[i:j].sum())
        n_risk = n - i
        if d > 0 and n_risk > 0:
            survival *= 1.0 - d / n_risk
            if n_risk > d:
                green += d / (n_risk * (n_risk - d))
            else:
                green = float("inf")
        i = j
    var = (survival ** 2) * green
    se = math.sqrt(var) if math.isfinite(var) else float("nan")
    at_risk = int(np.sum(time >= t_query - 1e-12))
    return {
        "risk": float(1.0 - survival),
        "se": None if not math.isfinite(se) else float(se),
        "n": int(n),
        "n_at_risk": at_risk,
    }


def km_curve(time: np.ndarray, event: np.ndarray, horizon: float = 24.0) -> tuple[np.ndarray, np.ndarray]:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    ok = np.isfinite(time) & (time >= 0)
    time, event = time[ok], event[ok]
    order = np.lexsort((1 - event, time))
    time, event = time[order], event[order]
    n = len(time)
    grid = [0.0]
    risk = [0.0]
    survival = 1.0
    i = 0
    while i < n and time[i] <= horizon + 1e-9:
        t = time[i]
        j = i + 1
        while j < n and time[j] == t:
            j += 1
        d = int(event[i:j].sum())
        n_risk = n - i
        if d > 0 and n_risk > 0:
            survival *= 1.0 - d / n_risk
        grid.append(float(min(t, horizon)))
        risk.append(float(1.0 - survival))
        i = j
    if grid[-1] < horizon:
        grid.append(horizon)
        risk.append(risk[-1])
    return np.array(grid), np.array(risk)


def _followup(hours_icu: np.ndarray, hours_tx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Time to first ICU transfusion, censored at ICU discharge."""
    icu = np.asarray(hours_icu, dtype=float)
    tx = np.asarray(hours_tx, dtype=float)
    event = np.isfinite(tx) & (tx <= icu + 1e-9)
    time = np.where(event, tx, icu)
    return time, event.astype(int)


def forest_figure(locked: dict) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    sens = locked["sensitivity"]
    rows = [
        ("Adjacent bins, 6.9 vs 7.0", sens["h_0.2"], False),
        ("Bandwidth 1.0 g/dL", sens["h_1.0"], False),
        ("Donut, excluding 7.0", sens["donut"], False),
        ("Local quadratic", sens["quadratic"], False),
        ("Date of death only", sens["dod_only"], False),
        ("In-hospital death only", sens["hosp_only"], False),
        ("Include same-day surgical", sens["include_same_day_surgical"], False),
        ("No operating-room exclusion", sens["no_or_pacu_exclusion"], False),
        ("Pre-index ban 12 hours", sens["prior_transfusion_ban_12h"], False),
        ("Age and sex in the model", sens["age_sex_adjusted_hc1"], True),
        ("Acute coronary syndrome", sens["acs"], False),
        ("No acute coronary syndrome", sens["non_acs"], False),
    ]
    labels, est, lo, hi, model_based = [], [], [], [], []
    for label, row, is_model in rows:
        e = 100 * row["itt"]
        if is_model:
            z = 1.959963984540054
            a = 100 * (row["itt"] - z * row["itt_se_hc1"])
            b = 100 * (row["itt"] + z * row["itt_se_hc1"])
        else:
            a = 100 * row["itt_ci"][0]
            b = 100 * row["itt_ci"][1]
        labels.append(label)
        est.append(e)
        lo.append(a)
        hi.append(b)
        model_based.append(is_model)
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    for yi, e, a, b, model in zip(y, est, lo, hi, model_based):
        ax.plot([a, b], [yi, yi], color="#0072B2", lw=1.2, zorder=2)
        ax.plot(e, yi, marker="s" if model else "o", color="#0072B2", ms=4.5, zorder=3)
    ax.axvline(0, color="0.35", lw=0.7)
    primary = 100 * locked["primary_6h"]["itt"]
    ax.axvline(primary, color="#D55E00", lw=0.7, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("30-day mortality jump, percentage points", fontsize=9)
    ax.set_xlim(-22, 38)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Prespecified sensitivities", fontsize=11, loc="left")
    fig.savefig(FIG / "fig3_forest.png", dpi=300)
    fig.savefig(FIG / "fig3_forest.pdf")
    plt.close()
    analysis.log("forest written")


def cumulative_figure(curves: dict, diffs: dict) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(4.8, 3.5), constrained_layout=True)
    for key, color, label in (
        ("below", "#0072B2", "6.9 g/dL"),
        ("above", "#D55E00", "7.0 g/dL"),
    ):
        t, risk = curves[key]
        ax.step(t, risk, where="post", color=color, lw=1.6, label=label)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("Hours after the index hemoglobin", fontsize=9)
    ax.set_ylabel("Cumulative incidence", fontsize=9)
    ax.set_title("First intensive care transfusion", fontsize=11, loc="left")
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    d6 = diffs["h6"]["diff"]
    d24 = diffs["h24"]["diff"]
    ax.text(
        0.02, 0.98,
        f"6 h  {analysis._pp_annot(d6, diffs['h6']['ci']).replace(' pp', '')}\n"
        f"24 h {analysis._pp_annot(d24, diffs['h24']['ci']).replace(' pp', '')}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8, color="0.15",
    )
    fig.savefig(FIG / "fig4_cumulative.png", dpi=300)
    fig.savefig(FIG / "fig4_cumulative.pdf")
    plt.close()
    analysis.log("cumulative curve written")


def _diff_ci(a: dict, b: dict) -> dict:
    diff = a["risk"] - b["risk"]
    if a["se"] is None or b["se"] is None:
        return {"diff": diff, "se": None, "ci": [None, None]}
    se = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
    z = 1.959963984540054
    return {"diff": diff, "se": se, "ci": [diff - z * se, diff + z * se]}


def empirical_curvature(locked_bins: list) -> dict:
    wide = pd.read_csv(OUT / "cohort_wide.csv")
    eligible = wide.loc[
        ~wide["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])
        & (wide["rbc_prior_6h"] == 0)
        & (wide["or_pacu_12h"] == 0)
        & (wide["high_dose_pressor"] == 0)
    ].copy()
    if len(eligible) != 9471:
        raise SystemExit(f"eligible recount is {len(eligible)}, expected 9471")
    hb = eligible["hb_gdl"].to_numpy(float)
    r = hb - CUTOFF
    out = {}
    for name, y in (
        ("mortality", eligible["dead_30"].to_numpy(float)),
        ("transfusion_6h", eligible["tx_6h"].to_numpy(float)),
    ):
        below = (hb >= 6.0) & (hb <= 6.7)
        above = (hb >= 7.3) & (hb < 8.0)
        quad = {
            "below_|r|_0.3_to_1.0": _quad_curvature(r[below], y[below]),
            "above_|r|_0.3_to_1.0": _quad_curvature(r[above], y[above]),
        }
        secs = []
        for min_n in (100, 50):
            sec = _second_differences(locked_bins, "dead_30" if name == "mortality" else "tx_6h", min_n)
            secs.append(sec)
            if sec["n_triples"] >= 4:
                break
        out[name] = {"quadratic": quad, "second_differences": secs[-1] if secs else None}
    return out


def honest_block(point: float, se: float, abs_sum: float, m_values: list) -> list:
    rows = []
    for M, source in m_values:
        if M is None or not np.isfinite(M) or M < 0:
            continue
        B = bias_bound(abs_sum, float(M))
        half = honest_halfwidth(se, B)
        rows.append({
            "M": float(M),
            "source": source,
            "bias_bound": B,
            "halfwidth": half,
            "ci": [point - half, point + half],
            "includes_zero": bool(point - half <= 0 <= point + half),
            "uninformative": bool(half > 0.25),
        })
    return rows


def main() -> None:
    _unit_tests()
    analysis.log("honest-interval unit tests passed")
    locked = json.loads((OUT / "results.json").read_text())
    primary = pd.read_csv(OUT / "cohort_primary.csv")
    extra = extract_stay_table(primary)
    df = primary.merge(extra, on="stay_id", how="left", validate="one_to_one")
    if df["hours_icu"].isna().any():
        raise SystemExit("ICU discharge time did not match every primary stay")
    if (df["hours_icu"] <= 0).any():
        raise SystemExit("a stay has a nonpositive time from index to ICU discharge")

    hb = df["hb_gdl"].to_numpy(float)
    r = hb - CUTOFF
    y = df["dead_30"].to_numpy(float)
    d6 = df["tx_6h"].to_numpy(float)
    # Confirm the locked point estimates before any new fit is interpreted.
    itt, itt_se, n = analysis._jump(y, r, H)
    fs, fs_se, n_fs = analysis._jump(d6, r, H)
    p6 = locked["primary_6h"]
    if n != p6["n"] or n_fs != p6["n"]:
        raise SystemExit(f"regression n changed: {n}, {n_fs}")
    if abs(itt - p6["itt"]) > 1e-9 or abs(itt_se - p6["itt_se_hc1"]) > 1e-9:
        raise SystemExit("recomputation of the mortality jump does not match results.json")
    if abs(fs - p6["first_stage"]) > 1e-9 or abs(fs_se - p6["first_stage_se_hc1"]) > 1e-9:
        raise SystemExit("recomputation of the transfusion jump does not match results.json")
    analysis.log("locked primary jump reproduced without a new bootstrap")

    for col, label, ceiling in (
        ("bg_hb", "blood-gas hemoglobin", 25),
        ("chart_hb", "chart hemoglobin", 25),
    ):
        med = float(np.nanmedian(df[col].to_numpy(float)))
        analysis.log(f"{label} median among measured: {med:.2f}")
        if not np.isfinite(med) or med > ceiling or med < 3:
            raise SystemExit(f"{label} is not on a g/dL scale: median {med}")
    tnt_med = float(np.nanmedian(df["tnt_last"].to_numpy(float)))
    analysis.log(f"troponin T median among measured: {tnt_med:.4f}")
    if np.isfinite(tnt_med) and tnt_med > 20:
        raise SystemExit(f"troponin T median is not on the ng/mL scale: {tnt_med}")

    df["tnt_elevated"] = np.where(df["tnt_last"].notna() & (df["tnt_last"] > TNT_URL), 1.0, 0.0)

    continuity_rows = []
    for name, values in (
        ("blood_gas_any", df["bg_any"].to_numpy(float)),
        ("blood_gas_hb", df["bg_hb"].to_numpy(float)),
        ("chart_any", df["chart_any"].to_numpy(float)),
        ("chart_hb", df["chart_hb"].to_numpy(float)),
        ("troponin_measured", df["tnt_measured"].to_numpy(float)),
        ("troponin_value", df["tnt_last"].to_numpy(float)),
        ("troponin_elevated_unmeasured_as_no", df["tnt_elevated"].to_numpy(float)),
    ):
        row = analysis.continuity(name, values, r, H)
        continuity_rows.append(row)
        analysis.log(f"  continuity {name}: jump={row['jump']} se={row['se']} p={row['p']} n={row['n_observed']}")

    vol6 = boot_jump(df["tx_6h_ml"].to_numpy(float), r, H, SEED0)
    vol24 = boot_jump(df["tx_24h_ml"].to_numpy(float), r, H, SEED0 + 1)
    analysis.log(f"  volume 6h: {vol6['jump']} CI {vol6['ci']}")
    analysis.log(f"  volume 24h: {vol24['jump']} CI {vol24['ci']}")

    elevated = df["tnt_elevated"].to_numpy(float) == 1
    subgroups = {}
    seed = SEED0 + 2
    for name, mask in (("elevated", elevated), ("not_elevated", ~elevated)):
        counts = positive_weight_counts(r[mask])
        mort = boot_jump(y[mask], r[mask], H, seed)
        seed += 1
        tx = boot_jump(d6[mask], r[mask], H, seed)
        seed += 1
        subgroups[name] = {
            "counts": counts,
            "n_bandwidth_measured_troponin": int(df.loc[mask, "tnt_measured"].sum()) if name == "elevated" else int((~elevated & (df["tnt_measured"].to_numpy(int) == 1)).sum()),
            "mortality": mort,
            "transfusion_6h": tx,
            "ratio_reported": False,
        }
        analysis.log(
            f"  troponin {name}: n={counts['n_positive_weight']} "
            f"mort={mort['jump']} tx={tx['jump']} estimable={mort['estimable']}"
        )

    # Adjacent-bin cumulative incidence, censored at ICU discharge.
    km = {}
    curves = {}
    for key, lo, hi in (("below", 6.9, 7.0), ("above", 7.0, 7.1)):
        sub = df[(df["hb_gdl"] >= lo) & (df["hb_gdl"] < hi)]
        time, event = _followup(sub["hours_icu"].to_numpy(float), sub["hours_to_first_tx"].to_numpy(float))
        curves[key] = km_curve(time, event, 24)
        km[key] = {
            "n": int(len(sub)),
            "n_still_in_icu_at_6h": int((sub["hours_icu"] >= 6).sum()),
            "n_still_in_icu_at_24h": int((sub["hours_icu"] >= 24).sum()),
            "h6": km_risk(time, event, 6),
            "h24": km_risk(time, event, 24),
            "mean_tx_6h_ml": float(sub["tx_6h_ml"].mean()),
            "mean_tx_24h_ml": float(sub["tx_24h_ml"].mean()),
        }
        analysis.log(f"  KM {key}: 6h {km[key]['h6']['risk']:.3f} 24h {km[key]['h24']['risk']:.3f}")
    diffs = {"h6": _diff_ci(km["below"]["h6"], km["above"]["h6"]),
             "h24": _diff_ci(km["below"]["h24"], km["above"]["h24"])}
    analysis.log(f"  KM difference below minus above: 6h {diffs['h6']} 24h {diffs['h24']}")

    factors = curvature_factors(r, H)
    curv = empirical_curvature(locked["bins"])
    analysis.log(f"  curvature factors: {factors['abs_sum']:.6f}")

    def m_from_curvature(block: dict) -> float | None:
        quad = block["quadratic"]
        vals = []
        for side in quad.values():
            if side["m_second"] is not None:
                vals.append(abs(side["m_second"]))
        if not vals:
            return None
        return float(max(vals))

    honest = {
        "method": (
            "Fixed-length honest interval for a discrete running variable. "
            "Worst-case absolute bias under |m''| <= M is (M/2) times the sum of "
            "the absolute local-linear intercepts of r^2 on each side. "
            "Standard errors are the locked HC1 standard errors and are not clustered "
            "by hemoglobin."
        ),
        "design": factors,
        "clinical_M": 1.0,
        "clinical_M_meaning": (
            "A second derivative of 1 per (g/dL)^2 allows 12.5 percentage points "
            "of quadratic deviation at 0.5 g/dL from the cutoff."
        ),
        "mortality_itt": honest_block(
            p6["itt"], p6["itt_se_hc1"], factors["abs_sum"],
            [
                (1.0, "round clinical bound, post hoc"),
                (m_from_curvature(curv["mortality"]), "larger absolute quadratic second derivative outside |r| 0.3 to 1.0"),
            ],
        ),
        "transfusion_6h": honest_block(
            p6["first_stage"], p6["first_stage_se_hc1"], factors["abs_sum"],
            [
                (1.0, "round clinical bound, post hoc"),
                (m_from_curvature(curv["transfusion_6h"]), "larger absolute quadratic second derivative outside |r| 0.3 to 1.0"),
            ],
        ),
    }
    for row in honest["mortality_itt"] + honest["transfusion_6h"]:
        analysis.log(f"  honest M={row['M']:.3f} half={row['halfwidth']:.4f} ci={row['ci']} zero={row['includes_zero']}")

    measured = int(df["tnt_measured"].sum())
    elevated_n = int(elevated.sum())
    measured_not_elevated = int(((df["tnt_measured"] == 1) & ~elevated).sum())
    summary = {
        "label": "post-hoc relative to the locked primary in results.json",
        "does_not_replace_primary": True,
        "ratio_reported": False,
        "seed0": SEED0,
        "n_boot": N_BOOT,
        "troponin_rule": (
            f"Item 51003, last numeric value in [index-24h, index], elevated if > {TNT_URL} ng/mL. "
            "Unmeasured counts as not elevated. Not an acute coronary syndrome definition."
        ),
        "n_bandwidth": int(len(df)),
        "troponin_counts": {
            "measured": measured,
            "measured_share": measured / len(df),
            "elevated": elevated_n,
            "elevated_share_of_bandwidth": elevated_n / len(df),
            "elevated_share_of_measured": elevated_n / measured if measured else None,
            "measured_not_elevated": measured_not_elevated,
            "unmeasured": int(len(df) - measured),
        },
        "hemoglobin_measurement_counts": {
            "blood_gas_any": int(df["bg_any"].sum()),
            "blood_gas_out_of_range_flag": int(df["bg_oor"].sum()),
            "chart_any": int(df["chart_any"].sum()),
            "chart_out_of_range_flag": int(df["chart_oor"].sum()),
            "blood_gas_minus_lab_median": float(np.nanmedian((df["bg_hb"] - df["hb_gdl"]).to_numpy(float))),
            "chart_minus_lab_median": float(np.nanmedian((df["chart_hb"] - df["hb_gdl"]).to_numpy(float))),
        },
        "continuity": continuity_rows,
        "volume_ml": {"h6": vol6, "h24": vol24},
        "km_adjacent_bins": km,
        "km_difference_below_minus_above": diffs,
        "locked_24h_first_stage": {
            "jump": locked["primary_24h"]["first_stage"],
            "ci": locked["primary_24h"]["first_stage_ci"],
            "f_stat": locked["primary_24h"]["f_stat"],
        },
        "icu_discharge_bandwidth": {
            "n_left_within_6h": int((df["hours_icu"] < 6).sum()),
            "n_left_within_24h": int((df["hours_icu"] < 24).sum()),
        },
        "troponin_subgroup": subgroups,
        "curvature": curv,
        "honest_ci": honest,
        "primary_reproduced": {
            "itt": itt,
            "itt_se_hc1": itt_se,
            "first_stage": fs,
            "first_stage_se_hc1": fs_se,
            "n": n,
        },
    }
    JSON_PATH.write_text(json.dumps(_conv(summary), indent=2))
    analysis.log(f"wrote {JSON_PATH}")

    analysis.make_figures(
        locked["bins"], df, r, y, d6,
        jumps={
            "first_stage": p6["first_stage"],
            "first_stage_ci": p6["first_stage_ci"],
            "itt": p6["itt"],
            "itt_ci": p6["itt_ci"],
        },
        density=False,
    )
    forest_figure(locked)
    cumulative_figure(curves, diffs)
    analysis.log("post-hoc finished")


if __name__ == "__main__":
    main()
