#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Subgroups and outcomes added after the locked primary result.

Does not refit the primary bootstrap and does not write results.json.
None of these splits or outcomes was in the lock. A ratio is stored only
when the locked rule is met (F >= 10 and a non-positive first stage in at
most 5% of bootstrap draws), and only for 30-day mortality. New outcomes
do not get a ratio.
"""

from __future__ import annotations

import json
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
OUT = analysis.OUT
FIG = analysis.FIG
H = analysis.H_PRIMARY
N_BOOT = analysis.N_BOOT
SEED0 = 20261235  # primary post-hoc seeds used 20261229–20261234

# Procedure modalities for renal replacement. Catheter placement and
# CRRT filter changes are not initiation of therapy.
RRT_ITEMS = (225441, 225802, 225803, 225805, 225809, 225955)
VASO_ITEMS = (221906, 221289, 222315, 221662, 221749)
SURGICAL_SERVICES = ("CSURG", "NSURG", "ORTHO", "SURG", "TSURG", "VSURG", "PSURG")

# Drug-name stems from the MIMIC-IV antibiotic concept, excluding
# topical, ophthalmic, and otic routes in the SQL below.
ABX_STEMS = (
    "adoxa", "ala-tet", "alodox", "amikacin", "amikin", "amoxicill",
    "amphotericin", "anidulafungin", "ancef", "clavulanate", "ampicillin",
    "augmentin", "avelox", "avidoxy", "azactam", "azithromycin", "aztreonam",
    "axetil", "bactocill", "bactrim", "bactroban", "bethkis", "biaxin",
    "bicillin l-a", "cayston", "cefazolin", "cedax", "cefoxitin", "ceftazidime",
    "cefaclor", "cefadroxil", "cefdinir", "cefditoren", "cefepime", "cefotan",
    "cefotetan", "cefotaxime", "ceftaroline", "cefpodoxime", "cefpirome",
    "cefprozil", "ceftibuten", "ceftin", "ceftriaxone", "cefuroxime",
    "cephalexin", "cephalothin", "cephapririn", "chloramphenicol", "cipro",
    "ciprofloxacin", "claforan", "clarithromycin", "cleocin", "clindamycin",
    "cubicin", "dicloxacillin", "dirithromycin", "doryx", "doxycy", "duricef",
    "dynacin", "ery-tab", "eryped", "eryc", "erythrocin", "erythromycin",
    "factive", "flagyl", "fortaz", "furadantin", "garamycin", "gentamicin",
    "kanamycin", "keflex", "kefzol", "ketek", "levaquin", "levofloxacin",
    "lincocin", "linezolid", "macrobid", "macrodantin", "maxipime", "mefoxin",
    "metronidazole", "meropenem", "methicillin", "minocin", "minocycline",
    "monodox", "monurol", "morgidox", "moxatag", "moxifloxacin", "mupirocin",
    "myrac", "nafcillin", "neomycin", "nicazel doxy 30", "nitrofurantoin",
    "norfloxacin", "noroxin", "ocudox", "ofloxacin", "omnicef", "oracea",
    "oraxyl", "oxacillin", "pc pen vk", "pce dispertab", "panixine",
    "pediazole", "penicillin", "periostat", "pfizerpen", "piperacillin",
    "tazobactam", "primsol", "proquin", "raniclor", "rifadin", "rifampin",
    "rocephin", "smz-tmp", "septra", "septra ds", "solodyn", "spectracef",
    "streptomycin", "sulfadiazine", "sulfamethoxazole", "trimethoprim",
    "sulfatrim", "sulfisoxazole", "suprax", "synercid", "tazicef",
    "tetracycline", "timentin", "tobramycin", "unasyn", "vancocin",
    "vancomycin", "vantin", "vibativ", "vibra-tabs", "vibramycin", "zinacef",
    "zithromax", "zosyn", "zyvox",
)

STAY_COLS = [
    "stay_id", "dischtime", "outtime", "curr_service", "surgical_service",
    "sepsis_48h", "sepsis_preindex", "sepsis_icd",
    "rrt_prevalent", "rrt_incident_7d",
    "vaso_new_24h", "vaso_any_24h",
    "hosp_los_days", "icu_los_days",
]


def log(msg: str) -> None:
    analysis.log(msg)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _abx_predicate() -> str:
    likes = " OR ".join(
        "lower(drug) LIKE '%" + stem.replace("'", "''") + "%'" for stem in ABX_STEMS
    )
    return f"""
      coalesce(drug_type, '') <> 'BASE'
      AND coalesce(route, '') NOT IN ('OU', 'OS', 'OD', 'AU', 'AS', 'AD', 'TP')
      AND lower(coalesce(route, '')) NOT LIKE '%ear%'
      AND lower(coalesce(route, '')) NOT LIKE '%eye%'
      AND lower(drug) NOT LIKE '%cream%'
      AND lower(drug) NOT LIKE '%desensitization%'
      AND lower(drug) NOT LIKE '%ophth oint%'
      AND lower(drug) NOT LIKE '%gel%'
      AND ({likes})
    """


def extract(cohort: pd.DataFrame) -> pd.DataFrame:
    path = OUT / "posthoc_extend_stay.csv"
    if path.exists():
        got = pd.read_csv(path)
        if len(got) == len(cohort) and set(STAY_COLS).issubset(got.columns):
            log(f"reusing {path.name}")
            return got
        log("extend extract is stale; rebuilding")

    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads=4")
    base = cohort[["stay_id", "hadm_id", "subject_id", "index_time", "intime"]].copy()
    base["index_time"] = pd.to_datetime(base["index_time"])
    base["intime"] = pd.to_datetime(base["intime"])
    con.register("cohort", base)

    log("services, discharge time, ICU out-time")
    con.execute(
        f"""
        CREATE TABLE svc AS
        SELECT hadm_id, curr_service FROM (
          SELECT s.hadm_id, s.curr_service,
                 ROW_NUMBER() OVER (
                   PARTITION BY s.hadm_id ORDER BY s.transfertime, s.curr_service
                 ) AS rn
          FROM read_csv_auto('{DATA}/hosp/services.csv.gz') s
          SEMI JOIN cohort c ON s.hadm_id = c.hadm_id
        ) q WHERE rn = 1
        """
    )
    con.execute(
        f"""
        CREATE TABLE adm AS
        SELECT a.hadm_id, a.dischtime
        FROM read_csv_auto('{DATA}/hosp/admissions.csv.gz') a
        SEMI JOIN cohort c ON a.hadm_id = c.hadm_id
        """
    )
    con.execute(
        f"""
        CREATE TABLE outs AS
        SELECT i.stay_id, i.outtime
        FROM read_csv_auto('{DATA}/icu/icustays.csv.gz') i
        SEMI JOIN cohort c ON i.stay_id = c.stay_id
        """
    )

    log("discharge-diagnosis sepsis")
    con.execute(
        f"""
        CREATE TABLE sepsis_icd AS
        SELECT DISTINCT d.hadm_id
        FROM read_csv_auto('{DATA}/hosp/diagnoses_icd.csv.gz') d
        SEMI JOIN cohort c ON d.hadm_id = c.hadm_id
        WHERE (d.icd_version = 10 AND (
                 d.icd_code LIKE 'A40%' OR d.icd_code LIKE 'A41%'
              OR d.icd_code IN ('R6520', 'R6521')))
           OR (d.icd_version = 9 AND (
                 d.icd_code LIKE '038%'
              OR d.icd_code IN ('99591', '99592', '78552')))
        """
    )

    log("antibiotics on cohort admissions")
    con.execute(
        f"""
        CREATE TABLE abx AS
        SELECT p.subject_id, p.hadm_id, p.starttime
        FROM read_csv_auto('{DATA}/hosp/prescriptions.csv.gz') p
        SEMI JOIN cohort c ON p.hadm_id = c.hadm_id
        WHERE p.starttime IS NOT NULL
          AND {_abx_predicate()}
        """
    )
    log("cultures on the same patients")
    con.execute(
        f"""
        CREATE TABLE cultures AS
        SELECT m.subject_id, m.hadm_id, m.charttime, m.chartdate,
               m.micro_specimen_id
        FROM read_csv_auto('{DATA}/hosp/microbiologyevents.csv.gz') m
        SEMI JOIN (SELECT DISTINCT subject_id FROM cohort) c
          ON m.subject_id = c.subject_id
        """
    )

    log("renal-replacement procedures")
    items = ",".join(str(i) for i in RRT_ITEMS)
    con.execute(
        f"""
        CREATE TABLE rrt AS
        SELECT p.stay_id, p.itemid, p.starttime, p.endtime
        FROM read_csv_auto('{DATA}/icu/procedureevents.csv.gz') p
        SEMI JOIN cohort c ON p.stay_id = c.stay_id
        WHERE p.itemid IN ({items})
          AND coalesce(p.statusdescription, '') <> 'Rewritten'
          AND p.starttime IS NOT NULL
        """
    )

    log("vasopressor infusions")
    vitems = ",".join(str(i) for i in VASO_ITEMS)
    con.execute(
        f"""
        CREATE TABLE vaso AS
        SELECT p.stay_id, p.itemid, p.starttime, p.endtime, p.rate, p.amount
        FROM read_csv_auto('{DATA}/icu/inputevents.csv.gz') p
        SEMI JOIN cohort c ON p.stay_id = c.stay_id
        WHERE p.itemid IN ({vitems})
          AND coalesce(p.statusdescription, '') <> 'Rewritten'
          AND p.starttime IS NOT NULL
          AND (coalesce(p.rate, 0) > 0 OR coalesce(p.amount, 0) > 0)
        """
    )

    n_abx = con.execute("SELECT COUNT(*) FROM abx").fetchone()[0]
    n_cx = con.execute("SELECT COUNT(*) FROM cultures").fetchone()[0]
    n_rrt = con.execute("SELECT COUNT(*) FROM rrt").fetchone()[0]
    n_vaso = con.execute("SELECT COUNT(*) FROM vaso").fetchone()[0]
    log(f"rows: antibiotics {n_abx:,}; culture rows {n_cx:,}; RRT {n_rrt:,}; vasopressor {n_vaso:,}")

    abx = con.execute("SELECT subject_id, starttime FROM abx").df()
    cx = con.execute(
        """
        SELECT DISTINCT subject_id, micro_specimen_id, charttime, chartdate
        FROM cultures
        """
    ).df()
    rrt = con.execute("SELECT stay_id, starttime, endtime FROM rrt").df()
    vaso = con.execute("SELECT stay_id, starttime, endtime FROM vaso").df()
    meta = con.execute(
        """
        SELECT c.stay_id, c.hadm_id, c.subject_id, c.index_time, c.intime,
               a.dischtime, o.outtime, s.curr_service,
               CASE WHEN i.hadm_id IS NULL THEN 0 ELSE 1 END AS sepsis_icd
        FROM cohort c
        LEFT JOIN adm a ON c.hadm_id = a.hadm_id
        LEFT JOIN outs o ON c.stay_id = o.stay_id
        LEFT JOIN svc s ON c.hadm_id = s.hadm_id
        LEFT JOIN sepsis_icd i ON c.hadm_id = i.hadm_id
        """
    ).df()
    con.close()

    meta["index_time"] = pd.to_datetime(meta["index_time"])
    meta["intime"] = pd.to_datetime(meta["intime"])
    meta["dischtime"] = pd.to_datetime(meta["dischtime"])
    meta["outtime"] = pd.to_datetime(meta["outtime"])
    flags = _suspicion_flags(meta, abx, cx)
    meta = meta.merge(flags, on="stay_id", how="left")
    meta["sepsis_48h"] = meta["sepsis_48h"].fillna(0).astype(int)
    meta["sepsis_preindex"] = meta["sepsis_preindex"].fillna(0).astype(int)
    meta["surgical_service"] = meta["curr_service"].isin(SURGICAL_SERVICES).astype(int)

    rrt_flags = _rrt_flags(meta, rrt)
    vaso_flags = _vaso_flags(meta, vaso)
    meta = meta.merge(rrt_flags, on="stay_id", how="left")
    meta = meta.merge(vaso_flags, on="stay_id", how="left")
    for col in ("rrt_prevalent", "rrt_incident_7d", "vaso_new_24h", "vaso_any_24h"):
        meta[col] = meta[col].fillna(0).astype(int)

    hosp_hours = (meta["dischtime"] - meta["index_time"]).dt.total_seconds() / 86400.0
    icu_hours = (meta["outtime"] - meta["index_time"]).dt.total_seconds() / 86400.0
    meta["hosp_los_days"] = hosp_hours.where(hosp_hours >= 0)
    meta["icu_los_days"] = icu_hours.where(icu_hours >= 0)

    keep = meta[STAY_COLS].copy()
    if len(keep) != len(cohort) or keep["stay_id"].duplicated().any():
        raise RuntimeError("extend extract is not one row per stay")
    keep.to_csv(path, index=False)
    log(f"wrote {path.name}")
    return keep


def _suspicion_flags(meta: pd.DataFrame, abx: pd.DataFrame, cx: pd.DataFrame) -> pd.DataFrame:
    """MIMIC-IV culture–antibiotic windows. Suspicion time is the earlier of the pair."""
    abx = abx.copy()
    abx["starttime"] = pd.to_datetime(abx["starttime"])
    cx = cx.copy()
    cx["charttime"] = pd.to_datetime(cx["charttime"])
    cx["chartdate"] = pd.to_datetime(cx["chartdate"])

    timed = []
    dated = []
    for sid, charttime, chartdate in cx[["subject_id", "charttime", "chartdate"]].itertuples(index=False):
        if pd.notna(charttime):
            timed.append((int(sid), np.datetime64(charttime, "ns")))
        elif pd.notna(chartdate):
            dated.append((int(sid), np.datetime64(chartdate, "ns")))
    timed_by: dict[int, np.ndarray] = {}
    dated_by: dict[int, np.ndarray] = {}
    if timed:
        tdf = pd.DataFrame(timed, columns=["subject_id", "t"])
        for sid, part in tdf.groupby("subject_id"):
            timed_by[int(sid)] = np.sort(part["t"].to_numpy())
    if dated:
        ddf = pd.DataFrame(dated, columns=["subject_id", "t"])
        for sid, part in ddf.groupby("subject_id"):
            dated_by[int(sid)] = np.sort(part["t"].to_numpy())

    abx_by: dict[int, np.ndarray] = {}
    if len(abx):
        for sid, part in abx.groupby("subject_id"):
            abx_by[int(sid)] = np.sort(part["starttime"].to_numpy(dtype="datetime64[ns]"))

    hour = np.timedelta64(1, "h")
    day = np.timedelta64(1, "D")
    rows = []
    for stay_id, subject_id, index_time, intime in meta[
        ["stay_id", "subject_id", "index_time", "intime"]
    ].itertuples(index=False):
        sid = int(subject_id)
        index_ns = np.datetime64(index_time, "ns")
        intime_ns = np.datetime64(intime, "ns")
        hit48 = 0
        hit_pre = 0
        window_start = index_ns - 48 * hour
        pre_start = intime_ns - 24 * hour

        def consider(stamp) -> None:
            nonlocal hit48, hit_pre
            if window_start <= stamp <= index_ns:
                hit48 = 1
            if pre_start <= stamp <= index_ns:
                hit_pre = 1

        for t in abx_by.get(sid, ()):
            cultures = timed_by.get(sid)
            if cultures is not None and len(cultures):
                # Culture in [t-72h, t). Suspicion time is the culture time.
                left = np.searchsorted(cultures, t - 72 * hour, side="left")
                right = np.searchsorted(cultures, t, side="left")
                for stamp in cultures[left:right]:
                    consider(stamp)
                # Culture in (t, t+24h]. Suspicion time is the antibiotic time.
                left2 = np.searchsorted(cultures, t, side="right")
                right2 = np.searchsorted(cultures, t + 24 * hour, side="right")
                if right2 > left2:
                    consider(t)
            dates = dated_by.get(sid)
            if dates is not None and len(dates):
                ad = t.astype("datetime64[D]").astype("datetime64[ns]")
                # Culture date on the antibiotic day or up to 3 days earlier.
                left = np.searchsorted(dates, ad - 3 * day, side="left")
                right = np.searchsorted(dates, ad, side="right")
                for stamp in dates[left:right]:
                    consider(stamp)
                # Culture date on the antibiotic day or the next day.
                left2 = np.searchsorted(dates, ad, side="left")
                right2 = np.searchsorted(dates, ad + day, side="right")
                if right2 > left2:
                    consider(t)
        rows.append((int(stay_id), hit48, hit_pre))
    return pd.DataFrame(rows, columns=["stay_id", "sepsis_48h", "sepsis_preindex"])


def _rrt_flags(meta: pd.DataFrame, rrt: pd.DataFrame) -> pd.DataFrame:
    rrt = rrt.copy()
    rrt["starttime"] = pd.to_datetime(rrt["starttime"])
    rrt["endtime"] = pd.to_datetime(rrt["endtime"])
    by = {int(k): v for k, v in rrt.groupby("stay_id")}
    rows = []
    for stay_id, index_time, outtime in meta[["stay_id", "index_time", "outtime"]].itertuples(index=False):
        events = by.get(int(stay_id))
        prevalent = 0
        incident = 0
        if events is not None:
            horizon = index_time + pd.Timedelta(days=7)
            if pd.notna(outtime):
                horizon = min(horizon, outtime)
            prior = index_time - pd.Timedelta(hours=6)
            for start, end in zip(events["starttime"], events["endtime"]):
                if pd.isna(start):
                    continue
                covers = pd.notna(end) and start <= index_time <= end
                recent = prior <= start <= index_time
                if covers or recent:
                    prevalent = 1
                if index_time < start <= horizon:
                    incident = 1
        rows.append((int(stay_id), prevalent, incident))
    return pd.DataFrame(rows, columns=["stay_id", "rrt_prevalent", "rrt_incident_7d"])


def _vaso_flags(meta: pd.DataFrame, vaso: pd.DataFrame) -> pd.DataFrame:
    vaso = vaso.copy()
    vaso["starttime"] = pd.to_datetime(vaso["starttime"])
    vaso["endtime"] = pd.to_datetime(vaso["endtime"])
    by = {int(k): v for k, v in vaso.groupby("stay_id")}
    rows = []
    for stay_id, index_time, outtime in meta[["stay_id", "index_time", "outtime"]].itertuples(index=False):
        events = by.get(int(stay_id))
        new = 0
        any24 = 0
        if events is not None:
            horizon = index_time + pd.Timedelta(hours=24)
            if pd.notna(outtime):
                horizon = min(horizon, outtime)
            for start, end in zip(events["starttime"], events["endtime"]):
                if pd.isna(start):
                    continue
                if index_time < start <= horizon:
                    new = 1
                ends_after = pd.isna(end) or end > index_time
                if start <= horizon and ends_after and start <= (outtime if pd.notna(outtime) else horizon):
                    # Exposure during (index, index+24h], including an infusion already running.
                    if pd.notna(end) and end <= index_time:
                        continue
                    if start < horizon and (pd.isna(end) or end > index_time):
                        any24 = 1
        rows.append((int(stay_id), new, any24))
    return pd.DataFrame(rows, columns=["stay_id", "vaso_new_24h", "vaso_any_24h"])


def _record(name: str, res: dict, y_label: str, mask_n: int, ratio_ok: bool) -> dict:
    out = {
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
        "interpret_late": bool(res["interpret_late"]) if ratio_ok else False,
        "late": res["late"] if ratio_ok and res["interpret_late"] else None,
        "late_ci": res["late_ci"] if ratio_ok and res["interpret_late"] else [None, None],
    }
    return out


def _fit(name: str, y, d, r, mask, seed: int, y_label: str, ratio_ok: bool) -> dict:
    mask = np.asarray(mask, dtype=bool) & np.isfinite(y)
    res = analysis.summarize(
        name, y[mask], d[mask], r[mask], H, n_boot=N_BOOT, seed=seed
    )
    packed = _record(name, res, y_label, int(mask.sum()), ratio_ok)
    below = r[mask] < 0
    packed["n_below"] = int(below.sum())
    packed["n_above"] = int((~below).sum())
    return packed


def _indicator_jump(name: str, y, r) -> dict:
    est, se, n = analysis._jump(y, r, H)
    z = est / se if se and np.isfinite(se) and se > 0 else np.nan
    from math import erfc
    p = float(erfc(abs(z) / np.sqrt(2))) if np.isfinite(z) else None
    return {
        "name": name,
        "jump": None if not np.isfinite(est) else float(est),
        "se_hc1": None if not np.isfinite(se) else float(se),
        "p": p,
        "n": int(n),
        "prevalence": float(np.nanmean(y)),
    }


def _median_gap(y, hb, seed: int) -> dict:
    below = (hb >= 6.9) & (hb < 7.0) & np.isfinite(y)
    above = (hb >= 7.0) & (hb < 7.1) & np.isfinite(y)
    yb = y[below]
    ya = y[above]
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


def forest(subgroups: dict, outcomes: dict) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6), constrained_layout=True)

    def panel(ax, rows, xlabel, title):
        labels, est, lo, hi = [], [], [], []
        for label, row in rows:
            if row["itt"] is None or row["itt_ci"][0] is None:
                continue
            labels.append(label)
            est.append(100 * row["itt"])
            lo.append(100 * row["itt_ci"][0])
            hi.append(100 * row["itt_ci"][1])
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
            ("Suspected infection", subgroups["sepsis_48h"]),
            ("No suspected infection", subgroups["sepsis_48h_no"]),
            ("Ventilated", subgroups["ventilated"]),
            ("Not ventilated", subgroups["ventilated_no"]),
            ("Surgical service", subgroups["surgical"]),
            ("Not a surgical service", subgroups["surgical_no"]),
        ],
        "30-day mortality jump, percentage points",
        "A  Mortality",
    )
    panel(
        axes[1],
        [
            ("New renal replacement", outcomes["rrt_incident_7d"]),
            ("New vasopressor", outcomes["vaso_new_24h"]),
            ("Any vasopressor in 24 h", outcomes["vaso_any_24h"]),
        ],
        "Outcome jump, percentage points",
        "B  Later organ support",
    )
    fig.savefig(FIG / "fig5_posthoc_subgroups.png", dpi=300)
    fig.savefig(FIG / "fig5_posthoc_subgroups.pdf")
    plt.close()
    log("figure 5 written")


def main() -> None:
    cohort = pd.read_csv(OUT / "cohort_primary.csv")
    if len(cohort) != 3410:
        raise RuntimeError(f"expected 3410 bandwidth rows, found {len(cohort)}")
    locked = json.loads((OUT / "results.json").read_text())
    y = cohort["dead_30"].to_numpy(float)
    d = cohort["tx_6h"].to_numpy(float)
    r = cohort["hb_gdl"].to_numpy(float) - 7.0
    itt, se, n = analysis._jump(y, r, H)
    fs, fs_se, _ = analysis._jump(d, r, H)
    if abs(itt - locked["primary_6h"]["itt"]) > 1e-9 or abs(fs - locked["primary_6h"]["first_stage"]) > 1e-9:
        raise RuntimeError("primary jump did not reproduce; refusing to continue")
    log(f"primary reproduced: ITT={itt:.6f} FS={fs:.6f} n={n} SE={se:.4f}/{fs_se:.4f}")

    extra = extract(cohort)
    df = cohort.merge(extra, on="stay_id", how="left", validate="one_to_one")
    if df[STAY_COLS].isna().any().any() and df[["sepsis_48h", "surgical_service", "rrt_incident_7d"]].isna().any().any():
        raise RuntimeError("merge left subgroup flags missing")

    age65 = df["age"].to_numpy(float) >= 65
    vent = df["ventilated"].to_numpy(float) == 1
    surg = df["surgical_service"].to_numpy(float) == 1
    sep = df["sepsis_48h"].to_numpy(float) == 1
    sep_pre = df["sepsis_preindex"].to_numpy(float) == 1
    sep_icd = df["sepsis_icd"].to_numpy(float) == 1
    no_rrt = df["rrt_prevalent"].to_numpy(float) == 0
    no_vaso = df["any_pressor"].to_numpy(float) == 0

    counts = {
        "age_ge_65": int(age65.sum()),
        "age_lt_65": int((~age65).sum()),
        "ventilated": int(vent.sum()),
        "surgical_service": int(surg.sum()),
        "sepsis_48h": int(sep.sum()),
        "sepsis_preindex": int(sep_pre.sum()),
        "sepsis_icd": int(sep_icd.sum()),
        "rrt_prevalent": int((~no_rrt).sum()),
        "any_pressor": int((~no_vaso).sum()),
        "services": {str(k): int(v) for k, v in df["curr_service"].fillna("(missing)").value_counts().items()},
    }
    log("counts " + json.dumps({k: counts[k] for k in counts if k != "services"}))

    seed = SEED0
    subgroups = {}
    specs = [
        ("age_ge_65", age65),
        ("age_lt_65", ~age65),
        ("sepsis_48h", sep),
        ("sepsis_48h_no", ~sep),
        ("sepsis_preindex", sep_pre),
        ("sepsis_preindex_no", ~sep_pre),
        ("sepsis_icd", sep_icd),
        ("sepsis_icd_no", ~sep_icd),
        ("ventilated", vent),
        ("ventilated_no", ~vent),
        ("surgical", surg),
        ("surgical_no", ~surg),
    ]
    for name, mask in specs:
        subgroups[name] = _fit(name, y, d, r, mask, seed, "dead_30", True)
        seed += 1

    hosp = df["hosp_los_days"].to_numpy(float)
    icu = df["icu_los_days"].to_numpy(float)
    alive = df["dead_30"].to_numpy(float) == 0
    outcomes = {
        "hosp_los_days": _fit("hosp_los_days", hosp, d, r, np.ones(len(df), bool), seed, "hosp_los_days", False),
        "icu_los_days": _fit("icu_los_days", icu, d, r, np.ones(len(df), bool), seed + 1, "icu_los_days", False),
        "hosp_los_days_alive30": _fit(
            "hosp_los_days_alive30", hosp, d, r, alive, seed + 2, "hosp_los_days_if_alive_30d", False
        ),
        "rrt_incident_7d": _fit(
            "rrt_incident_7d",
            df["rrt_incident_7d"].to_numpy(float),
            d, r, no_rrt, seed + 3, "incident_rrt_7d", False,
        ),
        "vaso_new_24h": _fit(
            "vaso_new_24h",
            df["vaso_new_24h"].to_numpy(float),
            d, r, no_vaso, seed + 4, "new_vasopressor_24h", False,
        ),
        "vaso_any_24h": _fit(
            "vaso_any_24h",
            df["vaso_any_24h"].to_numpy(float),
            d, r, np.ones(len(df), bool), seed + 5, "any_vasopressor_24h", False,
        ),
    }
    seed_after = seed + 6
    medians = {
        "hosp_los_days": _median_gap(hosp, df["hb_gdl"].to_numpy(float), seed_after),
        "icu_los_days": _median_gap(icu, df["hb_gdl"].to_numpy(float), seed_after + 1),
    }

    continuity = {
        "age_ge_65": _indicator_jump("age_ge_65", age65.astype(float), r),
        "ventilated": _indicator_jump("ventilated", vent.astype(float), r),
        "surgical_service": _indicator_jump("surgical_service", surg.astype(float), r),
        "sepsis_48h": _indicator_jump("sepsis_48h", sep.astype(float), r),
        "sepsis_preindex": _indicator_jump("sepsis_preindex", sep_pre.astype(float), r),
        "sepsis_icd": _indicator_jump("sepsis_icd", sep_icd.astype(float), r),
        "any_pressor": _indicator_jump("any_pressor", (~no_vaso).astype(float), r),
        "rrt_prevalent": _indicator_jump("rrt_prevalent", (~no_rrt).astype(float), r),
    }

    payload = {
        "label": "post-hoc subgroups and outcomes; not in the lock",
        "primary_reproduced": True,
        "seed0": SEED0,
        "n_boot": N_BOOT,
        "definitions": {
            "age": "65 years or older versus younger, at the index stay. Post-hoc cut.",
            "ventilation": "PEEP or a ventilator mode charted in the 6 hours up to the index. Already the covariate in the locked cohort.",
            "surgical_service": (
                "First hospital service is CSURG, NSURG, ORTHO, SURG, TSURG, VSURG, or PSURG. "
                "Elective and same-day surgical admissions are already out of this cohort."
            ),
            "sepsis_48h": (
                "Suspected infection in the 48 hours up to the index. "
                "A suspicion is a culture and an antibiotic paired by the MIMIC-IV windows "
                "(culture in the 72 hours before the antibiotic, or antibiotic in the 24 hours before the culture). "
                "The suspicion time is the earlier of the pair. "
                "Antibiotic names follow the MIMIC-IV antibiotic concept, without topical, eye, or ear routes."
            ),
            "sepsis_preindex": "The same suspicion time from 24 hours before ICU admission through the index.",
            "sepsis_icd": "Discharge ICD-10 A40–A41 or R65.20–R65.21, or ICD-9 038, 995.91, 995.92, or 785.52. Not known at the index.",
            "hosp_los_days": "Days from the index hemoglobin to hospital discharge. Death shortens the stay. Negative intervals are dropped.",
            "icu_los_days": "Days from the index hemoglobin to ICU discharge. Death or transfer shortens the stay.",
            "rrt_incident_7d": (
                "A renal-replacement procedure starting after the index and within 7 days, "
                "and not after ICU discharge. Itemids 225441, 225802, 225803, 225805, 225809, 225955. "
                "Patients already on renal replacement at the index, or starting it in the prior 6 hours, are excluded from this estimate."
            ),
            "vaso_new_24h": (
                "A norepinephrine, epinephrine, vasopressin, dopamine, or phenylephrine infusion "
                "starting in the 24 hours after the index and before ICU discharge. "
                "Patients with a vasopressor already running at the index are excluded."
            ),
            "vaso_any_24h": "Any of those infusions covering part of the 24 hours after the index, including one already running.",
            "ratio": "Reported only for 30-day mortality, and only if the locked first-stage rule is met.",
        },
        "counts": counts,
        "continuity": continuity,
        "subgroups": subgroups,
        "outcomes": outcomes,
        "adjacent_bin_medians": medians,
        "seeds_used": {"first": SEED0, "last_fit": seed + 5, "median": [seed_after, seed_after + 1]},
    }
    text = json.dumps(_clean(payload), indent=2)
    (OUT / "posthoc_extend.json").write_text(text + "\n")
    forest(subgroups, outcomes)
    # The locked file must stay byte-stable.
    if json.loads((OUT / "results.json").read_text())["primary_6h"]["itt"] != locked["primary_6h"]["itt"]:
        raise RuntimeError("results.json changed")
    log("posthoc_extend.json written")


if __name__ == "__main__":
    main()
