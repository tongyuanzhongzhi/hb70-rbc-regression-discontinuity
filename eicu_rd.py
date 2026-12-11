#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Separate fuzzy RD at 7.0 g/dL in eICU-CRD v2.0.

This is not pooled with MIMIC-IV. It does not write results.json and it
does not repeat the MIMIC primary bootstrap.

Rules fixed before the eICU outcome regressions are fit
------------------------------------------------------
Unit: one unit stay per patient, the lowest patientunitstayid among stays
      with unitvisitnumber 1. eICU has no calendar date, so stay id is
      only a proxy for which hospitalization came first.
Index: first laboratory Hgb, labname exactly Hgb, during the unit stay
       (offset from 0 through unit discharge), with a value in [6.0, 8.0).
       Methemoglobin, carboxyhemoglobin, and oxyhemoglobin are not used.
Cutoff and kernel: the same local linear specification as the MIMIC script.
Treatment: a treatmentstring containing "packed red blood cells",
       with an offset from the index minute through 6 hours, and not after
       unit discharge.
Outcome, primary for this database: hospital discharge status Expired.
       This is not 30-day mortality. A companion codes death only when
       discharge is Expired and the discharge falls within 30 days of the
       index. Deaths after hospital discharge are unobserved.
Exclusions: age under 18 or missing; no index hemoglobin; electivesurgery
       marked 1 on the day-1 APACHE row; packed red cells in the 6 hours
       before the index. The elective flag is missing for most stays.
       Operating-room red cells and high-dose vasopressors are not copied
       from MIMIC, because eICU does not record them in the same way.
Hospitals that never record a packed red-cell treatment are kept in the
       primary fit. A sensitivity drops them. That sensitivity is labeled
       and is not used to choose the cutoff.
The ratio is reported only when the locked MIMIC rule is met.
"""

from __future__ import annotations

import json
import time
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
NEED = ("patient.csv.gz", "treatment.csv.gz", "lab.csv.gz", "apachePredVar.csv.gz")
SEED_HOSP = 20261260
SEED_D30 = 20261261
SEED_HOSP_INTERFACE = 20261262


def log(msg: str) -> None:
    analysis.log(msg)


def wait_for_files() -> None:
    while True:
        ready = []
        for name in NEED:
            path = EICU / name
            side = EICU / f"{name}.aria2"
            ready.append(path.exists() and path.stat().st_size > 0 and not side.exists())
        if all(ready):
            # size must stay still for 20 seconds, so a just-finished file is closed
            sizes = [(EICU / name).stat().st_size for name in NEED]
            time.sleep(20)
            if sizes == [(EICU / name).stat().st_size for name in NEED] and all(
                not (EICU / f"{name}.aria2").exists() for name in NEED
            ):
                log("eICU files ready: " + ", ".join(NEED))
                return
        missing = [name for name, ok in zip(NEED, ready) if not ok]
        log("waiting for " + ", ".join(missing))
        time.sleep(60)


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
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def build() -> pd.DataFrame:
    cache = OUT / "eicu_cohort.csv"
    if cache.exists():
        got = pd.read_csv(cache)
        if len(got) > 100 and {"hb_gdl", "tx_6h", "dead_hosp", "dead_hosp_30"}.issubset(got.columns):
            log(f"reusing {cache.name} n={len(got)}")
            return got

    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads=4")
    patient = str(EICU / "patient.csv.gz")
    lab = str(EICU / "lab.csv.gz")
    treat = str(EICU / "treatment.csv.gz")
    apache = str(EICU / "apachePredVar.csv.gz")

    log("treatment strings that mention red cells")
    strings = con.execute(
        f"""
        SELECT treatmentstring, count(*) n
        FROM read_csv_auto('{treat}')
        WHERE lower(treatmentstring) LIKE '%red blood%'
           OR lower(treatmentstring) LIKE '%packed red%'
        GROUP BY 1
        ORDER BY n DESC
        LIMIT 30
        """
    ).fetchall()
    for row in strings:
        log(f"  string n={row[1]:,}: {row[0]}")
    if not strings:
        raise RuntimeError("no packed red-cell treatment string in eICU")

    log("cohort")
    con.execute(
        f"""
        CREATE TABLE stays AS
        WITH raw AS (
          SELECT patientunitstayid, uniquepid, hospitalid, gender,
                 unittype, unitvisitnumber, unitdischargeoffset,
                 hospitaldischargeoffset, hospitaldischargestatus,
                 CASE
                   WHEN age = '> 89' THEN 90
                   ELSE try_cast(age AS DOUBLE)
                 END AS age_years
          FROM read_csv_auto('{patient}')
        ),
        adult AS (
          SELECT * FROM raw
          WHERE age_years >= 18
            AND unitvisitnumber = 1
            AND unitdischargeoffset IS NOT NULL
        ),
        one AS (
          SELECT *, ROW_NUMBER() OVER (
            PARTITION BY uniquepid ORDER BY patientunitstayid
          ) AS rn
          FROM adult
        )
        SELECT * EXCLUDE (rn) FROM one WHERE rn = 1
        """
    )
    log(f"first adult unit stays: {con.execute('SELECT COUNT(*) FROM stays').fetchone()[0]:,}")

    con.execute(
        f"""
        CREATE TABLE elective AS
        SELECT patientunitstayid,
               MAX(CASE WHEN electivesurgery = 1 THEN 1 ELSE 0 END) AS elective
        FROM read_csv_auto('{apache}')
        WHERE sicuday = 1
        GROUP BY 1
        """
    )

    con.execute(
        f"""
        CREATE TABLE index_hb AS
        WITH hb AS (
          SELECT patientunitstayid, labresultoffset AS off, labresult AS hb
          FROM read_csv_auto('{lab}')
          WHERE labname = 'Hgb'
            AND labresult BETWEEN 6.0 AND 8.0
            AND labresult < 8.0
            AND labresultoffset >= 0
        ),
        hit AS (
          SELECT s.patientunitstayid, h.off, h.hb,
                 ROW_NUMBER() OVER (
                   PARTITION BY s.patientunitstayid
                   ORDER BY h.off, h.hb
                 ) AS rn
          FROM stays s
          JOIN hb h ON s.patientunitstayid = h.patientunitstayid
          WHERE h.off <= s.unitdischargeoffset
        )
        SELECT patientunitstayid, off AS index_off, hb AS hb_gdl
        FROM hit WHERE rn = 1
        """
    )
    log(f"stays with index Hgb in [6.0, 8.0): {con.execute('SELECT COUNT(*) FROM index_hb').fetchone()[0]:,}")

    con.execute(
        f"""
        CREATE TABLE tx AS
        SELECT i.patientunitstayid,
          MAX(CASE
                WHEN t.treatmentoffset >= i.index_off - 360
                 AND t.treatmentoffset < i.index_off
                THEN 1 ELSE 0 END) AS rbc_prior_6h,
          MAX(CASE
                WHEN t.treatmentoffset >= i.index_off
                 AND t.treatmentoffset <= i.index_off + 360
                 AND t.treatmentoffset <= s.unitdischargeoffset
                THEN 1 ELSE 0 END) AS tx_6h,
          MAX(CASE
                WHEN t.treatmentoffset >= i.index_off
                 AND t.treatmentoffset <= i.index_off + 1440
                 AND t.treatmentoffset <= s.unitdischargeoffset
                THEN 1 ELSE 0 END) AS tx_24h
        FROM index_hb i
        JOIN stays s ON i.patientunitstayid = s.patientunitstayid
        LEFT JOIN (
          SELECT patientunitstayid, treatmentoffset
          FROM read_csv_auto('{treat}')
          WHERE lower(treatmentstring) LIKE '%packed red blood cells%'
        ) t ON i.patientunitstayid = t.patientunitstayid
        GROUP BY i.patientunitstayid, s.unitdischargeoffset
        """
    )

    con.execute(
        f"""
        CREATE TABLE hospitals_with_rbc AS
        SELECT DISTINCT p.hospitalid
        FROM read_csv_auto('{treat}') t
        JOIN read_csv_auto('{patient}') p
          ON t.patientunitstayid = p.patientunitstayid
        WHERE lower(t.treatmentstring) LIKE '%packed red blood cells%'
        """
    )

    frame = con.execute(
        """
        SELECT s.patientunitstayid, s.uniquepid, s.hospitalid, s.gender,
               s.age_years, s.unittype, s.unitdischargeoffset,
               s.hospitaldischargeoffset, s.hospitaldischargestatus,
               i.index_off, i.hb_gdl,
               COALESCE(t.rbc_prior_6h, 0) AS rbc_prior_6h,
               COALESCE(t.tx_6h, 0) AS tx_6h,
               COALESCE(t.tx_24h, 0) AS tx_24h,
               COALESCE(e.elective, 0) AS elective,
               CASE WHEN e.patientunitstayid IS NULL THEN 1 ELSE 0 END AS elective_missing,
               CASE WHEN h.hospitalid IS NULL THEN 0 ELSE 1 END AS hospital_records_rbc,
               CASE WHEN s.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END AS dead_hosp,
               CASE
                 WHEN s.hospitaldischargestatus = 'Expired'
                  AND s.hospitaldischargeoffset IS NOT NULL
                  AND (s.hospitaldischargeoffset - i.index_off) BETWEEN 0 AND 30 * 24 * 60
                 THEN 1 ELSE 0
               END AS dead_hosp_30
        FROM stays s
        JOIN index_hb i ON s.patientunitstayid = i.patientunitstayid
        LEFT JOIN tx t ON s.patientunitstayid = t.patientunitstayid
        LEFT JOIN elective e ON s.patientunitstayid = e.patientunitstayid
        LEFT JOIN hospitals_with_rbc h ON s.hospitalid = h.hospitalid
        """
    ).df()
    status = con.execute(
        """
        SELECT hospitaldischargestatus, count(*) n
        FROM stays
        GROUP BY 1
        ORDER BY n DESC
        """
    ).fetchall()
    log(f"discharge status among first adult stays: {status}")
    con.close()
    frame.to_csv(cache, index=False)
    log(f"wrote {cache.name} rows={len(frame):,}")
    return frame


def _flow(df: pd.DataFrame) -> dict:
    steps = {}
    steps["index_hb"] = int(len(df))
    cur = df
    cur = cur[cur["elective"] != 1]
    steps["not_marked_elective"] = int(len(cur))
    cur = cur[cur["rbc_prior_6h"] != 1]
    steps["no_rbc_prior_6h"] = int(len(cur))
    band = cur[np.abs(cur["hb_gdl"] - 7.0) <= 0.5 + 1e-9]
    steps["bandwidth"] = int(len(band))
    return steps


def _fit(name, y, d, r, seed):
    return analysis.summarize(name, y, d, r, analysis.H_PRIMARY, n_boot=analysis.N_BOOT, seed=seed)


def figure(df: pd.DataFrame, primary: dict) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    work = df[(df["hb_gdl"] >= 6.0) & (df["hb_gdl"] < 8.0)].copy()
    work["bin"] = np.round(work["hb_gdl"], 1)
    rows = []
    for hb, part in work.groupby("bin"):
        n = len(part)
        p = part["tx_6h"].mean()
        se = np.sqrt(p * (1 - p) / n) if n else np.nan
        rows.append((hb, n, p, se, part["dead_hosp"].mean(), np.sqrt(part["dead_hosp"].mean() * (1 - part["dead_hosp"].mean()) / n)))
    tab = pd.DataFrame(rows, columns=["hb", "n", "tx", "tx_se", "dead", "dead_se"]).sort_values("hb")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    for ax, col, se, title, ylim in (
        (axes[0], "tx", "tx_se", "A  Transfusion within 6 hours", (0, 0.75)),
        (axes[1], "dead", "dead_se", "B  Hospital mortality", (0, 0.55)),
    ):
        ax.errorbar(tab["hb"], tab[col], yerr=1.96 * tab[se], fmt="o", ms=3.5, color="#0072B2", lw=0.8)
        ax.axvline(7.0, color="0.4", ls="--", lw=0.7)
        ax.set_ylim(*ylim)
        ax.set_xlim(5.9, 8.0)
        ax.set_xlabel("Hemoglobin, g/dL", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(FIG / "fig6_eicu.png", dpi=300)
    fig.savefig(FIG / "fig6_eicu.pdf")
    plt.close()
    log("figure 6 written")
    del primary


def main() -> None:
    wait_for_files()
    df = build()
    status_ok = set(df["hospitaldischargestatus"].dropna().unique())
    if not status_ok <= {"Alive", "Expired"} and not {"Alive", "Expired"} <= status_ok:
        log(f"unexpected discharge statuses: {sorted(status_ok)}")
    flow_base = df.copy()
    eligible = df[(df["elective"] != 1) & (df["rbc_prior_6h"] != 1)].copy()
    band = eligible[np.abs(eligible["hb_gdl"] - 7.0) <= 0.5 + 1e-9].copy()
    r = band["hb_gdl"].to_numpy(float) - 7.0
    d = band["tx_6h"].to_numpy(float)
    y_hosp = band["dead_hosp"].to_numpy(float)
    y_30 = band["dead_hosp_30"].to_numpy(float)
    hosp = _fit("eicu_hospital_mortality", y_hosp, d, r, SEED_HOSP)
    d30 = _fit("eicu_death_in_hospital_by_30d", y_30, d, r, SEED_D30)
    iface = band["hospital_records_rbc"].to_numpy(int) == 1
    hosp_iface = _fit(
        "eicu_hospitals_that_record_rbc",
        y_hosp[iface], d[iface], r[iface], SEED_HOSP_INTERFACE,
    )
    payload = {
        "label": "separate eICU-CRD v2.0 replication; not pooled with MIMIC-IV",
        "source": str(EICU),
        "definitions": {
            "running_variable": "laboratory Hgb, g/dL, labname Hgb",
            "outcome_primary": "hospitaldischargestatus Expired; not 30-day mortality",
            "outcome_companion": "Expired and hospital discharge within 30 days of the index",
            "treatment": "treatmentstring contains packed red blood cells, offset from the index minute through 6 hours, not after unit discharge",
            "elective": "apachePredVar electivesurgery = 1 on day 1; missing is not treated as elective",
            "not_copied_from_mimic": "operating-room red cells; high-dose vasopressor exclusion",
        },
        "flow": _flow(flow_base),
        "n_bandwidth": int(len(band)),
        "n_regression_hint": hosp["n"],
        "n_hospitals": int(band["hospitalid"].nunique()),
        "n_marked_elective_excluded": int((df["elective"] == 1).sum()),
        "share_elective_flag_missing_in_bandwidth": float(band["elective_missing"].mean()) if len(band) else None,
        "share_hospital_records_rbc": float(band["hospital_records_rbc"].mean()) if len(band) else None,
        "mean_tx_6h": float(band["tx_6h"].mean()) if len(band) else None,
        "mean_dead_hosp": float(band["dead_hosp"].mean()) if len(band) else None,
        "hospital_mortality": hosp,
        "death_in_hospital_within_30d": d30,
        "hospitals_that_record_rbc": hosp_iface,
    }
    (OUT / "eicu_rd.json").write_text(json.dumps(_clean(payload), indent=2) + "\n")
    if len(eligible):
        figure(eligible, hosp)
    locked = json.loads((OUT / "results.json").read_text())
    if locked["primary_6h"]["itt"] != -0.017722070335625117:
        raise RuntimeError("results.json was modified")
    log("eicu_rd.json written")


if __name__ == "__main__":
    main()
