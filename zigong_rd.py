"""Separate Zigong infection-ICU replication. Not pooled with MIMIC-IV or eICU.

The cutoff stays 7.0 g/dL, which is 70 g/L. Laboratory hemoglobin is recorded in g/L
and divided by 10. Packed red cells are not in the drug table. Treatment is a
nursing note that records the start of a suspended red-cell infusion, timed by
ChartTime in hours from hospital admission. Notes without ChartTime are not counted.
Hospital death is the discharge status on the diagnosis table. Follow-up vital
status is not the outcome. A ratio is stored only when the locked rule is met.
This script does not rewrite results.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

import analysis

ROOT = Path(__file__).resolve().parent
RAW = Path(analysis.data_dir("ZIGONG_DIR"))
TABLES = RAW / "DataTables"
ZIP = RAW / "DataTables.zip"
OUT = ROOT / "output"
FIG = ROOT / "figures"
SEED_HOSP = 20261300
SEED_HOSP_24 = 20261301
ZIP_SHA = "bb431eb76cfabc13bb195da386e7c0fc43389fa9ab9d31cfdefce0d5f06f8f04"
ZIP_BYTES = 78715138
LOCKED_ITT = -0.017722070335625117


def log(msg: str) -> None:
    print(msg, flush=True)


def wait_zip() -> None:
    last = -1
    stall = 0
    while True:
        size = ZIP.stat().st_size if ZIP.exists() else 0
        held = subprocess.run(["lsof", "-t", str(ZIP)], capture_output=True, text=True).stdout.strip()
        if size >= ZIP_BYTES and not held:
            return
        if not held and size < ZIP_BYTES and size == last:
            stall += 1
            if stall >= 8:
                raise SystemExit(f"zip stopped at {size} of {ZIP_BYTES}")
        else:
            stall = 0
        if size != last:
            log(f"waiting for zip {size}/{ZIP_BYTES}")
            last = size
        time.sleep(15)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack() -> None:
    digest = sha256(ZIP)
    if digest != ZIP_SHA:
        raise SystemExit(f"sha256 mismatch {digest}")
    log("zip sha256 ok")
    with zipfile.ZipFile(ZIP) as zf:
        zf.extractall(RAW)
    for p in (Path("/tmp/physio_hdr_zigong.txt"), Path("/tmp/zigong_curl.cfg")):
        p.unlink(missing_ok=True)


def _csv(name: str, types: dict[str, str]) -> str:
    path = TABLES / name
    if not path.exists():
        raise SystemExit(f"missing {path}")
    spec = ", ".join(f"'{k}': '{v}'" for k, v in types.items())
    return (
        f"read_csv('{path}', header=true, encoding='utf-8', sample_size=-1, "
        f"nullstr='NA', ignore_errors=true, types={{{spec}}})"
    )


def build() -> tuple[pd.DataFrame, dict]:
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    lab = _csv("dtLab.csv", {"INP_NO": "VARCHAR", "LabTime": "VARCHAR", "LabValue": "VARCHAR", "Item": "VARCHAR", "Unit": "VARCHAR"})
    nur = _csv("dtNursingChart.csv", {"INP_NO": "VARCHAR", "ChartTime": "VARCHAR", "NURSING_DESC": "VARCHAR"})
    tr = _csv("dtTransfer.csv", {"INP_NO": "VARCHAR", "StartTime": "VARCHAR", "StopTime": "VARCHAR", "TransferDept": "VARCHAR"})
    icd = _csv("dtICD.csv", {"INP_NO": "VARCHAR", "Status_Discharge": "VARCHAR"})
    base = _csv("dtBaseline.csv", {"INP_NO": "VARCHAR", "PATIENT_ID": "VARCHAR", "Age": "VARCHAR", "SEX": "VARCHAR"})
    outc = _csv("dtOutCome.csv", {"PATIENT_ID": "VARCHAR", "Death_Date": "VARCHAR", "Follow_Vital": "VARCHAR"})

    con.execute(f"""
    CREATE TEMP TABLE icu AS
    SELECT INP_NO,
           try_cast(StartTime AS DOUBLE) AS t0,
           try_cast(StopTime AS DOUBLE) AS t1,
           TransferDept AS dept
    FROM {tr}
    WHERE TransferDept ILIKE '%icu%'
      AND try_cast(StartTime AS DOUBLE) IS NOT NULL
      AND try_cast(StopTime AS DOUBLE) >= try_cast(StartTime AS DOUBLE);

    CREATE TEMP TABLE hb AS
    SELECT INP_NO,
           try_cast(LabTime AS DOUBLE) AS t,
           try_cast(LabValue AS DOUBLE) / 10.0 AS hb
    FROM {lab}
    WHERE Item = 'Hemoglobin (Hgb)'
      AND lower(Unit) = 'g/l'
      AND try_cast(LabValue AS DOUBLE) IS NOT NULL
      AND try_cast(LabTime AS DOUBLE) IS NOT NULL;

    CREATE TEMP TABLE rbc AS
    SELECT DISTINCT INP_NO, try_cast(ChartTime AS DOUBLE) AS t
    FROM {nur}
    WHERE NURSING_DESC LIKE '%输入%'
      AND NURSING_DESC LIKE '%悬浮红细胞%'
      AND try_cast(ChartTime AS DOUBLE) IS NOT NULL;

    CREATE TEMP TABLE dead AS
    SELECT INP_NO, 1 AS dead_hosp
    FROM {icd}
    WHERE Status_Discharge = 'Dead'
    GROUP BY 1;
    """)

    note = con.execute(f"""
    SELECT count(*) AS start_notes,
           count(try_cast(ChartTime AS DOUBLE)) AS start_timed,
           count(DISTINCT INP_NO) AS start_patients,
           count(DISTINCT INP_NO) FILTER (WHERE try_cast(ChartTime AS DOUBLE) IS NOT NULL) AS timed_patients
    FROM {nur}
    WHERE NURSING_DESC LIKE '%输入%' AND NURSING_DESC LIKE '%悬浮红细胞%'
    """).fetchdf().iloc[0].to_dict()
    only_untimed = con.execute(f"""
    WITH s AS (
      SELECT INP_NO, count(try_cast(ChartTime AS DOUBLE)) AS timed
      FROM {nur}
      WHERE NURSING_DESC LIKE '%输入%' AND NURSING_DESC LIKE '%悬浮红细胞%'
      GROUP BY 1
    )
    SELECT count(*) FILTER (WHERE timed = 0) AS patients_only_untimed,
           count(*) AS patients_any_start_note
    FROM s
    """).fetchdf().iloc[0].to_dict()

    depts = con.execute("""
    SELECT dept, count(DISTINCT INP_NO) AS admissions
    FROM icu GROUP BY 1 ORDER BY admissions DESC
    """).fetchdf()
    coverage = con.execute(f"""
    WITH allp AS (SELECT DISTINCT INP_NO FROM {base})
    SELECT count(*) AS admissions,
           count(*) FILTER (WHERE INP_NO IN (SELECT INP_NO FROM icu)) AS with_icu_dept
    FROM allp
    """).fetchdf().iloc[0].to_dict()
    hb_audit = con.execute("""
    SELECT count(*) AS labs, count(DISTINCT INP_NO) AS admissions,
           median(hb * 10) AS median_g_per_l, min(hb * 10) AS min_g_per_l, max(hb * 10) AS max_g_per_l
    FROM hb
    """).fetchdf().iloc[0].to_dict()
    death_audit = con.execute(f"""
    WITH icd_dead AS (
      SELECT INP_NO, max(CASE WHEN Status_Discharge = 'Dead' THEN 1 ELSE 0 END) AS dead
      FROM {icd} GROUP BY 1
    ),
    linked AS (
      SELECT d.dead, try_cast(o.Death_Date AS DOUBLE) AS death_h, o.Follow_Vital
      FROM icd_dead d
      JOIN {base} b ON d.INP_NO = b.INP_NO
      LEFT JOIN {outc} o ON b.PATIENT_ID = o.PATIENT_ID
    )
    SELECT dead,
           count(*) AS n,
           count(death_h) AS with_death_hour,
           count(*) FILTER (WHERE Follow_Vital = 'Death') AS followup_death
    FROM linked GROUP BY 1 ORDER BY 1
    """).fetchdf()

    cohort = con.execute(f"""
    WITH inicu AS (
      SELECT h.INP_NO, h.t, h.hb, max(i.t1) AS icu_out
      FROM hb h
      JOIN icu i ON h.INP_NO = i.INP_NO AND h.t BETWEEN i.t0 AND i.t1
      GROUP BY 1, 2, 3
    ),
    idx AS (
      SELECT INP_NO, t, hb, icu_out FROM (
        SELECT *, row_number() OVER (PARTITION BY INP_NO ORDER BY t, hb) AS rn
        FROM inicu
        WHERE hb >= 6.0 AND hb < 8.0
      ) WHERE rn = 1
    ),
    flagged AS (
      SELECT idx.INP_NO, idx.t AS hours, idx.hb AS hb_gdl, idx.icu_out,
             max(CASE WHEN r.t >= idx.t - 6 AND r.t < idx.t THEN 1 ELSE 0 END) AS rbc_prior_6h,
             max(CASE WHEN r.t >= idx.t AND r.t <= idx.t + 6 AND r.t <= idx.icu_out THEN 1 ELSE 0 END) AS tx_6h,
             max(CASE WHEN r.t >= idx.t AND r.t <= idx.t + 24 AND r.t <= idx.icu_out THEN 1 ELSE 0 END) AS tx_24h
      FROM idx
      LEFT JOIN rbc r ON idx.INP_NO = r.INP_NO
      GROUP BY 1, 2, 3, 4
    )
    SELECT f.INP_NO AS inp_no, f.hours, f.hb_gdl, f.icu_out,
           try_cast(b.Age AS DOUBLE) AS age,
           CASE WHEN lower(b.SEX) IN ('male', 'm') THEN 1
                WHEN lower(b.SEX) IN ('female', 'f') THEN 0
                ELSE NULL END AS male,
           coalesce(d.dead_hosp, 0) AS dead_hosp,
           coalesce(f.rbc_prior_6h, 0) AS rbc_prior_6h,
           coalesce(f.tx_6h, 0) AS tx_6h,
           coalesce(f.tx_24h, 0) AS tx_24h
    FROM flagged f
    LEFT JOIN {base} b ON f.INP_NO = b.INP_NO
    LEFT JOIN dead d ON f.INP_NO = d.INP_NO
    """).fetchdf()
    con.close()

    for col in ("hours", "hb_gdl", "icu_out", "age", "male", "dead_hosp", "rbc_prior_6h", "tx_6h", "tx_24h"):
        cohort[col] = pd.to_numeric(cohort[col], errors="coerce")
    cohort["dead_hosp"] = cohort["dead_hosp"].fillna(0).astype(int)
    cohort["rbc_prior_6h"] = cohort["rbc_prior_6h"].fillna(0).astype(int)
    cohort["tx_6h"] = cohort["tx_6h"].fillna(0).astype(int)
    cohort["tx_24h"] = cohort["tx_24h"].fillna(0).astype(int)

    log(
        f"index {len(cohort):,} prior6 {int(cohort['rbc_prior_6h'].sum()):,} "
        f"tx6 {int(cohort['tx_6h'].sum()):,} tx24 {int(cohort['tx_24h'].sum()):,} "
        f"dead {int(cohort['dead_hosp'].sum()):,}"
    )
    meta = {
        "database": "Zigong Fourth People's Hospital infection ICU, version 1.1",
        "doi": "10.13026/xpt9-z726",
        "pooled": False,
        "preregistered": False,
        "cutoff_gdl": 7.0,
        "cutoff_note": "Exact 7.0 g/dL, which is 70 g/L, is above the cutoff.",
        "hemoglobin": {
            "item": "Hemoglobin (Hgb)",
            "unit": "g/L",
            "scale": "divided by 10 to g/dL",
            "labs": int(hb_audit["labs"]),
            "admissions_with_item": int(hb_audit["admissions"]),
            "median_g_per_l": float(hb_audit["median_g_per_l"]),
            "min_g_per_l": float(hb_audit["min_g_per_l"]),
            "max_g_per_l": float(hb_audit["max_g_per_l"]),
            "not_used": [
                "Total hemoglobin (THB)",
                "Hemoglobin concentration (THB)",
                "Mean hemoglobin (MCH)",
                "Mean hemoglobin concentration (MCHC)",
                "Oxygenated hemoglobin (fo2hb)",
                "Hematocrit (HCT)",
            ],
        },
        "icu_window": {
            "rule": "TransferDept contains ICU. A hemoglobin is in ICU when its hour falls inside such an interval. The index keeps the latest stop among intervals that contain it.",
            "admissions": int(coverage["admissions"]),
            "with_icu_dept": int(coverage["with_icu_dept"]),
            "departments": [
                {"dept": str(r.dept), "admissions": int(r.admissions)}
                for r in depts.itertuples(index=False)
            ],
        },
        "orders": {
            "found": True,
            "source": "dtNursingChart NURSING_DESC, not dtDrugs",
            "definition": (
                "A start is a note containing both 输入 and 悬浮红细胞, "
                "timed by ChartTime in hours from hospital admission. "
                "dtDrugs has no packed red-cell product. Drug_time is not used. "
                "Notes without ChartTime are not counted."
            ),
            "start_notes": int(note["start_notes"]),
            "start_notes_with_charttime": int(note["start_timed"]),
            "patients_with_start_note": int(only_untimed["patients_any_start_note"]),
            "patients_with_timed_start": int(note["timed_patients"]),
            "patients_only_untimed": int(only_untimed["patients_only_untimed"]),
        },
        "death": {
            "outcome": "Status_Discharge Dead on dtICD. This is hospital death.",
            "not_used": "dtOutCome Follow_Vital and Death_Date are follow-up fields.",
            "by_hospital_death": death_audit.to_dict(orient="records"),
        },
        "time_zero": "Hours from hospital admission, as released.",
        "n_index": int(len(cohort)),
    }
    meta["orders"]["index_stays_with_any_timed_flag"] = int(
        ((cohort["tx_6h"] == 1) | (cohort["tx_24h"] == 1) | (cohort["rbc_prior_6h"] == 1)).sum()
    )
    return cohort, meta


def fit_one(name, y, d, r, seed):
    return analysis.summarize(name, y, d, r, analysis.H_PRIMARY, n_boot=analysis.N_BOOT, seed=seed)


def figure(df: pd.DataFrame) -> None:
    rcParams["font.family"] = "Arial"
    rcParams["axes.unicode_minus"] = False
    rcParams["pdf.fonttype"] = 42
    work = df[(df["hb_gdl"] >= 6.0) & (df["hb_gdl"] < 8.0)].copy()
    if work.empty:
        return
    work["bin"] = np.round(work["hb_gdl"], 1)
    rows = []
    for hb, part in work.groupby("bin"):
        n = len(part)
        p = part["tx_6h"].mean()
        se = np.sqrt(p * (1 - p) / n) if n else np.nan
        dth = part["dead_hosp"].mean()
        rows.append((hb, n, p, se, dth, np.sqrt(dth * (1 - dth) / n) if n else np.nan))
    tab = pd.DataFrame(rows, columns=["hb", "n", "tx", "tx_se", "dead", "dead_se"]).sort_values("hb")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    for ax, col, se, title in (
        (axes[0], "tx", "tx_se", "A  Red-cell infusion start within 6 hours"),
        (axes[1], "dead", "dead_se", "B  Hospital mortality"),
    ):
        ax.errorbar(tab["hb"], tab[col], yerr=1.96 * tab[se], fmt="o", ms=3.5, color="#0072B2", lw=0.8)
        ax.axvline(7.0, color="0.4", ls="--", lw=0.7)
        ax.set_ylim(0, 1)
        ax.set_xlim(5.9, 8.0)
        ax.set_xlabel("Hemoglobin, g/dL", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig8_zigong.png", dpi=300)
    fig.savefig(FIG / "fig8_zigong.pdf")
    plt.close()
    log("figure 8 written")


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


def main() -> None:
    wait_zip()
    if not (TABLES / "dtLab.csv").exists():
        unpack()
    cohort, meta = build()
    OUT.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(OUT / "zigong_cohort.csv", index=False)
    eligible = cohort[cohort["rbc_prior_6h"] != 1].copy()
    band = eligible[np.abs(eligible["hb_gdl"] - 7.0) <= 0.5 + 1e-9].copy()
    r = band["hb_gdl"].to_numpy(float) - 7.0
    w = np.clip(1.0 - np.abs(r) / analysis.H_PRIMARY, 0, None)
    pos = w > 0
    log(
        f"eligible {len(eligible):,} bandwidth {len(band):,} "
        f"positive weight {int(pos.sum()):,} below {int(((r < 0) & pos).sum()):,} "
        f"above {int(((r >= 0) & pos).sum()):,}"
    )
    log(
        f"bandwidth tx6 {band['tx_6h'].mean() if len(band) else float('nan'):.4f} "
        f"tx24 {band['tx_24h'].mean() if len(band) else float('nan'):.4f} "
        f"dead {band['dead_hosp'].mean() if len(band) else float('nan'):.4f}"
    )
    payload = {
        "label": "separate Zigong infection-ICU replication; not pooled",
        "source": str(RAW),
        "meta": meta,
        "flow": {
            "admissions": meta["icu_window"]["admissions"],
            "admissions_with_icu_department": meta["icu_window"]["with_icu_dept"],
            "index_hb_6_to_8": int(len(cohort)),
            "no_timed_rbc_in_prior_6h": int(len(eligible)),
            "bandwidth_6_5_to_7_5": int(len(band)),
            "positive_kernel_weight": int(pos.sum()),
            "positive_weight_below": int(((r < 0) & pos).sum()),
            "positive_weight_above": int(((r >= 0) & pos).sum()),
        },
        "feasible": bool(meta["orders"]["found"]) and len(band) >= 80,
    }
    if payload["feasible"]:
        y = band["dead_hosp"].to_numpy(float)
        payload["hospital_mortality_6h"] = fit_one(
            "zigong_hospital_mortality_6h", y, band["tx_6h"].to_numpy(float), r, SEED_HOSP
        )
        payload["hospital_mortality_24h"] = fit_one(
            "zigong_hospital_mortality_24h", y, band["tx_24h"].to_numpy(float), r, SEED_HOSP_24
        )
        payload["mean_tx_6h"] = float(band["tx_6h"].mean())
        payload["mean_tx_24h"] = float(band["tx_24h"].mean())
        payload["mean_dead_hosp"] = float(band["dead_hosp"].mean())
        payload["events_tx_6h"] = int(band["tx_6h"].sum())
        payload["events_tx_24h"] = int(band["tx_24h"].sum())
        payload["events_dead_hosp"] = int(band["dead_hosp"].sum())
        payload["continuity"] = [
            analysis.continuity("age", band["age"].to_numpy(float), r, analysis.H_PRIMARY),
            analysis.continuity("male", band["male"].to_numpy(float), r, analysis.H_PRIMARY),
        ]
        figure(eligible)
    else:
        log("not feasible: no timed red-cell start or bandwidth below 80")
        payload["hospital_mortality_6h"] = None
    (OUT / "zigong_rd.json").write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2) + "\n")
    locked = json.loads((OUT / "results.json").read_text())
    if locked["primary_6h"]["itt"] != LOCKED_ITT:
        raise SystemExit("results.json was modified")
    log("zigong_rd.json written")


if __name__ == "__main__":
    main()
