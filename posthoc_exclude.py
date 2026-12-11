#!/usr/bin/env python3
"""Post-hoc exclusions added for the CHEST revision.

Does not rewrite results.json, cohort files, or the locked primary bootstrap.
The ratio is stripped from the saved fits. Neither exclusion was in the lock.

1. Blood-gas hemoglobin below 7.0 g/dL in the 6 hours strictly before the
   index laboratory hemoglobin (item 50811, values from 3 up to but not
   including 7.0).
2. Endoscopic hemostasis dated strictly before the index calendar date.
   Same-day procedure codes are counted and kept, because procedures_icd
   has a date and no clock time.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import analysis

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DATA = Path(analysis.DATA)
LOCKED_ITT = -0.017722070335625117
SEED_GAS = 20261320
SEED_ENDO = 20261322
H = 0.5


def strip(fit: dict) -> dict:
    fit = dict(fit)
    fit["late"] = None
    fit["late_ci"] = [None, None]
    fit["interpret_late"] = False
    fit["ratio_reported"] = False
    return fit


def _titles(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    path = str(DATA / "hosp" / "d_icd_procedures.csv.gz")
    return con.execute(
        f"""
        SELECT icd_code, icd_version, long_title
        FROM read_csv_auto('{path}')
        """
    ).df()


# Luminal endoscopic hemostasis only. "Percutaneous endoscopic" is a
# laparoscopic approach and is not an upper or lower endoscopy.
GI_ENDO_HEMOSTASIS = {
    ("4443", 9),      # Endoscopic control of gastric or duodenal bleeding
    ("0W3P8ZZ", 10),  # Control bleeding in the gastrointestinal tract, via natural or artificial opening endoscopic
    ("XW0G886", 10),  # Mineral-based topical hemostatic agent into the upper GI tract, endoscopic
    ("XW0H886", 10),  # Mineral-based topical hemostatic agent into the lower GI tract, endoscopic
}


def endoscopic_codes(titles: pd.DataFrame) -> pd.DataFrame:
    keep = []
    wanted = {(code, version) for code, version in GI_ENDO_HEMOSTASIS}
    for row in titles.itertuples(index=False):
        code = str(row.icd_code)
        version = int(row.icd_version)
        if (code, version) in wanted:
            keep.append({
                "icd_code": code,
                "icd_version": version,
                "long_title": str(row.long_title),
            })
            wanted.remove((code, version))
    if wanted:
        raise SystemExit(f"missing procedure codes: {sorted(wanted)}")
    return pd.DataFrame(keep)


def main() -> None:
    locked = json.loads((OUT / "results.json").read_text())
    if abs(locked["primary_6h"]["itt"] - LOCKED_ITT) > 1e-12:
        raise SystemExit("locked MIMIC ITT changed; stop")

    band = pd.read_csv(OUT / "cohort_primary.csv")
    if len(band) != 3410:
        raise SystemExit(f"expected 3410 bandwidth rows, found {len(band)}")
    band["index_time"] = pd.to_datetime(band["index_time"])
    band["index_date"] = band["index_time"].dt.floor("D")

    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    con.register("stays", band[["stay_id", "hadm_id", "index_time", "index_date"]])

    analysis.log("blood-gas hemoglobin before the index")
    gas = con.execute(
        f"""
        SELECT s.stay_id,
               COUNT(*) AS n_low
        FROM stays s
        JOIN read_csv_auto('{(DATA / "hosp" / "labevents.csv.gz").as_posix()}') l
          ON l.hadm_id = s.hadm_id
        WHERE l.itemid = 50811
          AND l.valuenum IS NOT NULL
          AND l.valuenum >= 3
          AND l.valuenum < 7
          AND CAST(l.charttime AS TIMESTAMP) >= s.index_time - INTERVAL '6 hours'
          AND CAST(l.charttime AS TIMESTAMP) < s.index_time
        GROUP BY s.stay_id
        """
    ).df()
    gas_ids = set(gas["stay_id"].astype(np.int64))
    analysis.log(f"bandwidth stays with a prior blood-gas hemoglobin < 7.0: {len(gas_ids)}")

    titles = _titles(con)
    audit = titles[
        titles["long_title"].str.contains("endoscopic control", case=False, na=False)
    ]
    analysis.log("dictionary rows containing 'endoscopic control':\n" + audit.to_string(index=False))
    codes = endoscopic_codes(titles)
    analysis.log("endoscopic hemostasis codes:\n" + codes.to_string(index=False))
    if codes.empty:
        raise SystemExit("no endoscopic hemostasis codes in the dictionary")
    con.register("codes", codes[["icd_code", "icd_version"]])
    proc_path = (DATA / "hosp" / "procedures_icd.csv.gz").as_posix()
    proc = con.execute(
        f"""
        SELECT s.stay_id,
               CAST(p.chartdate AS DATE) AS chartdate,
               p.icd_code,
               p.icd_version,
               CASE
                 WHEN CAST(p.chartdate AS DATE) < CAST(s.index_date AS DATE) THEN 'before'
                 WHEN CAST(p.chartdate AS DATE) = CAST(s.index_date AS DATE) THEN 'same_day'
                 ELSE 'after'
               END AS when_rel
        FROM stays s
        JOIN read_csv_auto('{proc_path}') p ON p.hadm_id = s.hadm_id
        JOIN codes c
          ON p.icd_code = c.icd_code
         AND p.icd_version = c.icd_version
        WHERE p.chartdate IS NOT NULL
        """
    ).df()
    before_ids = set(proc.loc[proc["when_rel"] == "before", "stay_id"].astype(np.int64))
    same_ids = set(proc.loc[proc["when_rel"] == "same_day", "stay_id"].astype(np.int64))
    analysis.log(
        f"endoscopy before index date: {len(before_ids)}; same calendar day, kept: {len(same_ids)}"
    )

    def fit_drop(name: str, drop_ids: set[int], seed: int) -> dict:
        keep = band.loc[~band["stay_id"].isin(drop_ids)].copy()
        y = keep["dead_30"].to_numpy(float)
        d = keep["tx_6h"].to_numpy(float)
        r = keep["hb_gdl"].to_numpy(float) - 7.0
        fit = strip(analysis.summarize(name, y, d, r, H, seed=seed))
        fit["n_bandwidth_kept"] = int(len(keep))
        fit["n_bandwidth_excluded"] = int(len(band) - len(keep))
        fit["seed"] = seed
        return fit

    gas_fit = fit_drop("drop_prior_blood_gas_lt_7", gas_ids, SEED_GAS)
    endo_fit = fit_drop("drop_endoscopic_hemostasis_before_index_date", before_ids, SEED_ENDO)

    # The locked file must still be the file we read.
    again = json.loads((OUT / "results.json").read_text())
    if abs(again["primary_6h"]["itt"] - LOCKED_ITT) > 1e-12:
        raise SystemExit("results.json changed during the post-hoc fits")

    payload = {
        "prespecified": False,
        "cutoff_moved": False,
        "ratio_reported": False,
        "primary_bootstrap_refit": False,
        "blood_gas": {
            "itemid": 50811,
            "rule": "valuenum >= 3 and < 7 in [index-6h, index)",
            "n_bandwidth": int(len(gas_ids)),
            "fit": gas_fit,
        },
        "endoscopic_hemostasis": {
            "codes": codes.to_dict(orient="records"),
            "n_bandwidth_date_before_index": int(len(before_ids)),
            "n_bandwidth_same_calendar_day_not_excluded": int(len(same_ids)),
            "fit": endo_fit,
        },
    }
    dest = OUT / "posthoc_exclude.json"
    dest.write_text(json.dumps(payload, indent=2))
    analysis.log(f"wrote {dest}")


if __name__ == "__main__":
    main()
