#!/usr/bin/env python3
"""eICU intakeOutput red-cell check. Does not replace the treatment-table replication.

The primary eICU treatment remains a treatmentstring containing
"packed red blood cells". This script asks whether intakeOutput records
a red-cell volume on the same stays. It does not rewrite results.json,
eicu results, or the cohort file. The ratio is not saved.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import analysis

ROOT = Path(__file__).resolve().parent
EICU = Path(analysis.data_dir("EICU_DIR"))
OUT = ROOT / "output"
COHORT = OUT / "eicu_cohort.csv"
LOCKED_ITT = -0.017722070335625117
SEED_IO = 20261310
SEED_UNION = 20261311

RED_SQL = """
lower(celllabel) IN ('prbcs', 'prbc')
OR lower(celllabel) LIKE '%transfuse red blood cells%'
OR lower(celllabel) LIKE '%packed rbc%'
OR lower(celllabel) LIKE '%leukoreduced packed rbcs%'
"""


def strip(fit: dict) -> dict:
    fit = dict(fit)
    fit["late"] = None
    fit["late_ci"] = [None, None]
    fit["interpret_late"] = False
    fit["ratio_reported"] = False
    return fit


def main() -> None:
    locked = json.loads((OUT / "results.json").read_text())
    if abs(locked["primary_6h"]["itt"] - LOCKED_ITT) > 1e-12:
        raise SystemExit("locked MIMIC ITT changed; stop")
    cohort = pd.read_csv(COHORT)
    eligible = cohort[(cohort["elective"] != 1) & (cohort["rbc_prior_6h"] != 1)].copy()
    band = eligible[np.abs(eligible["hb_gdl"] - 7.0) <= 0.5 + 1e-9].copy()
    keys = band[["patientunitstayid", "index_off", "unitdischargeoffset", "hospitalid", "hb_gdl", "tx_6h", "hospital_records_rbc"]].copy()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.register("band", keys)
    io = str(EICU / "intakeOutput.csv.gz")
    flags = con.execute(
        f"""
        WITH red AS (
          SELECT patientunitstayid, intakeoutputoffset AS off, celllabel
          FROM read_csv_auto('{io}')
          WHERE {RED_SQL}
        )
        SELECT b.patientunitstayid,
          MAX(CASE WHEN r.off >= b.index_off - 360 AND r.off < b.index_off THEN 1 ELSE 0 END) AS io_prior_6h,
          MAX(CASE WHEN r.off >= b.index_off AND r.off <= b.index_off + 360
                    AND r.off <= b.unitdischargeoffset THEN 1 ELSE 0 END) AS io_6h,
          MAX(CASE WHEN r.off >= b.index_off AND r.off <= b.index_off + 1440
                    AND r.off <= b.unitdischargeoffset THEN 1 ELSE 0 END) AS io_24h
        FROM band b
        LEFT JOIN red r ON b.patientunitstayid = r.patientunitstayid
        GROUP BY b.patientunitstayid
        """
    ).df()
    labels = con.execute(
        f"""
        SELECT lower(celllabel) AS lab, count(*) AS n, count(DISTINCT patientunitstayid) AS stays
        FROM read_csv_auto('{io}')
        WHERE {RED_SQL}
        GROUP BY 1
        ORDER BY n DESC
        """
    ).fetchall()
    con.close()
    m = keys.merge(flags, on="patientunitstayid", how="left")
    for col in ("io_prior_6h", "io_6h", "io_24h"):
        m[col] = m[col].fillna(0).astype(int)
    m["union_6h"] = ((m["tx_6h"] == 1) | (m["io_6h"] == 1)).astype(int)
    r = m["hb_gdl"].to_numpy(float) - 7.0
    y = np.zeros(len(m))
    io_fit = strip(analysis.summarize("eicu_intakeoutput_6h", y, m["io_6h"].to_numpy(float), r, analysis.H_PRIMARY, seed=SEED_IO))
    union_fit = strip(analysis.summarize("eicu_treatment_or_intake_6h", y, m["union_6h"].to_numpy(float), r, analysis.H_PRIMARY, seed=SEED_UNION))
    weight = 1 - np.abs(r) / analysis.H_PRIMARY
    pos = weight > 0
    below = pos & (r < 0)
    above = pos & (r >= 0)

    def rate(mask, col):
        part = m.loc[mask]
        return {"n": int(len(part)), "events": int(part[col].sum()), "rate": float(part[col].mean()) if len(part) else None}

    payload = {
        "label": "eICU intakeOutput red-cell sensitivity; not the primary replication; ratio not reported",
        "prespecified": False,
        "cutoff_moved": False,
        "pooled": False,
        "labels": [{"label": a, "rows": int(b), "stays": int(c)} for a, b, c in labels],
        "excluded_examples": ["blood loss", "plasma", "platelet", "cryoprecipitate", "saline for blood administration"],
        "bandwidth_n": int(len(m)),
        "treatment_table_6h": rate(np.ones(len(m), dtype=bool), "tx_6h"),
        "intakeoutput_6h": rate(np.ones(len(m), dtype=bool), "io_6h"),
        "union_6h": rate(np.ones(len(m), dtype=bool), "union_6h"),
        "intake_without_treatment_6h": int(((m["tx_6h"] == 0) & (m["io_6h"] == 1)).sum()),
        "treatment_without_intake_6h": int(((m["tx_6h"] == 1) & (m["io_6h"] == 0)).sum()),
        "both_6h": int(((m["tx_6h"] == 1) & (m["io_6h"] == 1)).sum()),
        "hospitals_without_treatment_string": rate(m["hospital_records_rbc"].to_numpy() == 0, "io_6h"),
        "positive_weight": {
            "below_treatment": rate(below, "tx_6h"),
            "above_treatment": rate(above, "tx_6h"),
            "below_intake": rate(below, "io_6h"),
            "above_intake": rate(above, "io_6h"),
            "below_union": rate(below, "union_6h"),
            "above_union": rate(above, "union_6h"),
        },
        "io_6h_fit": io_fit,
        "union_6h_fit": union_fit,
        "seeds": {"intakeoutput": SEED_IO, "union": SEED_UNION},
    }
    path = OUT / "eicu_intake.json"
    path.write_text(json.dumps(payload, indent=2))
    print("wrote", path)
    print("bandwidth", payload["bandwidth_n"])
    print("tx", payload["treatment_table_6h"])
    print("io", payload["intakeoutput_6h"])
    print("union", payload["union_6h"])
    print("io only", payload["intake_without_treatment_6h"], "tx only", payload["treatment_without_intake_6h"], "both", payload["both_6h"])
    print("IO fit F", io_fit["f_stat"], "FS", io_fit["first_stage"], "CI", io_fit["first_stage_ci"], "boot<=0", io_fit["boot_share_first_stage_nonpositive"])
    print("union fit F", union_fit["f_stat"], "FS", union_fit["first_stage"], "CI", union_fit["first_stage_ci"], "boot<=0", union_fit["boot_share_first_stage_nonpositive"])


if __name__ == "__main__":
    main()
