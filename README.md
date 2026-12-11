# Hemoglobin 7.0 g/dL regression discontinuity

DuckDB queries and Python scripts for a fuzzy regression discontinuity at a laboratory hemoglobin of 7.0 g/dL. The queries are inside the Python files. This archive contains no separate DuckDB database.

The locked primary fit uses each adult patient's first intensive care stay in MIMIC-IV version 3.1, a bandwidth of 0.5 g/dL, a triangular kernel, and local linear regression. The primary treatment is a packed red-cell transfusion started in the intensive care unit within 6 hours. The primary outcome is death by 30 days. The primary bootstrap uses 2,000 stay resamples and seed 20261209. A transfusion-specific ratio is reported by the code only when the locked rule is met: the first-stage F statistic is at least 10, and the bootstrap first stage is nonpositive in no more than 5% of draws.

eICU and the Zigong infection cohort are separate replications. They are not pooled with MIMIC-IV.

## What is not in this repository

Individual-level records are not included and must not be added. That covers cohort tables, extracts, Parquet files, and DuckDB database files. PhysioNet credentials are not included.

MIMIC-IV version 3.1 (doi:10.13026/kpb9-mt58), the eICU Collaborative Research Database version 2.0 (doi:10.13026/C2WM1R), and the Zigong infection cohort version 1.1 (doi:10.13026/xpt9-z726) remain on PhysioNet for credentialed users. This archive does not grant access to those databases and does not permit redistribution of them. The MIT license covers this code only.

## Environment

The locked estimates were produced with Python 3.14, DuckDB 2.0.1, NumPy 2.5.5, pandas 2.3.3, and matplotlib 3.11.2. The rdrobust package was not used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set these variables to local credentialed extracts before running a script:

| Variable | Directory |
| --- | --- |
| `MIMIC_IV_DIR` | MIMIC-IV v3.1 root, containing `hosp/` and `icu/` |
| `EICU_DIR` | eICU-CRD v2.0 root, containing `patient.csv.gz` and `treatment.csv.gz` |
| `ZIGONG_DIR` | Zigong v1.1 root, containing `DataTables/` and `DataTables.zip` |

`analysis.py` reads `MIMIC_IV_DIR` when it builds the cohort. The eICU and Zigong scripts read their own variable. They import `analysis.py` for the estimator and do not read MIMIC-IV unless `analysis.py` itself is run.

```bash
export MIMIC_IV_DIR=/path/to/mimiciv/3.1
python analysis.py
```

A rerun with these versions, this cutoff, this bandwidth, and these seeds is the reproduction. A run that changes the seed, the cutoff, the bandwidth, or the 2,000-draw count is not the locked primary.

`chest_figures.py` reads cohort files written by the other scripts. It does not rebuild those files.

## Scripts

| File | Role |
| --- | --- |
| `analysis.py` | MIMIC-IV cohort in DuckDB, and the locked local-linear estimator |
| `posthoc.py` | Blood-gas hemoglobin, chart hemoglobin, troponin, and volume |
| `posthoc_extend.py` | Later outcomes and subgroups |
| `posthoc_exclude.py` | Pre-index blood-gas hemoglobin below 7.0 g/dL, and endoscopic hemostasis dated before the index |
| `eicu_rd.py` | Separate eICU replication |
| `eicu_extend.py` | eICU splits and outcomes |
| `eicu_intake.py` | eICU intake-and-output red-cell check |
| `zigong_rd.py` | Separate Zigong replication |
| `zigong_bounds.py` | Zigong honest intervals and untimed-note bounds |
| `chest_figures.py` | Manuscript figures from the local cohort files |

## Citation

Zhensheng Dai. Analysis code: fuzzy regression discontinuity for intensive care red-cell transfusion at hemoglobin 7.0 g/dL. Version 1.0.2. 2026. https://doi.org/10.5281/zenodo.25103536

Version 1.0.2 changes only the figure layout. The e-Figure 1 axis ends at 7.98 g/dL, and the e-Figure 2 risk table is aligned to the 0, 6, 12, 18, and 24 hour ticks. The estimators are unchanged.

The same files are at https://github.com/tongyuanzhongzhi/hb70-rbc-regression-discontinuity.

## License

MIT. See `LICENSE`.
