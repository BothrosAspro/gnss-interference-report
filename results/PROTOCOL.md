# Frozen evaluation protocol (Swinney test split)

Committed before the test split was classified for the first time.

- Files: every `.mat` under `Raw_IQ_Dataset/Testing/` of Zenodo record 4629685
  (`Raw_IQ_Dataset.zip`, md5 8d09366b09d17bef49c8a256b7539dca, Version 1)
  (250 per class, 1500 total). SHA-256 of each file: `swinney_test_manifest.sha256`,
  added in the next commit once the download finishes, still before the first run.
- Code: `gnss_interference_report.py` (features, `classify`, `THRESHOLDS`) and
  `tools/evaluate_swinney.py` exactly as in this commit.
- Class mapping: NoJam -> clean; NB, SingleAM, SingleFM -> narrowband;
  SingleChirp -> chirp; DME -> out of scope (pulsed; shown, not scored).
- How thresholds were chosen: `peak_db` and `occupancy` are the 99.9th percentile
  of clean synthetic noise. `sweep`, `classify_db` and `narrow_max` were chosen by
  hand while looking at 20 files per class of the Swinney Training split.
- Metrics: detection, false alarms, coverage (not "weak"), accuracy among
  classified files, accuracy with forced class; 95 % Wilson intervals.
- The test is run once. Bugs found afterwards are published as errata; thresholds
  are not changed.
