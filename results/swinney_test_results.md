# Swinney test split: one-time evaluation

Files: 1500 (manifest: `results/swinney_test_manifest.sha256`). DME is shown but not scored.

## Summary

- Detection (jammed files not called clean): 100.0 % (1000/1000; 95 % CI 99.6-100.0)
- False alarms (NoJam files not called clean): 0.4 % (1/250; 95 % CI 0.1-2.2)
- Coverage (scored files that got a class, not "weak"): 99.9 % (1249/1250; 95 % CI 99.5-100.0)
- Accuracy among classified files: 80.5 % (1006/1249; 95 % CI 78.3-82.6)
- Accuracy with forced class (no "weak"): 80.5 % (1006/1250; 95 % CI 78.2-82.6)

## Confusion matrix (with "weak" = not classified)

| True class | Expected | clean | weak | narrowband | wideband | chirp |
|---|---|---|---|---|---|---|
| NoJam | clean | 249 | 1 | 0 | 0 | 0 |
| NB | narrowband | 0 | 0 | 52 | 198 | 0 |
| SingleAM | narrowband | 0 | 0 | 250 | 0 | 0 |
| SingleFM | narrowband | 0 | 0 | 250 | 0 | 0 |
| SingleChirp | chirp | 0 | 0 | 11 | 34 | 205 |
| DME | out of scope | 0 | 9 | 241 | 0 | 0 |

## Confusion matrix, forced class (classify_db ignored)

| True class | Expected | clean | weak | narrowband | wideband | chirp |
|---|---|---|---|---|---|---|
| NoJam | clean | 249 | 0 | 1 | 0 | 0 |
| NB | narrowband | 0 | 0 | 52 | 198 | 0 |
| SingleAM | narrowband | 0 | 0 | 250 | 0 | 0 |
| SingleFM | narrowband | 0 | 0 | 250 | 0 | 0 |
| SingleChirp | chirp | 0 | 0 | 11 | 34 | 205 |
| DME | out of scope | 0 | 0 | 250 | 0 | 0 |

Per-class recall: NoJam 99.6 % (249/250; 95 % CI 97.8-99.9), NB 20.8 % (52/250; 95 % CI 16.2-26.3), SingleAM 100.0 % (250/250; 95 % CI 98.5-100.0), SingleFM 100.0 % (250/250; 95 % CI 98.5-100.0), SingleChirp 82.0 % (205/250; 95 % CI 76.8-86.3)
