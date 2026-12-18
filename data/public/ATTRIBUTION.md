# Attribution

The files in this folder are converted to SigMF from:

C. J. Swinney and J. C. Woods, "Raw IQ dataset for GNSS GPS jamming signal
classification", Zenodo, 2021. https://doi.org/10.5281/zenodo.4629685

License: Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/

Changes: one file per class from the Training split, plus one NB file from the
Testing split (used as a documented failure example), converted from MATLAB
.mat (complex128) to SigMF cf32_le by `tools/convert_swinney.py`. The sample
rate (16.368 MHz) is inferred from 16368 samples per 1 ms file. No other change.
