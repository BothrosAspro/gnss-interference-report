# Interference report: swinney_NB_Testing_raw_1002

- Center frequency: 0.000 MHz, sample rate 16.368 MHz
- Blocks of 1 ms analyzed: 1
- Classes per block: {'wideband': 1}
- **Verdict: wideband**

| Feature (median over blocks) | Value | Threshold |
|---|---|---|
| peak_db | 21.273 | > 2.17 dB = detected |
| occupancy | 0.664 | < 0.30 = narrowband |
| sweep | 0.016 | > 0.30 = chirp |
| sweep_rate_mhz_us | 0.164 | - |

Detection only: this tool never transmits. Thresholds are example values.

![PSD and spectrogram](plot.png)
