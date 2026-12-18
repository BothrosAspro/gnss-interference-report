# Interference report: wideband

- Center frequency: 1575.420 MHz, sample rate 16.368 MHz
- Blocks of 1 ms analyzed: 4
- Classes per block: {'wideband': 4}
- **Verdict: wideband**

| Feature (median over blocks) | Value | Threshold |
|---|---|---|
| peak_db | 23.474 | > 2.17 dB = detected |
| occupancy | 0.617 | < 0.30 = narrowband |
| sweep | 0.044 | > 0.30 = chirp |
| sweep_rate_mhz_us | 0.401 | - |

With clean reference: power rise +20.06 dB, INR 20.02 dB

Detection only: this tool never transmits. Thresholds are example values.

![PSD and spectrogram](plot.png)
