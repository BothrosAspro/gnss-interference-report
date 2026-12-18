# Interference report: chirp

- Center frequency: 1575.420 MHz, sample rate 16.368 MHz
- Blocks of 1 ms analyzed: 4
- Classes per block: {'chirp': 4}
- **Verdict: chirp**

| Feature (median over blocks) | Value | Threshold |
|---|---|---|
| peak_db | 21.420 | > 2.17 dB = detected |
| occupancy | 0.794 | < 0.30 = narrowband |
| sweep | 0.810 | > 0.30 = chirp |
| sweep_rate_mhz_us | 0.147 | - |

With clean reference: power rise +20.05 dB, INR 20.01 dB

Detection only: this tool never transmits. Thresholds are example values.

![PSD and spectrogram](plot.png)
