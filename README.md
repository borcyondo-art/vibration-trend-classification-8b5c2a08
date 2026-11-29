# Vibration Trend Classification and Onset Estimation

[![bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![prize](https://img.shields.io/badge/prize-%2420_USDC-green)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![deadline](https://img.shields.io/badge/deadline-6_Dec_2026_21%3A00_WIB-orange)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` (Python 3.13, standard library only, no network) reads one JSON
line per `.in` file from `MAKEFUN_INPUT_DIR` and writes one JSON line per
matching `.out` file to `MAKEFUN_OUTPUT_DIR`: a trend label
(`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and the onset time of any change.

It works in log space: low inactive floor readings are excluded via the
largest gap in sorted log values, isolated glitches are replaced for
level estimation only, and a three-segment split finds the change. The
confirmation rules (at least 15 active readings spanning at least 14 days,
at least 6 before onset spanning 10 days, at least 7 after onset spanning
14 days) and the tail-only rule C decide `insufficient_data`; onset is the
midpoint of the active readings bracketing the first sustained departure
(refined by trend extrapolation for slow rises).
