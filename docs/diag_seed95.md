# T20: Seed 95 Diagnosis (DIAGNOSIS ONLY — no behaviour change)

Generated: 2026-12-26 22:23  |  Date: 2026-12-26

Seed 95 fails with or without replanning (tilt reaches the 30 deg clamp, ~16 m/s) -> it loses ATTITUDE control, not a guidance problem. This document records facts only; no fixes are proposed.

## Seed 95 (FAILURE)

### Dispersion draws (1-sigma draws for this seed)

| Quantity | Value |
|---|---|:---|
| |dr0| (position dispersion norm) [m] | 9.465 |
| |dv0| (velocity dispersion norm) [m/s] | 1.246 |
| |att0| (attitude dispersion norm) [deg] | 1.882 |
| |omega0| (body-rate dispersion norm) [deg/s] | 1.824 |
| mass dispersion [kg] | +0.54 |
| thrust scale | 1.0227 |
| Isp scale | 1.0019 |
| inertia scale | 0.9221 |
| density scale (rho) | 0.9937 |
| wind vector [m/s] | [-1.18, -2.99, -0.79] |
| pos_disp [m] | [-6.64, -5.82, +3.40] |
| vel_disp [m/s] | [+0.60, +1.09, +0.10] |
| att_disp [deg] | [-0.14, +1.78, +0.59] |
| omega_disp [deg/s] | [+1.73, -0.58, +0.10] |

Touchdown: passed=False, speed=17.07 m/s, horiz_err=34.40 m, tilt=30.70 deg, max_gimbal=11.60 deg, t_td=53.10 s

### 1 Hz diagnostic table (t = 0 .. touchdown)

| t [s] | tilt_ref [deg] | tilt_cmd [deg] | tilt_act [deg] | att err [deg] | |ω| [deg/s] | gim cmd [deg] | gim act [deg] | gim rate [deg/s] | throttle | MEKF att err [deg] | mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|    0 |          0.48 |          0.09 |          1.82 |         1.93 |        1.82 |       0.87 |       1.04 |          0.00 |     0.420 |              3.13 | MEKF |
|    1 |          0.48 |          2.09 |          0.87 |         1.92 |        2.28 |       1.46 |       2.15 |          8.54 |     0.140 |              1.33 | MEKF |
|    2 |          0.48 |          1.78 |          0.62 |         3.39 |        2.21 |       1.75 |       1.16 |         11.93 |     0.213 |              0.90 | MEKF |
|    3 |          0.48 |          1.57 |          1.85 |         5.33 |        2.01 |       1.82 |       1.76 |         12.37 |     0.224 |              0.71 | MEKF |
|    4 |          0.48 |          1.71 |          2.15 |         7.05 |        1.83 |       2.45 |       2.44 |         18.56 |     0.219 |              0.43 | MEKF |
|    5 |          0.48 |          2.73 |          1.39 |         8.59 |        2.15 |       3.24 |       2.53 |         55.05 |     0.211 |              0.33 | MEKF |
|    6 |          0.48 |          3.13 |          1.07 |        10.28 |        2.22 |       1.37 |       0.96 |         37.31 |     0.216 |              0.26 | MEKF |
|    7 |          0.48 |          2.92 |          1.97 |        12.13 |        2.01 |       0.85 |       1.02 |         10.24 |     0.209 |              0.34 | MEKF |
|    8 |          0.48 |          2.05 |          2.55 |        13.95 |        1.75 |       1.21 |       0.68 |         23.26 |     0.216 |              0.14 | MEKF |
|    9 |          0.48 |          1.46 |          2.46 |        15.63 |        1.80 |       1.93 |       1.36 |         19.56 |     0.214 |              0.30 | MEKF |
|   10 |          0.48 |          1.20 |          2.15 |        17.28 |        1.84 |       1.10 |       0.69 |         44.11 |     0.217 |              0.54 | MEKF |
|   11 |          0.48 |          1.04 |          1.92 |        18.97 |        1.79 |       0.75 |       1.19 |         11.72 |     0.215 |              0.49 | MEKF |
|   12 |          0.48 |          0.73 |          1.65 |        20.66 |        1.80 |       0.65 |       0.38 |         30.08 |     0.216 |              0.63 | MEKF |
|   13 |          0.48 |          0.98 |          1.20 |        22.35 |        1.85 |       1.54 |       1.26 |         53.74 |     0.219 |              0.70 | MEKF |
|   14 |          0.43 |          1.16 |          0.73 |        24.07 |        1.83 |       1.61 |       0.78 |         59.76 |     0.215 |              0.57 | MEKF |
|   15 |          0.43 |          1.21 |          0.56 |        25.79 |        1.77 |       0.65 |       0.83 |         48.06 |     0.214 |              0.33 | MEKF |
|   16 |          0.45 |          1.34 |          0.87 |        27.52 |        1.81 |       1.42 |       1.54 |         34.05 |     0.214 |              0.42 | MEKF |
|   17 |          1.34 |          2.71 |          1.24 |        29.24 |        1.82 |       1.00 |       0.64 |         16.35 |     0.190 |              0.11 | MEKF |
|   18 |          2.20 |          3.84 |          1.79 |        30.97 |        1.82 |       0.80 |       0.21 |         20.65 |     0.181 |              0.09 | MEKF |
|   19 |          2.20 |          4.48 |          2.53 |        32.69 |        2.02 |       1.87 |       1.89 |         28.21 |     0.178 |              0.29 | MEKF |
|   20 |          2.20 |          4.49 |          3.57 |        34.43 |        2.09 |       1.05 |       0.99 |         30.59 |     0.177 |              0.38 | MEKF |
|   21 |          2.20 |          3.60 |          4.34 |        36.18 |        1.86 |       1.28 |       1.30 |         49.32 |     0.181 |              0.25 | MEKF |
|   22 |          2.20 |          2.49 |          4.26 |        37.89 |        1.80 |       0.62 |       0.63 |         18.75 |     0.183 |              0.26 | MEKF |
|   23 |          2.20 |          1.87 |          3.84 |        39.59 |        1.97 |       1.49 |       1.71 |         27.07 |     0.182 |              0.14 | MEKF |
|   24 |          2.20 |          1.31 |          3.28 |        41.29 |        2.11 |       1.83 |       1.60 |         28.81 |     0.179 |              0.21 | MEKF |
|   25 |          2.20 |          0.53 |          2.75 |        43.02 |        2.09 |       0.90 |       0.53 |         26.84 |     0.179 |              0.19 | MEKF |
|   26 |          2.20 |          0.69 |          2.18 |        44.74 |        1.91 |       1.30 |       1.91 |         23.42 |     0.184 |              0.15 | MEKF |
|   27 |          2.20 |          1.48 |          1.54 |        46.45 |        1.85 |       1.11 |       0.71 |         30.21 |     0.184 |              0.40 | MEKF |
|   28 |          2.20 |          2.53 |          0.74 |        48.16 |        2.12 |       1.99 |       2.05 |         20.66 |     0.184 |              0.45 | MEKF |
|   29 |          2.20 |          3.59 |          0.75 |        49.86 |        2.26 |       1.23 |       1.60 |          3.81 |     0.185 |              0.18 | MEKF |
|   30 |          2.20 |          4.10 |          1.89 |        51.57 |        2.11 |       1.79 |       1.39 |         20.12 |     0.187 |              0.47 | MEKF |
|   31 |          2.20 |          4.95 |          3.02 |        53.27 |        2.32 |       1.50 |       1.84 |         11.93 |     0.182 |              0.56 | MEKF |
|   32 |          2.20 |          5.17 |          4.27 |        54.96 |        2.51 |       2.36 |       1.85 |         33.16 |     0.188 |              0.30 | MEKF |
|   33 |          2.20 |          4.87 |          5.21 |        56.66 |        2.27 |       1.85 |       1.70 |         22.93 |     0.189 |              0.22 | MEKF |
|   34 |          2.20 |          4.57 |          5.69 |        58.33 |        2.47 |       1.62 |       1.60 |         20.93 |     0.190 |              0.31 | MEKF |
|   35 |          2.20 |          4.22 |          5.99 |        60.00 |        2.62 |       2.21 |       1.79 |         23.75 |     0.192 |              0.29 | MEKF |
|   36 |          2.20 |          3.72 |          5.99 |        61.66 |        2.79 |       2.21 |       1.86 |         19.60 |     0.191 |              0.18 | MEKF |
|   37 |          2.20 |          3.19 |          5.82 |        63.33 |        3.12 |       2.05 |       2.48 |         25.30 |     0.193 |              0.35 | MEKF |
|   38 |          2.20 |          2.57 |          5.85 |        65.02 |        3.05 |       2.15 |       2.68 |         22.20 |     0.188 |              0.53 | MEKF |
|   39 |          2.20 |          2.78 |          5.83 |        66.69 |        3.19 |       3.75 |       3.60 |         19.40 |     0.191 |              0.52 | MEKF |
|   40 |          2.20 |          4.43 |          5.39 |        68.28 |        3.65 |       2.54 |       2.88 |         21.69 |     0.195 |              0.18 | MEKF |
|   41 |          2.20 |          6.57 |          5.52 |        69.85 |        4.23 |       3.07 |       3.62 |         13.49 |     0.193 |              0.23 | MEKF |
|   42 |          0.00 |          9.43 |          6.50 |        71.23 |        4.72 |       4.36 |       4.49 |         25.29 |     0.169 |              0.62 | MEKF-POST-GATE |
|   43 |          0.00 |         10.44 |          8.42 |        72.85 |        5.22 |       2.80 |       2.64 |         17.45 |     0.165 |              0.18 | MEKF-POST-GATE |
|   44 |          0.00 |         10.54 |         11.11 |        74.51 |        5.15 |       6.18 |       6.11 |          5.19 |     0.166 |              0.29 | MEKF-POST-GATE |
|   45 |          0.00 |         10.81 |         13.07 |        75.99 |        5.82 |       7.35 |       7.20 |         57.91 |     0.168 |              0.44 | MEKF-POST-GATE |
|   46 |          0.00 |         11.91 |         14.26 |        77.17 |        6.77 |       6.93 |       6.69 |         22.54 |     0.170 |              0.34 | MEKF-POST-GATE |
|   47 |          0.00 |         13.78 |         15.49 |        78.16 |        7.95 |       6.34 |       6.56 |         21.56 |     0.170 |              0.34 | MEKF-POST-GATE |
|   48 |          0.00 |         15.64 |         17.38 |        79.05 |        8.84 |       8.50 |       8.31 |         31.17 |     0.173 |              0.45 | MEKF-POST-GATE |
|   49 |          0.00 |         17.87 |         19.61 |        79.75 |        9.93 |       8.89 |       8.36 |         33.18 |     0.175 |              0.52 | MEKF-POST-GATE |
|   50 |          0.00 |         20.08 |         22.42 |        80.24 |       11.13 |      10.44 |       9.97 |         57.09 |     0.180 |              0.46 | MEKF-POST-GATE |
|   51 |          0.00 |         21.83 |         25.15 |        80.35 |       11.90 |      12.14 |      11.41 |          9.99 |     0.189 |              0.44 | MEKF-POST-GATE |
|   52 |          0.00 |         24.68 |         27.46 |        79.87 |       13.86 |      10.28 |      10.39 |         37.23 |     0.193 |              0.53 | MEKF-POST-GATE |
|   53 |          0.00 |         26.73 |         30.40 |        79.01 |       15.12 |      12.27 |      12.25 |          7.02 |     0.203 |              0.46 | MEKF-POST-GATE |

### First-time events

|att err| > 5 deg: t=3.0 s  |  gimbal within 0.5 deg of 15 deg: t=n/a s  |  gimbal rate at 20 deg/s limit: t=5.0 s  |  tilt clamp active (30 deg): t=n/a s  |  MEKF att err > 1 deg: t=0.0 s


## Seed 0 (REFERENCE)

### Dispersion draws (1-sigma draws for this seed)

| Quantity | Value |
|---|---|:---|
| |dr0| (position dispersion norm) [m] | 20.567 |
| |dv0| (velocity dispersion norm) [m/s] | 3.076 |
| |att0| (attitude dispersion norm) [deg] | 0.968 |
| |omega0| (body-rate dispersion norm) [deg/s] | 0.824 |
| mass dispersion [kg] | +20.53 |
| thrust scale | 0.9959 |
| Isp scale | 1.0031 |
| inertia scale | 0.9573 |
| density scale (rho) | 1.0122 |
| wind vector [m/s] | [+0.89, +0.67, +2.99] |
| pos_disp [m] | [+17.64, +4.00, +9.79] |
| vel_disp [m/s] | [+2.24, +1.87, -0.98] |
| att_disp [deg] | [+0.95, -0.15, -0.10] |
| omega_disp [deg/s] | [+0.07, +0.73, +0.38] |

Touchdown: passed=True, speed=0.85 m/s, horiz_err=1.18 m, tilt=0.88 deg, max_gimbal=3.30 deg, t_td=57.06 s

### 1 Hz diagnostic table (t = 0 .. touchdown)

| t [s] | tilt_ref [deg] | tilt_cmd [deg] | tilt_act [deg] | att err [deg] | |ω| [deg/s] | gim cmd [deg] | gim act [deg] | gim rate [deg/s] | throttle | MEKF att err [deg] | mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|    0 |          0.82 |          1.16 |          0.11 |         1.16 |        0.82 |       4.54 |       2.26 |          0.00 |     0.198 |              0.75 | MEKF |
|    1 |          0.82 |          1.63 |          0.38 |         1.53 |        0.50 |       2.94 |       3.09 |         13.82 |     0.197 |              0.43 | MEKF |
|    2 |          0.82 |          2.48 |          0.80 |         1.39 |        1.23 |       1.38 |       1.55 |         25.53 |     0.198 |              0.48 | MEKF |
|    3 |          0.82 |          2.53 |          1.71 |         1.57 |        1.20 |       1.53 |       1.58 |         37.99 |     0.202 |              0.28 | MEKF |
|    4 |          0.82 |          2.07 |          2.19 |         1.87 |        0.57 |       1.38 |       1.40 |         24.92 |     0.199 |              0.67 | MEKF |
|    5 |          0.82 |          2.13 |          2.02 |         1.83 |        0.93 |       1.87 |       1.73 |         16.54 |     0.198 |              0.67 | MEKF |
|    6 |          0.82 |          2.38 |          1.47 |         1.84 |        1.55 |       1.32 |       1.23 |         53.93 |     0.200 |              0.77 | MEKF |
|    7 |          0.82 |          1.97 |          1.96 |         2.67 |        0.88 |       2.77 |       2.87 |         23.58 |     0.200 |              0.53 | MEKF |
|    8 |          0.82 |          1.21 |          2.15 |         2.94 |        0.27 |       2.05 |       1.82 |         35.75 |     0.202 |              0.61 | MEKF |
|    9 |          0.82 |          1.13 |          1.74 |         2.64 |        0.54 |       0.28 |       0.42 |         37.41 |     0.204 |              0.60 | MEKF |
|   10 |          0.82 |          1.29 |          1.20 |         2.25 |        0.75 |       1.18 |       1.20 |         32.13 |     0.202 |              0.65 | MEKF |
|   11 |          0.82 |          1.56 |          0.80 |         1.95 |        0.66 |       0.23 |       0.72 |         12.18 |     0.201 |              0.59 | MEKF |
|   12 |          0.82 |          1.40 |          0.94 |         1.90 |        0.29 |       1.57 |       1.31 |         21.43 |     0.204 |              0.61 | MEKF |
|   13 |          0.82 |          1.54 |          1.16 |         2.00 |        0.32 |       1.08 |       0.33 |         38.89 |     0.202 |              0.43 | MEKF |
|   14 |          0.82 |          1.30 |          1.40 |         2.13 |        0.19 |       0.56 |       0.86 |         22.66 |     0.208 |              0.56 | MEKF |
|   15 |          0.82 |          0.96 |          1.39 |         2.19 |        0.12 |       1.90 |       1.78 |         50.44 |     0.210 |              0.64 | MEKF |
|   16 |          0.82 |          0.89 |          1.56 |         2.30 |        0.29 |       0.12 |       0.53 |         22.86 |     0.203 |              0.60 | MEKF |
|   17 |          0.82 |          0.79 |          1.67 |         2.40 |        0.09 |       0.55 |       0.53 |         39.02 |     0.210 |              0.67 | MEKF |
|   18 |          0.82 |          0.78 |          1.43 |         2.40 |        0.39 |       0.81 |       0.35 |         10.71 |     0.207 |              0.67 | MEKF |
|   19 |          0.82 |          1.17 |          1.04 |         2.43 |        0.53 |       2.29 |       1.62 |         41.70 |     0.213 |              0.78 | MEKF |
|   20 |          1.98 |          1.35 |          1.07 |         3.69 |        0.91 |       2.16 |       1.89 |         52.23 |     0.173 |              0.56 | MEKF |
|   21 |          2.28 |          2.84 |          0.98 |         4.14 |        0.92 |       1.94 |       1.71 |         13.77 |     0.177 |              0.33 | MEKF |
|   22 |          2.28 |          3.83 |          0.88 |         3.87 |        1.01 |       2.47 |       1.74 |         36.81 |     0.177 |              0.39 | MEKF |
|   23 |          2.28 |          4.61 |          1.23 |         3.42 |        1.20 |       1.03 |       1.45 |         14.53 |     0.178 |              0.62 | MEKF |
|   24 |          2.28 |          5.32 |          2.28 |         3.08 |        1.49 |       0.39 |       0.30 |         34.81 |     0.175 |              0.96 | MEKF |
|   25 |          2.28 |          4.76 |          3.46 |         3.25 |        1.23 |       1.09 |       1.55 |         46.12 |     0.180 |              0.69 | MEKF |
|   26 |          2.28 |          4.22 |          4.20 |         3.56 |        0.99 |       1.41 |       0.97 |         30.00 |     0.179 |              0.85 | MEKF |
|   27 |          2.28 |          3.21 |          4.55 |         3.81 |        0.32 |       1.50 |       1.57 |         14.80 |     0.180 |              0.16 | MEKF |
|   28 |          2.28 |          2.21 |          4.24 |         3.70 |        0.68 |       0.63 |       0.93 |         54.81 |     0.182 |              0.38 | MEKF |
|   29 |          2.28 |          1.33 |          3.51 |         3.44 |        1.10 |       1.31 |       0.84 |         39.22 |     0.181 |              0.50 | MEKF |
|   30 |          2.28 |          0.73 |          2.39 |         3.34 |        1.24 |       2.72 |       2.20 |         34.32 |     0.182 |              0.54 | MEKF |
|   31 |          2.28 |          1.03 |          1.40 |         3.53 |        0.81 |       0.96 |       1.35 |         47.87 |     0.181 |              0.69 | MEKF |
|   32 |          2.28 |          1.66 |          0.89 |         3.69 |        0.37 |       1.15 |       0.99 |         35.63 |     0.182 |              0.83 | MEKF |
|   33 |          2.28 |          2.32 |          1.21 |         3.63 |        0.65 |       0.95 |       0.58 |         31.90 |     0.185 |              0.74 | MEKF |
|   34 |          2.28 |          2.48 |          1.78 |         3.58 |        0.51 |       0.53 |       0.39 |         18.35 |     0.181 |              0.29 | MEKF |
|   35 |          2.28 |          2.39 |          2.16 |         3.62 |        0.32 |       0.43 |       0.73 |         14.14 |     0.184 |              0.22 | MEKF |
|   36 |          2.28 |          2.34 |          2.29 |         3.71 |        0.31 |       1.45 |       1.66 |         39.18 |     0.183 |              0.17 | MEKF |
|   37 |          2.28 |          2.42 |          2.51 |         3.83 |        0.28 |       1.68 |       0.91 |         46.56 |     0.184 |              0.11 | MEKF |
|   38 |          2.28 |          2.04 |          2.73 |         3.92 |        0.08 |       1.13 |       1.00 |         55.65 |     0.188 |              0.03 | MEKF |
|   39 |          2.28 |          1.95 |          2.65 |         3.97 |        0.22 |       1.60 |       1.25 |         39.63 |     0.186 |              0.19 | MEKF |
|   40 |          2.28 |          1.59 |          2.24 |         4.01 |        0.59 |       0.89 |       0.55 |          3.50 |     0.189 |              0.33 | MEKF |
|   41 |          2.28 |          1.81 |          1.74 |         4.09 |        0.31 |       1.11 |       1.12 |         30.51 |     0.186 |              0.30 | MEKF |
|   42 |          0.00 |          0.67 |          1.70 |         4.45 |        0.33 |       0.67 |       1.01 |         51.94 |     0.168 |              0.40 | MEKF-POST-GATE |
|   43 |          0.00 |          1.37 |          1.68 |         4.51 |        0.55 |       3.31 |       3.48 |         38.60 |     0.162 |              0.21 | MEKF-POST-GATE |
|   44 |          0.00 |          2.57 |          0.74 |         4.32 |        1.55 |       0.39 |       1.05 |         15.81 |     0.159 |              0.26 | MEKF-POST-GATE |
|   45 |          0.00 |          2.53 |          1.26 |         4.50 |        1.36 |       1.26 |       1.06 |         18.12 |     0.158 |              0.44 | MEKF-POST-GATE |
|   46 |          0.00 |          1.82 |          2.21 |         4.90 |        0.80 |       1.54 |       1.70 |         29.01 |     0.158 |              0.42 | MEKF-POST-GATE |
|   47 |          0.00 |          0.63 |          2.45 |         5.08 |        0.33 |       1.98 |       1.96 |         26.93 |     0.157 |              0.52 | MEKF-POST-GATE |
|   48 |          0.00 |          0.83 |          1.90 |         4.90 |        0.89 |       1.47 |       1.53 |         40.46 |     0.157 |              0.60 | MEKF-POST-GATE |
|   49 |          0.00 |          1.70 |          0.83 |         4.66 |        1.27 |       1.22 |       0.98 |         21.65 |     0.156 |              0.28 | MEKF-POST-GATE |
|   50 |          0.00 |          2.05 |          0.49 |         4.68 |        1.33 |       0.63 |       0.66 |         14.62 |     0.156 |              0.26 | MEKF-POST-GATE |
|   51 |          0.00 |          1.58 |          1.57 |         4.99 |        0.80 |       0.92 |       1.11 |         11.68 |     0.155 |              0.38 | MEKF-POST-GATE |
|   52 |          0.00 |          0.55 |          2.06 |         5.22 |        0.11 |       3.00 |       2.28 |         19.55 |     0.155 |              0.21 | MEKF-POST-GATE |
|   53 |          0.00 |          0.55 |          1.69 |         5.16 |        0.72 |       0.91 |       1.19 |         34.73 |     0.155 |              1.19 | MEKF-POST-GATE |
|   54 |          0.00 |          1.04 |          0.91 |         5.03 |        0.84 |       1.46 |       0.75 |         30.16 |     0.154 |              1.04 | MEKF-POST-GATE |
|   55 |          0.00 |          1.24 |          0.23 |         5.02 |        0.64 |       0.63 |       0.68 |         25.70 |     0.153 |              0.86 | MEKF-POST-GATE |
|   56 |          0.00 |          1.12 |          0.46 |         5.11 |        0.41 |       1.35 |       1.40 |         25.77 |     0.153 |              0.92 | MEKF-POST-GATE |
|   57 |          0.00 |          1.12 |          0.85 |         5.23 |        0.46 |       0.32 |       0.48 |         42.60 |     0.153 |              0.83 | MEKF-POST-GATE |

### First-time events

|att err| > 5 deg: t=47.0 s  |  gimbal within 0.5 deg of 15 deg: t=n/a s  |  gimbal rate at 20 deg/s limit: t=2.0 s  |  tilt clamp active (30 deg): t=n/a s  |  MEKF att err > 1 deg: t=53.0 s


## Facts (which event comes first)

Seed 95: |att err| > 5 deg: t=3.0 s  |  gimbal within 0.5 deg of 15 deg: t=n/a s  |  gimbal rate at 20 deg/s limit: t=5.0 s  |  tilt clamp active (30 deg): t=n/a s  |  MEKF att err > 1 deg: t=0.0 s. Seed 0: |att err| > 5 deg: t=47.0 s  |  gimbal within 0.5 deg of 15 deg: t=n/a s  |  gimbal rate at 20 deg/s limit: t=2.0 s  |  tilt clamp active (30 deg): t=n/a s  |  MEKF att err > 1 deg: t=53.0 s. 

Interpretation (facts only): for seed 95 the attitude-tracking error exceeds 5 deg at t=3.0 s (very early) and then grows monotonically to ~79 deg by touchdown, while the MEKF attitude error stays small (<= 1 deg) until after gate (t_f = 42 s). Gimbal demand stays within the 15 deg clamp (max cmd 12.27 deg) and the tilt command stays below the 30 deg clamp (max cmd 26.73 deg), yet the actual vehicle tilt reaches 30.40 deg at touchdown -- i.e. the vehicle diverges from its attitude command rather than the command saturating at a clamp. Gimbal rate touches the 20 deg/s limit at t=5.0 s. Seed 0 (reference) shows bounded attitude error until post-gate (|att err| > 5 deg first at t=47.0 s, after t_f) and lands successfully. Together these facts indicate seed 95 loses ATTITUDE control (the vehicle cannot track its attitude command) rather than a guidance or navigation problem.

---

## Addendum (2026-12-28): root cause found and fixed

**The interpretation above ("loses attitude control") was incomplete.** The attitude error that grows to ~79° is
almost entirely **roll** about the nose, and roll is not controllable with a single gimballed engine.

1. The initial body-rate dispersion of seed 95 has a roll component of **+1.73 deg/s** (3.5 σ for 0.5 deg/s), the
   largest of all 100 seeds. With no roll torque it persists: ~92° of roll by touchdown (53 s).
2. The controller built its desired attitude as `quat_between_vectors(e1, d_I)`, i.e. with **zero roll**. Its attitude
   error therefore contained the growing roll angle, and the pitch/yaw errors were expressed in body axes that had
   rolled away (at 90° roll, pitch and yaw are swapped).
3. Before the gate the corrections are small and the vehicle gets by; after the gate the terminal mode needs real
   lateral corrections, they go into the wrong gimbal axis, and the tilt command climbs to the 30° clamp
   (docs/figures/before_roll_fix/demo_seed95.png).

**Evidence across all 100 seeds** (roll-rate draws reproduced from the `run_mc.py` random sequence, no simulation):

| Initial roll rate | Seeds | Failed |
|---|---:|---:|
| \|ω_x\| > 0.8 deg/s | 10 | 7 |
| 0.6 – 0.8 deg/s | 8 | 1 |
| \|ω_x\| < 0.6 deg/s | 82 | **0** |

All 8 failed seeds were among the 13 largest roll rates (mean \|ω_x\|: failed 1.15 deg/s, passed 0.29 deg/s).

**Fix** (`control/cascade.py`, `tilt_only_q_des`): keep the current roll and only re-point the body x-axis,

    d_B = C_IB(q)^T d_I,   q_des = q (x) q_min(e1 -> d_B)   =>   delta_theta = [0, theta_y, theta_z]

so the roll error is zero by construction and pitch/yaw errors are about the actual body axes. Body x of q_des equals
d_I, so the tilt clamp and guidance are unchanged.

**Result:** seed 95: 17.07 m/s / 34.40 m / 30.69 deg → **0.96 m/s / 1.33 m / 0.16 deg**; all 8 former failures pass;
Monte Carlo **92/100 → 100/100** (docs/results_summary.md). Regression tests: tests/test_tilt_only_attitude.py.
