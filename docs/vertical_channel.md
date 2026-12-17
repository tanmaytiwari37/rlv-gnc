# Vertical Channel Bandwidth Analysis

## Problem
The outer loop uses `omega_outer = 0.1` rad/s on ALL axes (horizontal and vertical). This limit comes from inner/outer loop separation, which applies only to horizontal axes (they act through tilt and the attitude loop with bandwidth `omega_inner ≈ 0.7` rad/s). The vertical axis (UEN x) acts directly through the throttle, so it can be faster.

## Linear Vertical Loop Model

The vertical channel consists of:
1. **Double integrator**: `1/s²` (position from acceleration)
2. **Throttle actuator lag**: `1/(τs + 1)` with `τ = 0.1` s (from `actuators.py`)
3. **PID controller**: `Kp + Ki/s + Kd·s` with triple-pole gains at `ω_v`
4. **50 Hz control delay**: `e^(-s·dt)` with `dt = 0.02` s

### Triple-Pole Gains
For a triple pole at `ω_v`:
- `Kp_v = 3·ω_v²`
- `Kd_v = 3·ω_v`
- `Ki_v = ω_v³`

### Characteristic Equation (with 1st-order Padé delay approximation)

The delay `e^(-s·dt)` is approximated as `(1 - s·dt/2) / (1 + s·dt/2)`.

Loop transfer function:
```
L(s) = PID(s) × Throttle(s) × Delay(s) × Plant(s)
     = (Kd·s² + Kp·s + Ki)/s × 1/(τs+1) × (1 - s·dt/2)/(1 + s·dt/2) × 1/s²
```

Characteristic equation: `1 + L(s) = 0`

Expanding:
```
s²(τs+1)(1 + s·dt/2) + (Kd·s² + Kp·s + Ki)(1 - s·dt/2) = 0
```

Collecting coefficients:
```
a₄ = τ·dt/2
a₃ = τ + dt/2 - Kd·dt/2
a₂ = 1 + Kd - Kp·dt/2
a₁ = Kp - Ki·dt/2
a₀ = Ki
```

### Stability Analysis Results

| ω_v | Kp_v   | Kd_v  | Ki_v     | max Re(λ) | ω_v ≤ 1/(10τ) | Pass |
|-----|--------|-------|----------|-----------|---------------|------|
| 0.2 | 0.12   | 0.60  | 0.008    | -0.0375   | True          | ❌   |
| 0.3 | 0.27   | 0.90  | 0.027    | -0.0712   | True          | ✅   |
| 0.5 | 0.75   | 1.50  | 0.125    | -0.1510   | True          | ✅   |
| 0.7 | 1.47   | 2.10  | 0.343    | -0.2394   | True          | ✅   |
| 1.0 | 3.00   | 3.00  | 1.000    | -0.3798   | True          | ✅   |

**Constraint**: `ω_v ≤ 1/(10·τ) = 1/(10×0.1) = 1.0` rad/s

**Selected**: `ω_v = 1.0` rad/s (largest satisfying both criteria)

### Gains for ω_v = 1.0
- `Kp_v = 3.0` s⁻²
- `Kd_v = 3.0` s⁻¹
- `Ki_v = 1.0` s⁻³

## Controller Implementation

### Vertical Channel (UEN x = Up)
- Separate PID gains: `Kp_v = 3.0`, `Kd_v = 3.0`, `Ki_v = 1.0`
- Integrator clamp: `|Ki_v × ∫pos_err| ≤ 3.0` m/s² (rejects up to ~20% thrust loss)
- Conditional integration: freeze vertical integrator while throttle command is saturated at 0 or 1

### Horizontal Channels (UEN y, z = East, North)
- Keep existing triple-pole gains at `ω_outer = 0.1`:
  - `Kp_h = 0.03`, `Kd_h = 0.3`, `Ki_h = 0.001`
- Integrator clamp: `|Ki_h × ∫pos_err| ≤ 1.0` m/s² (unchanged)

### Terminal Mode
- Vertical velocity PI unchanged: `k_v = 1.0`, `k_iv = 0.25`
- Horizontal PID unchanged

## Verification
- Step 13 thrust_drop (15s, 0.90x) must now PASS
- Step 10 nominal must still PASS
- Rerun 7 seeds: 95, 93, 66, 55, 1, 96, 0