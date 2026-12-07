# Section 11: Navigation (sensor models + multiplicative EKF)

Source: "RLV GNC Simulator - Formulas & Derivations" doc, section 11 (checked against the original; the PDF text export drops some minus signs, so use THIS file).

Conventions: inertial frame UEN (x up), g_I = [-g, 0, 0]. q = q_I<-B, scalar-first Hamilton. C = C_I/B(q) maps body -> inertial.

## Sensor models
IMU (100 Hz), accelerometer measures specific force in body axes:

    a_meas = C_B/I * (vdot_I - g_I) + b_a + n_a
    w_meas = omega_B + b_g + n_g
    db_a/dt = n_ba,   db_g/dt = n_bg      (bias random walk)

Discrete noise from a continuous density N (units/sqrt(Hz)) at step dt:

    sigma_discrete = N / sqrt(dt)
    sigma_bias_step = N_b * sqrt(dt)

GNSS (5 Hz):  r_meas = r_I + n_r,   v_meas = v_I + n_v

Radar altimeter (20 Hz), beam along -x_B, slant range to flat ground:

    rho_meas = h / c + n_rho,   h = e1^T r_I,   c = e1^T C e1 = cos(tilt)

## Nominal propagation (bias-corrected IMU)

    a_hat = a_meas - b_a_hat,    w_hat = w_meas - b_g_hat
    r_hat_dot = v_hat
    v_hat_dot = C(q_hat) a_hat + g_I
    q_hat_dot = 0.5 * q_hat ⊗ [0, w_hat]

## Error state (multiplicative attitude error, body frame)

    q = q_hat ⊗ dq(dtheta)
    dx = [dr, dv, dtheta, db_a, db_g]   (15 states)

## Error dynamics (NOTE THE MINUS SIGNS)

    dr_dot     =  dv
    dv_dot     = -C_hat [a_hat x] dtheta  -  C_hat db_a  -  C_hat n_a
    dtheta_dot = -[w_hat x] dtheta        -  db_g        -  n_g
    db_a_dot   =  n_ba
    db_g_dot   =  n_bg

Matrix form  dx_dot = F dx + G n,  n = [n_a, n_g, n_ba, n_bg]:

    F = [ 0   I    0                0       0  ]
        [ 0   0   -C_hat[a_hat x]  -C_hat   0  ]
        [ 0   0   -[w_hat x]        0      -I  ]
        [ 0   0    0                0       0  ]
        [ 0   0    0                0       0  ]

    G = [  0       0   0   0 ]
        [ -C_hat   0   0   0 ]
        [  0      -I   0   0 ]
        [  0       0   I   0 ]
        [  0       0   0   I ]

    Qc = diag(sigma_a^2 I, sigma_g^2 I, sigma_ba^2 I, sigma_bg^2 I)   (continuous densities squared)

## Prediction (each IMU step)

    Phi = I + F dt + 0.5 (F dt)^2
    Qd  = G Qc G^T dt
    P   = Phi P Phi^T + Qd

## Measurement Jacobians

    H_r = [ I  0  0  0  0 ]          (GNSS position)
    H_v = [ 0  I  0  0  0 ]          (GNSS velocity)

Radar: c(dtheta) ≈ c_hat - e1^T C_hat [e1 x] dtheta, so

    H_rho = [ (1/c_hat) e1^T ,  0 ,  (h_hat / c_hat^2) e1^T C_hat [e1 x] ,  0 ,  0 ]

## Update (Joseph form)

    y = z_meas - h(x_hat)
    S = H P H^T + R
    K = P H^T S^-1
    dx_hat = K y
    P = (I - K H) P (I - K H)^T + K R K^T

## Injection and reset

    r_hat += dr_hat
    v_hat += dv_hat
    q_hat  = normalize( q_hat ⊗ [1, 0.5 dtheta_hat] )
    b_a_hat += db_a_hat,   b_g_hat += db_g_hat
    P = G_r P G_r^T,   G_r = blkdiag(I, I, I - [0.5 dtheta_hat x], I, I)   (often ≈ I)

## Checks to implement as tests
- Strapdown: zero-noise, zero-bias IMU integrated with the nominal equations reproduces the truth trajectory.
- F check: inject a small error, propagate truth and nominal with the same IMU data for 0.1 s; actual error ≈ Phi @ dx0 (second-order agreement).
- Radar H_rho vs finite differences.
- NEES (15 dof) / NIS within chi-square bands over Monte Carlo runs.
