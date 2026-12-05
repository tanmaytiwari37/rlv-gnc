with open('walkthrough/step_10_controller_on_lcvx.py', 'r') as f:
    content = f.read()

old_section = """# --- Reference Governor: Second-order filter on q_des (matching inner loop bandwidth) ---
    # Filter LCvX q_des to match inner loop bandwidth (omega_n = 0.7 rad/s, zeta = 0.8)
    # This ensures the reference trajectory is trackable by the 6-DOF vehicle.
    # We filter q_des directly (not thrust direction) so terminal attitude is preserved.
    print("\\n  2b. Reference Governor: Second-order filter on q_des...")

    # We filter the tilt components (pitch/yaw) of q_des
    # Convert q_des to tilt angles for filtering
    tilt_y = np.zeros(N)  # pitch tilt (y component)
    tilt_z = np.zeros(N)  # yaw tilt (z component)
    for i in range(N):
        C_IB = quat_to_dcm(q_des[:, i])
        x_body_I = C_IB[:, 0]
        # tilt_y = x_body_I[1] (small angle approx), tilt_z = x_body_I[2]
        tilt_y[i] = x_body_I[1]
        tilt_z[i] = x_body_I[2]

    # Second-order Reference Governor matching inner loop dynamics
    omega_n_rg = 0.7  # rad/s (Reference Governor bandwidth = inner loop bandwidth)
    zeta_rg = 0.8     # damping ratio
    dt_lcvx = time_nodes[1] - time_nodes[0]  # LCvX node spacing

    # Filter state for pitch and yaw tilt
    tilt_y_state = np.zeros(2)  # [angle, rate]
    tilt_z_state = np.zeros(2)  # [angle, rate]
    tilt_y_state[0] = tilt_y[0]
    tilt_z_state[0] = tilt_z[0]

    tilt_y_filtered = np.zeros(N)
    tilt_z_filtered = np.zeros(N)
    tilt_y_filtered[0] = tilt_y[0]
    tilt_z_filtered[0] = tilt_z[0]

    # Second-order filter: angle_ddot + 2*zeta*omega_n*angle_dot + omega_n^2*angle = omega_n^2*angle_ref
    for i in range(1, N):
        # Pitch filter
        tilt_y_ddot = omega_n_rg**2 * (tilt_y[i] - tilt_y_state[0]) - 2*zeta_rg*omega_n_rg*tilt_y_state[1]
        tilt_y_state[1] += tilt_y_ddot * dt_lcvx
        tilt_y_state[0] += tilt_y_state[1] * dt_lcvx
        tilt_y_filtered[i] = tilt_y_state[0]

        # Yaw filter
        tilt_z_ddot = omega_n_rg**2 * (tilt_z[i] - tilt_z_state[0]) - 2*zeta_rg*omega_n_rg*tilt_z_state[1]
        tilt_z_state[1] += tilt_z_ddot * dt_lcvx
        tilt_z_state[0] += tilt_z_state[1] * dt_lcvx
        tilt_z_filtered[i] = tilt_z_state[0]

    # Reconstruct q_des from filtered tilts
    for i in range(N):
        # Reconstruct thrust direction from filtered tilts
        d_new = np.array([1.0, tilt_y_filtered[i], tilt_z_filtered[i]])
        d_new = d_new / (np.linalg.norm(d_new) + 1e-12)
        q_des[:, i] = quat_between_vectors(np.array([1.0, 0.0, 0.0]), d_new)

    # Recompute omega_des from filtered q_des
    for i in range(N):
        if i == 0:
            if N > 1:
                dt = time_nodes[1] - time_nodes[0]
                q_curr = q_des[:, 0]
                q_next = q_des[:, 1]
                q_err = quat_mul(quat_conj(q_curr), q_next)
                omega_des[:, 0] = 2.0 * quat_log(q_err) / dt
            else:
                omega_des[:, 0] = 0.0
        elif i == N - 1:
            dt = time_nodes[i] - time_nodes[i-1]
            q_prev = q_des[:, i-1]
            q_curr = q_des[:, i]
            q_err = quat_mul(quat_conj(q_prev), q_curr)
            omega_des[:, i] = 2.0 * quat_log(q_err) / dt
        else:
            dt = time_nodes[i+1] - time_nodes[i-1]
            q_prev = q_des[:, i-1]
            q_next = q_des[:, i+1]
            q_err = quat_mul(quat_conj(q_prev), q_next)
            omega_des[:, i] = 2.0 * quat_log(q_err) / dt

    # Clamp omega_des
    omega_des_max = 1.0
    for i in range(N):
        omega_mag = np.linalg.norm(omega_des[:, i])
        if omega_mag > omega_des_max:
            omega_des[:, i] = omega_des[:, i] * (omega_des_max / omega_mag)

    print(f"    After filtering: omega_des max = {np.max(np.linalg.norm(omega_des, axis=0)):.3f} rad/s ({np.degrees(np.max(np.linalg.norm(omega_des, axis=0))):.1f} deg/s)")

    # Recompute gimbal_des from filtered q_des
    for i in range(N):
        C_BI = quat_to_dcm(q_des[:, i]).T
        if i < N - 1:
            thrust_dir_I = thrust_accel_lcvx[:, i] / (np.linalg.norm(thrust_accel_lcvx[:, i]) + 1e-12)
            thrust_mag_i = np.linalg.norm(thrust_accel_lcvx[:, i]) * mass_lcvx[i]
        else:
            thrust_dir_I = np.array([1.0, 0.0, 0.0])
            thrust_mag_i = vehicle.mass_dry * env.g
        T_body = C_BI @ (thrust_dir_I * thrust_mag_i)"""

new_section = """# --- Reference Governor: Rate limiter on q_des (preserves terminal attitude) ---
    # Limit the rate of change of q_des to what the inner loop can track.
    # Inner loop: omega_n = 0.7 rad/s, max achievable tracking rate ~0.2 rad/s for <3deg error.
    # LCvX has max_omega_deg_s = 20 (0.35 rad/s). Limit to 0.2 rad/s.
    print("\\n  2b. Reference Governor: Rate limiter on q_des...")

    # Convert q_des to tilt angles for rate limiting
    tilt_y = np.zeros(N)  # pitch tilt (y component)
    tilt_z = np.zeros(N)  # yaw tilt (z component)
    for i in range(N):
        C_IB = quat_to_dcm(q_des[:, i])
        x_body_I = C_IB[:, 0]
        tilt_y[i] = x_body_I[1]
        tilt_z[i] = x_body_I[2]

    # Rate limiter: forward pass limiting tilt rate
    max_tilt_rate = 0.2  # rad/s (achievable by inner loop with small error)
    dt_lcvx = time_nodes[1] - time_nodes[0]  # LCvX node spacing
    max_delta = max_tilt_rate * dt_lcvx

    tilt_y_filtered = np.copy(tilt_y)
    tilt_z_filtered = np.copy(tilt_z)

    for i in range(1, N):
        # Limit rate of change from previous filtered value
        delta_y = tilt_y[i] - tilt_y_filtered[i-1]
        delta_z = tilt_z[i] - tilt_z_filtered[i-1]

        delta_mag = np.sqrt(delta_y**2 + delta_z**2)
        if delta_mag > max_delta:
            scale = max_delta / delta_mag
            delta_y *= scale
            delta_z *= scale

        tilt_y_filtered[i] = tilt_y_filtered[i-1] + delta_y
        tilt_z_filtered[i] = tilt_z_filtered[i-1] + delta_z

    # Reconstruct q_des from rate-limited tilts
    for i in range(N):
        d_new = np.array([1.0, tilt_y_filtered[i], tilt_z_filtered[i]])
        d_new = d_new / (np.linalg.norm(d_new) + 1e-12)
        q_des[:, i] = quat_between_vectors(np.array([1.0, 0.0, 0.0]), d_new)

    # Recompute omega_des from filtered q_des
    for i in range(N):
        if i == 0:
            if N > 1:
                dt = time_nodes[1] - time_nodes[0]
                q_curr = q_des[:, 0]
                q_next = q_des[:, 1]
                q_err = quat_mul(quat_conj(q_curr), q_next)
                omega_des[:, 0] = 2.0 * quat_log(q_err) / dt
            else:
                omega_des[:, 0] = 0.0
        elif i == N - 1:
            dt = time_nodes[i] - time_nodes[i-1]
            q_prev = q_des[:, i-1]
            q_curr = q_des[:, i]
            q_err = quat_mul(quat_conj(q_prev), q_curr)
            omega_des[:, i] = 2.0 * quat_log(q_err) / dt
        else:
            dt = time_nodes[i+1] - time_nodes[i-1]
            q_prev = q_des[:, i-1]
            q_next = q_des[:, i+1]
            q_err = quat_mul(quat_conj(q_prev), q_next)
            omega_des[:, i] = 2.0 * quat_log(q_err) / dt

    # Clamp omega_des
    omega_des_max = 1.0
    for i in range(N):
        omega_mag = np.linalg.norm(omega_des[:, i])
        if omega_mag > omega_des_max:
            omega_des[:, i] = omega_des[:, i] * (omega_des_max / omega_mag)

    print(f"    After rate limiting: omega_des max = {np.max(np.linalg.norm(omega_des, axis=0)):.3f} rad/s ({np.degrees(np.max(np.linalg.norm(omega_des, axis=0))):.1f} deg/s)")

    # Recompute gimbal_des from filtered q_des
    for i in range(N):
        C_BI = quat_to_dcm(q_des[:, i]).T
        if i < N - 1:
            thrust_dir_I = thrust_accel_lcvx[:, i] / (np.linalg.norm(thrust_accel_lcvx[:, i]) + 1e-12)
            thrust_mag_i = np.linalg.norm(thrust_accel_lcvx[:, i]) * mass_lcvx[i]
        else:
            thrust_dir_I = np.array([1.0, 0.0, 0.0])
            thrust_mag_i = vehicle.mass_dry * env.g
        T_body = C_BI @ (thrust_dir_I * thrust_mag_i)"""

if old_section in content:
    content = content.replace(old_section, new_section)
    with open('walkthrough/step_10_controller_on_lcvx.py', 'w') as f:
        f.write(content)
    print('Replaced successfully')
else:
    print('Old section not found exactly')
    # Find the difference
    import difflib
    print('First 200 chars of old_section:')
    print(repr(old_section[:200]))
    print('First 200 chars of content at position:')
    idx = content.find('# --- Reference Governor: Second-order filter on q_des')
    if idx >= 0:
        print(repr(content[idx:idx+200]))