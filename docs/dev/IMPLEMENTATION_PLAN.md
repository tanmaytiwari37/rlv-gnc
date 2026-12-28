# RLV GNC Simulator - Implementation Plan

## Project Overview
6-DOF GNC Simulator for Reusable Launch Vehicle (RLV) landing with SCvx (Sequential Convex Programming) guidance.

## Current State (Days 1-3 Complete)
- ✅ Config system (YAML + dataclasses)
- ✅ Quaternion math (Numba-accelerated)
- ✅ RK4 integrator (generic + Numba-ready)
- ✅ Unit tests for quaternion and integrator
- ✅ Scripts: `run_nominal.py`, `run_mc.py`
- ✅ Vehicle config (Falcon-9-like hopper)
- ✅ 6-DOF rigid body dynamics with Numba acceleration
- ✅ Atmosphere model (exponential density, wind)
- ✅ Actuator models (throttle, gimbal dynamics)
- ✅ 3-DOF LCvx guidance (Lossless Convexification via SOCP)
- ✅ Trajectory representation and guidance replanner
- ✅ All tests passing (48 tests)

## Roadmap

### Day 2: Dynamics + Environment + Actuators ✅ COMPLETE
- ✅ `src/rlv_gnc/dynamics/rigid_body_6dof.py` - 6-DOF equations of motion
- ✅ `src/rlv_gnc/dynamics/atmosphere.py` - Exponential atmosphere model
- ✅ `src/rlv_gnc/dynamics/actuators.py` - Engine thrust + gimbal dynamics
- ✅ `src/rlv_gnc/dynamics/__init__.py` - Exports
- ✅ Numba-accelerated RK4 step for 6-DOF (in integrator.py)
- ✅ Tests for dynamics

### Day 3: 3-DOF LCvx Guidance ✅ COMPLETE
- ✅ `src/rlv_gnc/guidance/lcvx_3dof.py` - Lossless Convexification for 3-DOF
- ✅ Discretization (forward Euler with thrust acceleration formulation)
- ✅ Convex subproblem formulation (SOCP)
- ✅ Trust region handling (configurable)
- ✅ Virtual control for feasibility (Gamma slack variable)
- ✅ Trajectory representation (`trajectory.py`)
- ✅ Guidance replanner (`replanner.py`) at 0.5 Hz
- ✅ Tests for LCvx, trajectory, replanner

### Day 4: 6-DOF SCvx Guidance
- [ ] `src/rlv_gnc/guidance/scx_6dof.py` - Sequential Convex Programming for 6-DOF
- [ ] Linearization of 6-DOF dynamics
- [ ] Attitude constraints (glide slope, max tilt)
- [ ] Angular rate constraints
- [ ] Convex attitude representation (MRPs or quaternion)
- [ ] Warm-start from 3-DOF solution
- [ ] Tests for SCvx

### Day 5: Guidance Integration
- [ ] `src/rlv_gnc/guidance/trajectory.py` - Trajectory representation
- [ ] `src/rlv_gnc/guidance/replanner.py` - Replanning logic (0.5 Hz)
- [ ] Initial guess generation
- [ ] Solution validation
- [ ] Integration with config

### Day 6: TV-LQR Control
- [ ] `src/rlv_gnc/control/tv_lqr.py` - Time-Varying LQR
- [ ] Linearization along reference trajectory
- [ ] Riccati backward pass
- [ ] Gain scheduling
- [ ] Thrust + gimbal command computation
- [ ] Tests for TV-LQR

### Day 7: MEKF Navigation
- [ ] `src/rlv_gnc/navigation/mekf.py` - Multiplicative EKF
- [ ] State: position, velocity, attitude, biases
- [ ] IMU propagation (100 Hz)
- [ ] GNSS update (5 Hz)
- [ ] Radar altimeter update (20 Hz)
- [ ] Bias estimation
- [ ] Tests for MEKF

### Day 8: Multi-Rate Scheduler
- [ ] `src/rlv_gnc/simulation/scheduler.py` - Multi-rate execution
- [ ] Plant: 500 Hz (dt=0.002s)
- [ ] Navigation: 100 Hz (dt=0.01s)
- [ ] Control: 50 Hz (dt=0.02s)
- [ ] Guidance: 0.5 Hz (dt=2.0s)
- [ ] Logging: 50 Hz decimation
- [ ] Closed-loop simulation runner
- [ ] Integration test

### Day 9: Monte Carlo & Analysis
- [ ] Complete `scripts/run_mc.py` - parallel MC runner
- [ ] HDF5/Parquet output
- [ ] Statistical analysis (mean, std, percentiles)
- [ ] Plotting (trajectories, dispersions, performance)
- [ ] `scripts/plot_results.py` - Visualization
- [ ] Documentation

## Dependencies
- cvxpy + clarabel/ECOS for convex optimization
- numba for JIT acceleration
- h5py for HDF5 output
- matplotlib/plotly for plotting
- pytest for testing

## File Structure (Target)
```
src/rlv_gnc/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── config.py
│   ├── integrator.py
│   └── quaternion.py
├── dynamics/
│   ├── __init__.py
│   ├── rigid_body_6dof.py
│   ├── atmosphere.py
│   └── actuators.py
├── guidance/
│   ├── __init__.py
│   ├── lcvx_3dof.py
│   ├── scvx_6dof.py
│   ├── trajectory.py
│   └── replanner.py
├── control/
│   ├── __init__.py
│   └── tv_lqr.py
├── navigation/
│   ├── __init__.py
│   └── mekf.py
└── simulation/
    ├── __init__.py
    └── scheduler.py
scripts/
├── run_nominal.py
├── run_mc.py
└── plot_results.py
tests/
├── test_quaternion.py
├── test_integrator.py
├── test_dynamics.py
├── test_guidance.py
├── test_control.py
├── test_navigation.py
└── test_integration.py
configs/
└── vehicle.yaml
```