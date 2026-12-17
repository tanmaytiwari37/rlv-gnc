import numpy as np
from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing

cfg = load_config()
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

# Check initial conditions
print(f'Initial alt from sim: {cfg.sim.init_altitude}')
print(f'Initial vel from sim: {cfg.sim.init_velocity}')
print(f'First truth r_I: {truth_log["r_I"][0]}')
print(f'First truth v_I: {truth_log["v_I"][0]}')
print(f'First truth q: {truth_log["q"][0]}')
print(f'First truth t: {truth_log["t"][0]}')

# Check if there's an initial state at t=0
from rlv_gnc.dynamics.rigid_body_6dof import RigidBody6DOF
from rlv_gnc.core.config import VehicleConfig, SimConfig

vehicle = VehicleConfig()
sim = cfg.sim

rb = RigidBody6DOF(vehicle, sim)
state0 = rb.initial_state()
print(f'\nRigidBody6DOF initial state:')
print(f'  r: {state0.r_I}')
print(f'  v: {state0.v_I}')
print(f'  q: {state0.q}')