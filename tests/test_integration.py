"""
Integration Tests for RLV GNC Simulator

Tests the complete closed-loop simulation pipeline.
"""

import numpy as np
import pytest
from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.scheduler import (
    MultiRateScheduler,
    SchedulerConfig,
    run_closed_loop_simulation,
)
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state


class TestIntegration:
    """Integration tests for the complete GNC stack."""

    @pytest.fixture
    def full_config(self):
        """Load full vehicle configuration."""
        return load_config("configs/vehicle.yaml")

    @pytest.fixture
    def scheduler_config(self, full_config):
        """Create scheduler config from full config."""
        return SchedulerConfig(
            dt_plant=full_config.sim.dt_plant,
            dt_nav=full_config.sim.dt_nav,
            dt_control=full_config.sim.dt_control,
            dt_guidance=full_config.sim.dt_guidance,
            t_final=5.0,  # Short simulation for testing
            log_rate=full_config.sim.log_rate,
        )

    def test_scheduler_creation(self, scheduler_config, full_config):
        """Test scheduler creation."""
        scheduler = MultiRateScheduler(
            scheduler_config,
            full_config.vehicle,
            full_config.environment,
            full_config.guidance,
            full_config.control,
            full_config.sensors,
            full_config.sim,
        )

        assert scheduler.dt_plant == scheduler_config.dt_plant
        assert scheduler.plant_steps_per_nav == 5  # 0.01 / 0.002 = 5
        assert scheduler.plant_steps_per_control == 10  # 0.02 / 0.002 = 10
        assert scheduler.plant_steps_per_guidance == 1000  # 2.0 / 0.002 = 1000

    def test_scheduler_initialization(self, scheduler_config, full_config):
        """Test scheduler initialization."""
        scheduler = MultiRateScheduler(
            scheduler_config,
            full_config.vehicle,
            full_config.environment,
            full_config.guidance,
            full_config.control,
            full_config.sensors,
            full_config.sim,
        )

        initial_state = make_initial_state(
            altitude=scheduler_config.init_altitude,
            downrange=scheduler_config.init_downrange,
            velocity=scheduler_config.init_velocity,
            attitude_deg=scheduler_config.init_attitude_deg,
            omega=scheduler_config.init_omega,
        )

        scheduler.initialize(initial_state)

        # Check true state is set
        assert scheduler.true_state is not None
        assert scheduler.true_state[0] == scheduler_config.init_altitude  # altitude

        # Check nav filter initialized
        nav_state = scheduler.nav_filter.get_state()
        assert nav_state[0] > 0  # altitude positive

    def test_short_simulation(self, scheduler_config, full_config):
        """Test running a very short simulation."""
        scheduler = MultiRateScheduler(
            scheduler_config,
            full_config.vehicle,
            full_config.environment,
            full_config.guidance,
            full_config.control,
            full_config.sensors,
            full_config.sim,
        )

        scheduler.initialize()

        # Run just a few steps
        max_steps = int(1.0 / scheduler_config.dt_plant) + 10
        from rlv_gnc.simulation.scheduler import SimulationLog
        log = SimulationLog(max_steps)

        log = scheduler.run(log)

        # Check log has data
        assert log.step > 0
        assert log.step <= max_steps
        assert log.time[-1] > 0

        # Check state is logged
        assert log.true_state.shape[0] == log.step
        assert log.nav_state.shape[0] == log.step

        # Check vehicle descends
        final_alt = log.true_state[-1, 0]
        initial_alt = log.true_state[0, 0]
        assert final_alt < initial_alt

    def test_run_closed_loop_simulation(self, full_config):
        """Test the convenience function."""
        log = run_closed_loop_simulation(
            config_path="configs/vehicle.yaml",
            seed=42,
        )

        # Should run for some time
        assert log.step > 0
        assert log.time[-1] > 0

        # Vehicle should have descended
        assert log.true_state[-1, 0] < log.true_state[0, 0]


class TestRateValidation:
    """Test that rates are properly validated."""

    @pytest.fixture
    def full_config(self):
        from rlv_gnc.core.config import load_config
        return load_config("configs/vehicle.yaml")

    def test_integer_multiples(self, full_config):
        """Test that rates are integer multiples."""
        config = SchedulerConfig(
            dt_plant=0.002,
            dt_nav=0.01,
            dt_control=0.02,
            dt_guidance=2.0,
            t_final=5.0,
        )

        scheduler = MultiRateScheduler(
            config,
            full_config.vehicle,
            full_config.environment,
            full_config.guidance,
            full_config.control,
            full_config.sensors,
            full_config.sim,
        )

        # Check exact integer ratios
        assert abs(config.dt_nav / config.dt_plant - 5) < 1e-9
        assert abs(config.dt_control / config.dt_plant - 10) < 1e-9
        assert abs(config.dt_guidance / config.dt_plant - 1000) < 1e-9

    def test_rate_configuration(self, full_config):
        """Test various rate configurations."""
        # Standard rates from config
        config = SchedulerConfig(
            dt_plant=full_config.sim.dt_plant,
            dt_nav=full_config.sim.dt_nav,
            dt_control=full_config.sim.dt_control,
            dt_guidance=full_config.sim.dt_guidance,
            t_final=5.0,
        )

        scheduler = MultiRateScheduler(
            config,
            full_config.vehicle,
            full_config.environment,
            full_config.guidance,
            full_config.control,
            full_config.sensors,
            full_config.sim,
        )

        # Verify steps per cycle
        assert scheduler.plant_steps_per_nav == 5
        assert scheduler.plant_steps_per_control == 10
        assert scheduler.plant_steps_per_guidance == 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])