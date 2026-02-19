"""Tests for robot localization system."""

import numpy as np
import pytest

from robot_localization.estimators.particle_filter import ParticleFilter
from robot_localization.estimators.ekf import ExtendedKalmanFilter
from robot_localization.estimators.ukf import UnscentedKalmanFilter
from robot_localization.simulation.environment import RobotSimulation
from robot_localization.utils.metrics import LocalizationMetrics
from robot_localization.utils.seeding import set_deterministic_seed


class TestParticleFilter:
    """Test Particle Filter implementation."""
    
    def test_initialization(self):
        """Test particle filter initialization."""
        pf = ParticleFilter(map_size=10.0, num_particles=100, seed=42)
        
        assert pf.map_size == 10.0
        assert pf.num_particles == 100
        assert pf.particles.shape == (100, 3)
        assert pf.weights.shape == (100,)
        assert np.allclose(np.sum(pf.weights), 1.0)
    
    def test_predict(self):
        """Test particle prediction."""
        pf = ParticleFilter(map_size=10.0, num_particles=100, seed=42)
        initial_particles = pf.particles.copy()
        
        velocity = np.array([1.0, 0.5])
        angular_velocity = 0.2
        dt = 0.1
        
        pf.predict(velocity, angular_velocity, dt)
        
        # Check that particles moved
        assert not np.allclose(pf.particles, initial_particles)
        
        # Check that particles are within bounds
        assert np.all(pf.particles[:, 0] >= 0)
        assert np.all(pf.particles[:, 0] <= pf.map_size)
        assert np.all(pf.particles[:, 1] >= 0)
        assert np.all(pf.particles[:, 1] <= pf.map_size)
    
    def test_update(self):
        """Test particle weight update."""
        pf = ParticleFilter(map_size=10.0, num_particles=100, seed=42)
        
        measurement = np.array([2.0, 3.0])
        measurement_noise = 0.1
        
        pf.update(measurement, measurement_noise)
        
        # Check that weights are normalized
        assert np.allclose(np.sum(pf.weights), 1.0)
        assert np.all(pf.weights >= 0)
    
    def test_estimate_position(self):
        """Test position estimation."""
        pf = ParticleFilter(map_size=10.0, num_particles=100, seed=42)
        
        position, orientation = pf.estimate_position()
        
        assert position.shape == (2,)
        assert isinstance(orientation, (int, float))
        assert 0 <= orientation <= 2 * np.pi


class TestExtendedKalmanFilter:
    """Test Extended Kalman Filter implementation."""
    
    def test_initialization(self):
        """Test EKF initialization."""
        initial_state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(2) * 0.1
        
        ekf = ExtendedKalmanFilter(
            initial_state, initial_covariance, process_noise, measurement_noise
        )
        
        assert np.allclose(ekf.state, initial_state)
        assert np.allclose(ekf.covariance, initial_covariance)
    
    def test_predict(self):
        """Test EKF prediction."""
        initial_state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(2) * 0.1
        
        ekf = ExtendedKalmanFilter(
            initial_state, initial_covariance, process_noise, measurement_noise
        )
        
        control_input = np.array([1.0, 0.5, 0.2])
        dt = 0.1
        
        ekf.predict(control_input, dt)
        
        # Check that state changed
        assert not np.allclose(ekf.state, initial_state)
    
    def test_get_position(self):
        """Test position extraction."""
        initial_state = np.array([1.0, 2.0, 0.5, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(2) * 0.1
        
        ekf = ExtendedKalmanFilter(
            initial_state, initial_covariance, process_noise, measurement_noise
        )
        
        position, orientation = ekf.get_position()
        
        assert np.allclose(position, initial_state[:2])
        assert orientation == initial_state[2]


class TestUnscentedKalmanFilter:
    """Test Unscented Kalman Filter implementation."""
    
    def test_initialization(self):
        """Test UKF initialization."""
        initial_state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(2) * 0.1
        
        ukf = UnscentedKalmanFilter(
            initial_state, initial_covariance, process_noise, measurement_noise
        )
        
        assert np.allclose(ukf.state, initial_state)
        assert np.allclose(ukf.covariance, initial_covariance)
        assert ukf.n == 6
        assert len(ukf.Wm) == 13  # 2*n + 1
    
    def test_predict(self):
        """Test UKF prediction."""
        initial_state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(2) * 0.1
        
        ukf = UnscentedKalmanFilter(
            initial_state, initial_covariance, process_noise, measurement_noise
        )
        
        control_input = np.array([1.0, 0.5, 0.2])
        dt = 0.1
        
        ukf.predict(control_input, dt)
        
        # Check that state changed
        assert not np.allclose(ukf.state, initial_state)


class TestRobotSimulation:
    """Test Robot Simulation environment."""
    
    def test_initialization(self):
        """Test simulation initialization."""
        sim = RobotSimulation(map_size=10.0, seed=42)
        
        assert sim.map_size == 10.0
        assert len(sim.obstacles) > 0
        assert len(sim.landmarks) > 0
        assert sim.robot_position.shape == (3,)
        assert sim.robot_velocity.shape == (3,)
    
    def test_update_robot(self):
        """Test robot state update."""
        sim = RobotSimulation(map_size=10.0, seed=42)
        initial_position = sim.robot_position.copy()
        
        control_input = np.array([1.0, 0.5, 0.2])
        dt = 0.1
        
        sim.update_robot(control_input, dt)
        
        # Check that robot moved
        assert not np.allclose(sim.robot_position, initial_position)
    
    def test_get_sensor_measurements(self):
        """Test sensor measurement generation."""
        sim = RobotSimulation(map_size=10.0, seed=42)
        
        measurements = sim.get_sensor_measurements()
        
        assert isinstance(measurements, np.ndarray)
        assert len(measurements) % 2 == 0  # Range and bearing pairs
    
    def test_is_valid_position(self):
        """Test position validation."""
        sim = RobotSimulation(map_size=10.0, seed=42)
        
        # Test valid position
        valid_pos = np.array([5.0, 5.0])
        assert sim.is_valid_position(valid_pos)
        
        # Test invalid position (out of bounds)
        invalid_pos = np.array([15.0, 5.0])
        assert not sim.is_valid_position(invalid_pos)


class TestLocalizationMetrics:
    """Test Localization Metrics."""
    
    def test_initialization(self):
        """Test metrics initialization."""
        metrics = LocalizationMetrics()
        
        assert len(metrics.true_positions) == 0
        assert len(metrics.estimated_positions) == 0
    
    def test_add_measurement(self):
        """Test adding measurements."""
        metrics = LocalizationMetrics()
        
        true_pos = np.array([1.0, 2.0])
        est_pos = np.array([1.1, 2.1])
        true_orient = 0.5
        est_orient = 0.6
        
        metrics.add_measurement(true_pos, est_pos, true_orient, est_orient)
        
        assert len(metrics.true_positions) == 1
        assert len(metrics.estimated_positions) == 1
        assert len(metrics.true_orientations) == 1
        assert len(metrics.estimated_orientations) == 1
    
    def test_calculate_position_rmse(self):
        """Test position RMSE calculation."""
        metrics = LocalizationMetrics()
        
        # Add some measurements
        for i in range(5):
            true_pos = np.array([i, i])
            est_pos = np.array([i + 0.1, i + 0.1])
            metrics.add_measurement(true_pos, est_pos, 0.0, 0.0)
        
        rmse = metrics.calculate_position_rmse()
        expected_rmse = np.sqrt(2 * 0.1**2)  # sqrt(2 * 0.1^2)
        
        assert np.allclose(rmse, expected_rmse, atol=1e-6)
    
    def test_reset(self):
        """Test metrics reset."""
        metrics = LocalizationMetrics()
        
        # Add some measurements
        metrics.add_measurement(
            np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.0, 0.0
        )
        
        # Reset
        metrics.reset()
        
        assert len(metrics.true_positions) == 0
        assert len(metrics.estimated_positions) == 0


class TestSeeding:
    """Test deterministic seeding."""
    
    def test_set_deterministic_seed(self):
        """Test deterministic seed setting."""
        # This test mainly ensures the function doesn't crash
        set_deterministic_seed(42)
        
        # Generate some random numbers to test
        np_rand = np.random.random()
        assert isinstance(np_rand, float)
        assert 0 <= np_rand <= 1


if __name__ == "__main__":
    pytest.main([__file__])
