"""Core particle filter implementation for robot localization.

This module provides a modern, type-safe implementation of particle filters
for robot localization with proper error handling and deterministic seeding.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

from robot_localization.utils.seeding import set_deterministic_seed
from robot_localization.utils.device import get_device

logger = logging.getLogger(__name__)


class ParticleFilter:
    """Particle filter for robot localization.
    
    Implements a particle filter for estimating robot position and orientation
    in a known environment using sensor measurements and motion data.
    
    Attributes:
        map_size: Size of the environment map (assumed square)
        num_particles: Number of particles to maintain
        particles: Current particle positions [num_particles, 3] (x, y, theta)
        weights: Particle weights [num_particles]
        sensor_noise: Standard deviation of sensor noise
        motion_noise: Standard deviation of motion noise
        resample_threshold: Threshold for resampling (fraction of effective particles)
    """
    
    def __init__(
        self,
        map_size: float = 10.0,
        num_particles: int = 1000,
        sensor_noise: float = 0.1,
        motion_noise: float = 0.05,
        resample_threshold: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the particle filter.
        
        Args:
            map_size: Size of the square environment map
            num_particles: Number of particles to maintain
            sensor_noise: Standard deviation of sensor measurement noise
            motion_noise: Standard deviation of motion model noise
            resample_threshold: Threshold for resampling (fraction of effective particles)
            seed: Random seed for reproducibility
        """
        if seed is not None:
            set_deterministic_seed(seed)
            
        self.map_size = map_size
        self.num_particles = num_particles
        self.sensor_noise = sensor_noise
        self.motion_noise = motion_noise
        self.resample_threshold = resample_threshold
        
        # Initialize particles uniformly across the map
        self.particles = np.random.uniform(
            0, map_size, size=(num_particles, 3)
        )
        # Initialize orientation uniformly in [0, 2π]
        self.particles[:, 2] = np.random.uniform(0, 2 * np.pi, num_particles)
        
        # Initialize weights uniformly
        self.weights = np.ones(num_particles) / num_particles
        
        logger.info(
            f"Initialized particle filter with {num_particles} particles "
            f"in {map_size}x{map_size} map"
        )
    
    def predict(
        self,
        velocity: np.ndarray,
        angular_velocity: float = 0.0,
        dt: float = 0.1,
    ) -> None:
        """Predict particle positions using motion model.
        
        Args:
            velocity: Linear velocity [vx, vy] in m/s
            angular_velocity: Angular velocity in rad/s
            dt: Time step in seconds
        """
        # Add motion noise
        motion_noise = np.random.normal(
            0, self.motion_noise, size=(self.num_particles, 3)
        )
        
        # Update positions
        self.particles[:, 0] += velocity[0] * dt + motion_noise[:, 0]
        self.particles[:, 1] += velocity[1] * dt + motion_noise[:, 1]
        self.particles[:, 2] += angular_velocity * dt + motion_noise[:, 2]
        
        # Wrap orientation to [0, 2π]
        self.particles[:, 2] = np.mod(self.particles[:, 2], 2 * np.pi)
        
        # Keep particles within map bounds
        self.particles[:, 0] = np.clip(self.particles[:, 0], 0, self.map_size)
        self.particles[:, 1] = np.clip(self.particles[:, 1], 0, self.map_size)
    
    def update(
        self,
        measurement: np.ndarray,
        measurement_noise: float,
        landmarks: Optional[np.ndarray] = None,
    ) -> None:
        """Update particle weights based on sensor measurement.
        
        Args:
            measurement: Sensor measurement (e.g., range/bearing to landmarks)
            measurement_noise: Standard deviation of measurement noise
            landmarks: Known landmark positions for range/bearing measurements
        """
        if landmarks is None:
            # Simple distance measurement to origin
            predicted_distances = np.linalg.norm(
                self.particles[:, :2], axis=1
            )
            measurement_distance = np.linalg.norm(measurement[:2])
            
            # Calculate likelihood based on distance measurement
            likelihood = stats.norm.pdf(
                predicted_distances,
                measurement_distance,
                measurement_noise
            )
        else:
            # Range/bearing measurements to landmarks
            likelihood = self._calculate_landmark_likelihood(
                measurement, measurement_noise, landmarks
            )
        
        # Update weights
        self.weights *= likelihood
        self.weights += 1e-300  # Avoid zero weights
        
        # Normalize weights
        self.weights /= np.sum(self.weights)
        
        # Check for weight degeneracy
        effective_particles = 1.0 / np.sum(self.weights ** 2)
        if effective_particles < self.resample_threshold * self.num_particles:
            logger.debug("Resampling due to weight degeneracy")
            self.resample()
    
    def _calculate_landmark_likelihood(
        self,
        measurement: np.ndarray,
        measurement_noise: float,
        landmarks: np.ndarray,
    ) -> np.ndarray:
        """Calculate likelihood for range/bearing measurements to landmarks.
        
        Args:
            measurement: Measured ranges/bearings to landmarks
            measurement_noise: Standard deviation of measurement noise
            landmarks: Known landmark positions
            
        Returns:
            Likelihood for each particle
        """
        likelihood = np.ones(self.num_particles)
        
        for i, landmark in enumerate(landmarks):
            # Calculate predicted range and bearing for each particle
            dx = landmark[0] - self.particles[:, 0]
            dy = landmark[1] - self.particles[:, 1]
            
            predicted_range = np.sqrt(dx**2 + dy**2)
            predicted_bearing = np.arctan2(dy, dx) - self.particles[:, 2]
            predicted_bearing = np.mod(predicted_bearing + np.pi, 2*np.pi) - np.pi
            
            # Compare with measurement
            if len(measurement) > i * 2:
                measured_range = measurement[i * 2]
                measured_bearing = measurement[i * 2 + 1]
                
                # Calculate likelihood for this landmark
                range_likelihood = stats.norm.pdf(
                    predicted_range, measured_range, measurement_noise
                )
                bearing_likelihood = stats.norm.pdf(
                    predicted_bearing, measured_bearing, measurement_noise
                )
                
                likelihood *= range_likelihood * bearing_likelihood
        
        return likelihood
    
    def resample(self) -> None:
        """Resample particles based on their weights using systematic resampling."""
        # Systematic resampling
        positions = (np.arange(self.num_particles) + np.random.random()) / self.num_particles
        
        cumulative_weights = np.cumsum(self.weights)
        cumulative_weights /= cumulative_weights[-1]
        
        indices = np.searchsorted(cumulative_weights, positions)
        indices = np.clip(indices, 0, self.num_particles - 1)
        
        self.particles = self.particles[indices]
        self.weights = np.ones(self.num_particles) / self.num_particles
        
        logger.debug("Particles resampled")
    
    def estimate_position(self) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate robot position and orientation.
        
        Returns:
            Tuple of (position, orientation) where position is [x, y] and
            orientation is the weighted mean orientation
        """
        # Weighted mean position
        position = np.average(self.particles[:, :2], axis=0, weights=self.weights)
        
        # Weighted mean orientation (handle circular statistics)
        sin_theta = np.average(np.sin(self.particles[:, 2]), weights=self.weights)
        cos_theta = np.average(np.cos(self.particles[:, 2]), weights=self.weights)
        orientation = np.arctan2(sin_theta, cos_theta)
        
        return position, orientation
    
    def estimate_covariance(self) -> np.ndarray:
        """Estimate position covariance matrix.
        
        Returns:
            2x2 covariance matrix for position estimate
        """
        position, _ = self.estimate_position()
        
        # Calculate weighted covariance
        diff = self.particles[:, :2] - position
        covariance = np.average(
            diff[:, :, np.newaxis] * diff[:, np.newaxis, :],
            axis=0,
            weights=self.weights
        )
        
        return covariance
    
    def get_effective_particles(self) -> float:
        """Calculate effective number of particles.
        
        Returns:
            Effective number of particles (inverse of sum of squared weights)
        """
        return 1.0 / np.sum(self.weights ** 2)
    
    def get_particle_statistics(self) -> dict:
        """Get statistics about current particle distribution.
        
        Returns:
            Dictionary containing particle statistics
        """
        position, orientation = self.estimate_position()
        covariance = self.estimate_covariance()
        effective_particles = self.get_effective_particles()
        
        return {
            "position": position,
            "orientation": orientation,
            "covariance": covariance,
            "effective_particles": effective_particles,
            "weight_entropy": -np.sum(self.weights * np.log(self.weights + 1e-300)),
        }
