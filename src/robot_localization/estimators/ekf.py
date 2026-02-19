"""Extended Kalman Filter (EKF) implementation for robot localization."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cholesky, solve_triangular

logger = logging.getLogger(__name__)


class ExtendedKalmanFilter:
    """Extended Kalman Filter for robot localization.
    
    Implements an EKF for estimating robot position and orientation
    using nonlinear motion and measurement models.
    
    Attributes:
        state: Current state estimate [x, y, theta, vx, vy, omega]
        covariance: State covariance matrix [6x6]
        process_noise: Process noise covariance matrix
        measurement_noise: Measurement noise covariance matrix
    """
    
    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise: np.ndarray,
        measurement_noise: np.ndarray,
    ) -> None:
        """Initialize the EKF.
        
        Args:
            initial_state: Initial state estimate [x, y, theta, vx, vy, omega]
            initial_covariance: Initial state covariance matrix [6x6]
            process_noise: Process noise covariance matrix [6x6]
            measurement_noise: Measurement noise covariance matrix
        """
        self.state = initial_state.copy()
        self.covariance = initial_covariance.copy()
        self.process_noise = process_noise.copy()
        self.measurement_noise = measurement_noise.copy()
        
        logger.info("Initialized Extended Kalman Filter")
    
    def predict(
        self,
        control_input: np.ndarray,
        dt: float,
    ) -> None:
        """Predict state using motion model.
        
        Args:
            control_input: Control input [vx, vy, omega]
            dt: Time step
        """
        # State: [x, y, theta, vx, vy, omega]
        x, y, theta, vx, vy, omega = self.state
        
        # Motion model (constant velocity with control input)
        new_state = np.array([
            x + vx * dt,
            y + vy * dt,
            theta + omega * dt,
            control_input[0],  # Update velocity from control
            control_input[1],
            control_input[2],
        ])
        
        # Jacobian of motion model
        F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ])
        
        # Predict state and covariance
        self.state = new_state
        self.covariance = F @ self.covariance @ F.T + self.process_noise
        
        # Normalize orientation
        self.state[2] = np.mod(self.state[2], 2 * np.pi)
    
    def update(
        self,
        measurement: np.ndarray,
        measurement_function: callable,
        measurement_jacobian: callable,
    ) -> None:
        """Update state using measurement.
        
        Args:
            measurement: Sensor measurement
            measurement_function: Function h(x) that maps state to measurement
            measurement_jacobian: Function H(x) that computes measurement Jacobian
        """
        # Predict measurement
        predicted_measurement = measurement_function(self.state)
        
        # Compute measurement Jacobian
        H = measurement_jacobian(self.state)
        
        # Innovation
        innovation = measurement - predicted_measurement
        
        # Innovation covariance
        S = H @ self.covariance @ H.T + self.measurement_noise
        
        # Kalman gain
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        # Update state and covariance
        self.state += K @ innovation
        self.covariance = (np.eye(len(self.state)) - K @ H) @ self.covariance
        
        # Normalize orientation
        self.state[2] = np.mod(self.state[2], 2 * np.pi)
    
    def get_position(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get position and orientation estimate.
        
        Returns:
            Tuple of (position, orientation) where position is [x, y]
        """
        return self.state[:2], self.state[2]
    
    def get_covariance(self) -> np.ndarray:
        """Get position covariance matrix.
        
        Returns:
            2x2 covariance matrix for position
        """
        return self.covariance[:2, :2]
    
    def get_state_statistics(self) -> dict:
        """Get state estimation statistics.
        
        Returns:
            Dictionary containing state statistics
        """
        position, orientation = self.get_position()
        covariance = self.get_covariance()
        
        return {
            "position": position,
            "orientation": orientation,
            "covariance": covariance,
            "state": self.state,
            "state_covariance": self.covariance,
        }
