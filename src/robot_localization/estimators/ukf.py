"""Unscented Kalman Filter (UKF) implementation for robot localization."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cholesky

logger = logging.getLogger(__name__)


class UnscentedKalmanFilter:
    """Unscented Kalman Filter for robot localization.
    
    Implements a UKF for estimating robot position and orientation
    using sigma points to handle nonlinear motion and measurement models.
    
    Attributes:
        state: Current state estimate [x, y, theta, vx, vy, omega]
        covariance: State covariance matrix [6x6]
        process_noise: Process noise covariance matrix
        measurement_noise: Measurement noise covariance matrix
        alpha: UKF parameter for sigma point spread
        beta: UKF parameter for distribution type
        kappa: UKF parameter for sigma point selection
    """
    
    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise: np.ndarray,
        measurement_noise: np.ndarray,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        """Initialize the UKF.
        
        Args:
            initial_state: Initial state estimate [x, y, theta, vx, vy, omega]
            initial_covariance: Initial state covariance matrix [6x6]
            process_noise: Process noise covariance matrix [6x6]
            measurement_noise: Measurement noise covariance matrix
            alpha: UKF parameter for sigma point spread
            beta: UKF parameter for distribution type
            kappa: UKF parameter for sigma point selection
        """
        self.state = initial_state.copy()
        self.covariance = initial_covariance.copy()
        self.process_noise = process_noise.copy()
        self.measurement_noise = measurement_noise.copy()
        
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        
        # Calculate UKF parameters
        self.n = len(initial_state)  # State dimension
        self.lambda_ = alpha**2 * (self.n + kappa) - self.n
        
        # Calculate weights
        self.Wm = np.zeros(2 * self.n + 1)
        self.Wc = np.zeros(2 * self.n + 1)
        
        self.Wm[0] = self.lambda_ / (self.n + self.lambda_)
        self.Wc[0] = self.lambda_ / (self.n + self.lambda_) + (1 - alpha**2 + beta)
        
        for i in range(1, 2 * self.n + 1):
            self.Wm[i] = 1.0 / (2 * (self.n + self.lambda_))
            self.Wc[i] = 1.0 / (2 * (self.n + self.lambda_))
        
        logger.info("Initialized Unscented Kalman Filter")
    
    def _generate_sigma_points(self) -> np.ndarray:
        """Generate sigma points for UKF.
        
        Returns:
            Sigma points matrix [2n+1, n]
        """
        sigma_points = np.zeros((2 * self.n + 1, self.n))
        sigma_points[0] = self.state
        
        # Cholesky decomposition
        try:
            L = cholesky((self.n + self.lambda_) * self.covariance)
        except np.linalg.LinAlgError:
            # Fallback to eigenvalue decomposition if Cholesky fails
            eigenvals, eigenvecs = np.linalg.eigh(self.covariance)
            eigenvals = np.maximum(eigenvals, 1e-12)  # Ensure positive
            L = eigenvecs @ np.diag(np.sqrt(eigenvals * (self.n + self.lambda_)))
        
        for i in range(self.n):
            sigma_points[i + 1] = self.state + L[:, i]
            sigma_points[i + 1 + self.n] = self.state - L[:, i]
        
        return sigma_points
    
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
        # Generate sigma points
        sigma_points = self._generate_sigma_points()
        
        # Transform sigma points through motion model
        transformed_points = np.zeros_like(sigma_points)
        
        for i, point in enumerate(sigma_points):
            x, y, theta, vx, vy, omega = point
            
            # Motion model (constant velocity with control input)
            new_state = np.array([
                x + vx * dt,
                y + vy * dt,
                theta + omega * dt,
                control_input[0],  # Update velocity from control
                control_input[1],
                control_input[2],
            ])
            
            transformed_points[i] = new_state
        
        # Predict mean and covariance
        self.state = np.average(transformed_points, axis=0, weights=self.Wm)
        
        # Calculate covariance
        diff = transformed_points - self.state
        self.covariance = np.zeros((self.n, self.n))
        
        for i in range(2 * self.n + 1):
            self.covariance += self.Wc[i] * np.outer(diff[i], diff[i])
        
        self.covariance += self.process_noise
        
        # Normalize orientation
        self.state[2] = np.mod(self.state[2], 2 * np.pi)
    
    def update(
        self,
        measurement: np.ndarray,
        measurement_function: callable,
    ) -> None:
        """Update state using measurement.
        
        Args:
            measurement: Sensor measurement
            measurement_function: Function h(x) that maps state to measurement
        """
        # Generate sigma points
        sigma_points = self._generate_sigma_points()
        
        # Transform sigma points through measurement model
        measurement_points = np.array([
            measurement_function(point) for point in sigma_points
        ])
        
        # Predict measurement mean and covariance
        measurement_mean = np.average(measurement_points, axis=0, weights=self.Wm)
        
        # Calculate measurement covariance and cross-covariance
        measurement_diff = measurement_points - measurement_mean
        state_diff = sigma_points - self.state
        
        measurement_covariance = np.zeros((len(measurement), len(measurement)))
        cross_covariance = np.zeros((self.n, len(measurement)))
        
        for i in range(2 * self.n + 1):
            measurement_covariance += self.Wc[i] * np.outer(
                measurement_diff[i], measurement_diff[i]
            )
            cross_covariance += self.Wc[i] * np.outer(
                state_diff[i], measurement_diff[i]
            )
        
        measurement_covariance += self.measurement_noise
        
        # Kalman gain
        K = cross_covariance @ np.linalg.inv(measurement_covariance)
        
        # Innovation
        innovation = measurement - measurement_mean
        
        # Update state and covariance
        self.state += K @ innovation
        self.covariance -= K @ measurement_covariance @ K.T
        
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
