"""Evaluation metrics for robot localization algorithms."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2

logger = logging.getLogger(__name__)


class LocalizationMetrics:
    """Metrics for evaluating localization performance.
    
    Provides comprehensive metrics for evaluating the performance of
    localization algorithms including accuracy, consistency, and efficiency.
    """
    
    def __init__(self) -> None:
        """Initialize the metrics calculator."""
        self.reset()
    
    def reset(self) -> None:
        """Reset all accumulated metrics."""
        self.true_positions = []
        self.estimated_positions = []
        self.true_orientations = []
        self.estimated_orientations = []
        self.covariances = []
        self.computation_times = []
        self.effective_particles = []
    
    def add_measurement(
        self,
        true_position: np.ndarray,
        estimated_position: np.ndarray,
        true_orientation: float,
        estimated_orientation: float,
        covariance: Optional[np.ndarray] = None,
        computation_time: Optional[float] = None,
        effective_particles: Optional[float] = None,
    ) -> None:
        """Add a measurement to the metrics.
        
        Args:
            true_position: True robot position [x, y]
            estimated_position: Estimated robot position [x, y]
            true_orientation: True robot orientation (radians)
            estimated_orientation: Estimated robot orientation (radians)
            covariance: Position covariance matrix [2x2]
            computation_time: Time taken for estimation (seconds)
            effective_particles: Effective number of particles (for PF)
        """
        self.true_positions.append(true_position.copy())
        self.estimated_positions.append(estimated_position.copy())
        self.true_orientations.append(true_orientation)
        self.estimated_orientations.append(estimated_orientation)
        
        if covariance is not None:
            self.covariances.append(covariance.copy())
        
        if computation_time is not None:
            self.computation_times.append(computation_time)
        
        if effective_particles is not None:
            self.effective_particles.append(effective_particles)
    
    def calculate_position_rmse(self) -> float:
        """Calculate Root Mean Square Error for position.
        
        Returns:
            Position RMSE in meters
        """
        if not self.true_positions:
            return 0.0
        
        true_positions = np.array(self.true_positions)
        estimated_positions = np.array(self.estimated_positions)
        
        errors = np.linalg.norm(true_positions - estimated_positions, axis=1)
        return np.sqrt(np.mean(errors**2))
    
    def calculate_orientation_rmse(self) -> float:
        """Calculate Root Mean Square Error for orientation.
        
        Returns:
            Orientation RMSE in radians
        """
        if not self.true_orientations:
            return 0.0
        
        true_orientations = np.array(self.true_orientations)
        estimated_orientations = np.array(self.estimated_orientations)
        
        # Handle circular statistics
        errors = estimated_orientations - true_orientations
        errors = np.mod(errors + np.pi, 2*np.pi) - np.pi
        
        return np.sqrt(np.mean(errors**2))
    
    def calculate_position_mae(self) -> float:
        """Calculate Mean Absolute Error for position.
        
        Returns:
            Position MAE in meters
        """
        if not self.true_positions:
            return 0.0
        
        true_positions = np.array(self.true_positions)
        estimated_positions = np.array(self.estimated_positions)
        
        errors = np.linalg.norm(true_positions - estimated_positions, axis=1)
        return np.mean(errors)
    
    def calculate_orientation_mae(self) -> float:
        """Calculate Mean Absolute Error for orientation.
        
        Returns:
            Orientation MAE in radians
        """
        if not self.true_orientations:
            return 0.0
        
        true_orientations = np.array(self.true_orientations)
        estimated_orientations = np.array(self.estimated_orientations)
        
        # Handle circular statistics
        errors = estimated_orientations - true_orientations
        errors = np.mod(errors + np.pi, 2*np.pi) - np.pi
        
        return np.mean(np.abs(errors))
    
    def calculate_consistency(self) -> Dict[str, float]:
        """Calculate consistency metrics.
        
        Returns:
            Dictionary containing consistency metrics
        """
        if not self.covariances:
            return {"nees": 0.0, "anees": 0.0, "consistency_rate": 0.0}
        
        true_positions = np.array(self.true_positions)
        estimated_positions = np.array(self.estimated_positions)
        covariances = np.array(self.covariances)
        
        # Normalized Estimation Error Squared (NEES)
        nees_values = []
        for i in range(len(true_positions)):
            error = true_positions[i] - estimated_positions[i]
            nees = error.T @ np.linalg.inv(covariances[i]) @ error
            nees_values.append(nees)
        
        nees_values = np.array(nees_values)
        nees = np.mean(nees_values)
        
        # Average NEES (ANEES)
        anees = nees
        
        # Consistency rate (percentage of measurements within confidence bounds)
        confidence_level = 0.95
        chi2_threshold = chi2.ppf(confidence_level, df=2)
        consistent_count = np.sum(nees_values <= chi2_threshold)
        consistency_rate = consistent_count / len(nees_values) * 100
        
        return {
            "nees": nees,
            "anees": anees,
            "consistency_rate": consistency_rate,
        }
    
    def calculate_efficiency_metrics(self) -> Dict[str, float]:
        """Calculate efficiency metrics.
        
        Returns:
            Dictionary containing efficiency metrics
        """
        metrics = {}
        
        # Average computation time
        if self.computation_times:
            metrics["avg_computation_time"] = np.mean(self.computation_times)
            metrics["max_computation_time"] = np.max(self.computation_times)
            metrics["min_computation_time"] = np.min(self.computation_times)
        
        # Average effective particles (for particle filter)
        if self.effective_particles:
            metrics["avg_effective_particles"] = np.mean(self.effective_particles)
            metrics["min_effective_particles"] = np.min(self.effective_particles)
        
        return metrics
    
    def calculate_trajectory_metrics(self) -> Dict[str, float]:
        """Calculate trajectory-level metrics.
        
        Returns:
            Dictionary containing trajectory metrics
        """
        if len(self.true_positions) < 2:
            return {}
        
        true_positions = np.array(self.true_positions)
        estimated_positions = np.array(self.estimated_positions)
        
        # Calculate trajectory lengths
        true_trajectory_length = np.sum(np.linalg.norm(
            np.diff(true_positions, axis=0), axis=1
        ))
        estimated_trajectory_length = np.sum(np.linalg.norm(
            np.diff(estimated_positions, axis=0), axis=1
        ))
        
        # Calculate drift
        final_error = np.linalg.norm(
            true_positions[-1] - estimated_positions[-1]
        )
        
        # Calculate cumulative error
        cumulative_error = np.sum(np.linalg.norm(
            true_positions - estimated_positions, axis=1
        ))
        
        return {
            "true_trajectory_length": true_trajectory_length,
            "estimated_trajectory_length": estimated_trajectory_length,
            "final_error": final_error,
            "cumulative_error": cumulative_error,
            "trajectory_length_ratio": estimated_trajectory_length / true_trajectory_length,
        }
    
    def get_all_metrics(self) -> Dict[str, float]:
        """Calculate all available metrics.
        
        Returns:
            Dictionary containing all metrics
        """
        metrics = {}
        
        # Position metrics
        metrics["position_rmse"] = self.calculate_position_rmse()
        metrics["position_mae"] = self.calculate_position_mae()
        
        # Orientation metrics
        metrics["orientation_rmse"] = self.calculate_orientation_rmse()
        metrics["orientation_mae"] = self.calculate_orientation_mae()
        
        # Consistency metrics
        consistency_metrics = self.calculate_consistency()
        metrics.update(consistency_metrics)
        
        # Efficiency metrics
        efficiency_metrics = self.calculate_efficiency_metrics()
        metrics.update(efficiency_metrics)
        
        # Trajectory metrics
        trajectory_metrics = self.calculate_trajectory_metrics()
        metrics.update(trajectory_metrics)
        
        return metrics
    
    def print_summary(self) -> None:
        """Print a summary of all metrics."""
        metrics = self.get_all_metrics()
        
        print("=== Localization Performance Summary ===")
        print(f"Position RMSE: {metrics['position_rmse']:.4f} m")
        print(f"Position MAE:  {metrics['position_mae']:.4f} m")
        print(f"Orientation RMSE: {metrics['orientation_rmse']:.4f} rad ({np.degrees(metrics['orientation_rmse']):.2f} deg)")
        print(f"Orientation MAE:  {metrics['orientation_mae']:.4f} rad ({np.degrees(metrics['orientation_mae']):.2f} deg)")
        
        if "nees" in metrics:
            print(f"NEES: {metrics['nees']:.4f}")
            print(f"Consistency Rate: {metrics['consistency_rate']:.2f}%")
        
        if "avg_computation_time" in metrics:
            print(f"Avg Computation Time: {metrics['avg_computation_time']*1000:.2f} ms")
        
        if "avg_effective_particles" in metrics:
            print(f"Avg Effective Particles: {metrics['avg_effective_particles']:.1f}")
        
        if "final_error" in metrics:
            print(f"Final Error: {metrics['final_error']:.4f} m")
            print(f"Cumulative Error: {metrics['cumulative_error']:.4f} m")
