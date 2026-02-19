"""Simulation environment for robot localization testing."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

logger = logging.getLogger(__name__)


class RobotSimulation:
    """Simulation environment for robot localization.
    
    Provides a 2D environment with obstacles, landmarks, and robot dynamics
    for testing localization algorithms.
    
    Attributes:
        map_size: Size of the square environment
        obstacles: List of obstacle positions and sizes
        landmarks: List of landmark positions
        robot_position: True robot position [x, y, theta]
        robot_velocity: Robot velocity [vx, vy, omega]
        sensor_range: Maximum sensor range
        sensor_noise: Sensor measurement noise
    """
    
    def __init__(
        self,
        map_size: float = 10.0,
        obstacles: Optional[List[Tuple[float, float, float]]] = None,
        landmarks: Optional[List[Tuple[float, float]]] = None,
        sensor_range: float = 5.0,
        sensor_noise: float = 0.1,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the simulation environment.
        
        Args:
            map_size: Size of the square environment
            obstacles: List of (x, y, radius) for circular obstacles
            landmarks: List of (x, y) landmark positions
            sensor_range: Maximum sensor range
            sensor_noise: Standard deviation of sensor noise
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
            
        self.map_size = map_size
        self.sensor_range = sensor_range
        self.sensor_noise = sensor_noise
        
        # Default obstacles if none provided
        if obstacles is None:
            self.obstacles = [
                (2.0, 2.0, 0.5),
                (7.0, 3.0, 0.8),
                (4.0, 7.0, 0.6),
                (8.0, 8.0, 0.4),
            ]
        else:
            self.obstacles = obstacles
        
        # Default landmarks if none provided
        if landmarks is None:
            self.landmarks = [
                (1.0, 1.0),
                (9.0, 1.0),
                (1.0, 9.0),
                (9.0, 9.0),
                (5.0, 5.0),
            ]
        else:
            self.landmarks = landmarks
        
        # Initialize robot state
        self.robot_position = np.array([1.0, 1.0, 0.0])  # [x, y, theta]
        self.robot_velocity = np.array([0.0, 0.0, 0.0])  # [vx, vy, omega]
        
        logger.info(f"Initialized simulation with {len(self.obstacles)} obstacles and {len(self.landmarks)} landmarks")
    
    def set_robot_state(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> None:
        """Set robot state.
        
        Args:
            position: Robot position [x, y, theta]
            velocity: Robot velocity [vx, vy, omega]
        """
        self.robot_position = position.copy()
        self.robot_velocity = velocity.copy()
    
    def update_robot(
        self,
        control_input: np.ndarray,
        dt: float,
    ) -> None:
        """Update robot state using control input.
        
        Args:
            control_input: Control input [vx, vy, omega]
            dt: Time step
        """
        # Update velocity
        self.robot_velocity = control_input.copy()
        
        # Update position
        self.robot_position[0] += self.robot_velocity[0] * dt
        self.robot_position[1] += self.robot_velocity[1] * dt
        self.robot_position[2] += self.robot_velocity[2] * dt
        
        # Keep robot within bounds
        self.robot_position[0] = np.clip(self.robot_position[0], 0, self.map_size)
        self.robot_position[1] = np.clip(self.robot_position[1], 0, self.map_size)
        self.robot_position[2] = np.mod(self.robot_position[2], 2 * np.pi)
        
        # Check for collisions with obstacles
        self._check_collisions()
    
    def _check_collisions(self) -> None:
        """Check for collisions with obstacles and adjust position."""
        robot_x, robot_y = self.robot_position[:2]
        
        for obs_x, obs_y, obs_radius in self.obstacles:
            distance = np.sqrt((robot_x - obs_x)**2 + (robot_y - obs_y)**2)
            
            if distance < obs_radius + 0.1:  # Robot radius
                # Move robot away from obstacle
                direction = np.array([robot_x - obs_x, robot_y - obs_y])
                if np.linalg.norm(direction) > 0:
                    direction /= np.linalg.norm(direction)
                    self.robot_position[:2] = np.array([obs_x, obs_y]) + direction * (obs_radius + 0.1)
    
    def get_sensor_measurements(self) -> np.ndarray:
        """Get sensor measurements (range/bearing to landmarks).
        
        Returns:
            Array of range/bearing measurements to visible landmarks
        """
        measurements = []
        robot_x, robot_y, robot_theta = self.robot_position
        
        for landmark_x, landmark_y in self.landmarks:
            # Calculate range and bearing
            dx = landmark_x - robot_x
            dy = landmark_y - robot_y
            range_meas = np.sqrt(dx**2 + dy**2)
            bearing_meas = np.arctan2(dy, dx) - robot_theta
            
            # Normalize bearing to [-π, π]
            bearing_meas = np.mod(bearing_meas + np.pi, 2*np.pi) - np.pi
            
            # Check if landmark is within sensor range
            if range_meas <= self.sensor_range:
                # Add noise
                range_noisy = range_meas + np.random.normal(0, self.sensor_noise)
                bearing_noisy = bearing_meas + np.random.normal(0, self.sensor_noise)
                
                measurements.extend([range_noisy, bearing_noisy])
        
        return np.array(measurements)
    
    def get_odometry_measurement(self) -> np.ndarray:
        """Get odometry measurement (velocity with noise).
        
        Returns:
            Noisy velocity measurement [vx, vy, omega]
        """
        noise = np.random.normal(0, self.sensor_noise, 3)
        return self.robot_velocity + noise
    
    def is_valid_position(self, position: np.ndarray) -> bool:
        """Check if a position is valid (no collisions).
        
        Args:
            position: Position to check [x, y]
            
        Returns:
            True if position is valid
        """
        x, y = position[:2]
        
        # Check bounds
        if x < 0 or x > self.map_size or y < 0 or y > self.map_size:
            return False
        
        # Check obstacles
        for obs_x, obs_y, obs_radius in self.obstacles:
            distance = np.sqrt((x - obs_x)**2 + (y - obs_y)**2)
            if distance < obs_radius + 0.1:  # Robot radius
                return False
        
        return True
    
    def plot_environment(
        self,
        estimated_position: Optional[np.ndarray] = None,
        particles: Optional[np.ndarray] = None,
        title: str = "Robot Localization Simulation",
    ) -> None:
        """Plot the simulation environment.
        
        Args:
            estimated_position: Estimated robot position [x, y]
            particles: Particle positions [N, 2]
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot obstacles
        for obs_x, obs_y, obs_radius in self.obstacles:
            circle = Circle((obs_x, obs_y), obs_radius, color='black', alpha=0.7)
            ax.add_patch(circle)
        
        # Plot landmarks
        for landmark_x, landmark_y in self.landmarks:
            ax.plot(landmark_x, landmark_y, 'g^', markersize=10, label='Landmarks' if landmark_x == self.landmarks[0][0] else "")
        
        # Plot particles
        if particles is not None:
            ax.scatter(particles[:, 0], particles[:, 1], c='blue', s=1, alpha=0.3, label='Particles')
        
        # Plot true robot position
        robot_x, robot_y, robot_theta = self.robot_position
        ax.plot(robot_x, robot_y, 'ro', markersize=8, label='True Position')
        
        # Plot robot orientation
        dx = 0.5 * np.cos(robot_theta)
        dy = 0.5 * np.sin(robot_theta)
        ax.arrow(robot_x, robot_y, dx, dy, head_width=0.1, head_length=0.1, fc='red', ec='red')
        
        # Plot estimated position
        if estimated_position is not None:
            ax.plot(estimated_position[0], estimated_position[1], 'rx', markersize=12, label='Estimated Position')
        
        # Set plot properties
        ax.set_xlim(0, self.map_size)
        ax.set_ylim(0, self.map_size)
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.show()
    
    def get_environment_info(self) -> dict:
        """Get environment information.
        
        Returns:
            Dictionary containing environment details
        """
        return {
            "map_size": self.map_size,
            "num_obstacles": len(self.obstacles),
            "num_landmarks": len(self.landmarks),
            "sensor_range": self.sensor_range,
            "sensor_noise": self.sensor_noise,
            "robot_position": self.robot_position.copy(),
            "robot_velocity": self.robot_velocity.copy(),
        }
