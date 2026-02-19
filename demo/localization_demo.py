"""Main demonstration script for robot localization system."""

import time
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt

from robot_localization.estimators.particle_filter import ParticleFilter
from robot_localization.estimators.ekf import ExtendedKalmanFilter
from robot_localization.estimators.ukf import UnscentedKalmanFilter
from robot_localization.simulation.environment import RobotSimulation
from robot_localization.utils.metrics import LocalizationMetrics
from robot_localization.utils.seeding import set_deterministic_seed


def create_ekf_measurement_functions(landmarks: np.ndarray):
    """Create measurement functions for EKF."""
    
    def measurement_function(state):
        """Measurement function h(x) for range/bearing to landmarks."""
        x, y, theta = state[:3]
        measurements = []
        
        for landmark_x, landmark_y in landmarks:
            dx = landmark_x - x
            dy = landmark_y - y
            range_meas = np.sqrt(dx**2 + dy**2)
            bearing_meas = np.arctan2(dy, dx) - theta
            bearing_meas = np.mod(bearing_meas + np.pi, 2*np.pi) - np.pi
            
            measurements.extend([range_meas, bearing_meas])
        
        return np.array(measurements)
    
    def measurement_jacobian(state):
        """Measurement Jacobian H(x) for range/bearing to landmarks."""
        x, y, theta = state[:3]
        H = []
        
        for landmark_x, landmark_y in landmarks:
            dx = landmark_x - x
            dy = landmark_y - y
            range_meas = np.sqrt(dx**2 + dy**2)
            
            if range_meas > 1e-6:  # Avoid division by zero
                # Range partial derivatives
                dr_dx = -dx / range_meas
                dr_dy = -dy / range_meas
                dr_dtheta = 0.0
                dr_dvx = 0.0
                dr_dvy = 0.0
                dr_domega = 0.0
                
                # Bearing partial derivatives
                db_dx = dy / (dx**2 + dy**2)
                db_dy = -dx / (dx**2 + dy**2)
                db_dtheta = -1.0
                db_dvx = 0.0
                db_dvy = 0.0
                db_domega = 0.0
                
                H.append([dr_dx, dr_dy, dr_dtheta, dr_dvx, dr_dvy, dr_domega])
                H.append([db_dx, db_dy, db_dtheta, db_dvx, db_dvy, db_domega])
        
        return np.array(H) if H else np.zeros((0, 6))
    
    return measurement_function, measurement_jacobian


def run_localization_comparison(
    num_steps: int = 100,
    seed: int = 42,
    show_plots: bool = True,
) -> Dict[str, LocalizationMetrics]:
    """Run comparison between different localization algorithms.
    
    Args:
        num_steps: Number of simulation steps
        seed: Random seed for reproducibility
        show_plots: Whether to show plots during simulation
        
    Returns:
        Dictionary mapping algorithm names to their metrics
    """
    # Set deterministic seed
    set_deterministic_seed(seed)
    
    # Create simulation environment
    sim = RobotSimulation(
        map_size=10.0,
        sensor_range=5.0,
        sensor_noise=0.1,
        seed=seed,
    )
    
    # Initialize estimators
    landmarks = np.array(sim.landmarks)
    
    # Particle Filter
    pf = ParticleFilter(
        map_size=sim.map_size,
        num_particles=1000,
        sensor_noise=sim.sensor_noise,
        motion_noise=0.05,
        seed=seed,
    )
    
    # Extended Kalman Filter
    initial_state = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # [x, y, theta, vx, vy, omega]
    initial_covariance = np.eye(6) * 0.1
    process_noise = np.eye(6) * 0.01
    measurement_noise = np.eye(len(landmarks) * 2) * sim.sensor_noise**2
    
    ekf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=initial_covariance,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    )
    
    # Unscented Kalman Filter
    ukf = UnscentedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=initial_covariance,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    )
    
    # Create measurement functions for EKF/UKF
    measurement_function, measurement_jacobian = create_ekf_measurement_functions(landmarks)
    
    # Initialize metrics
    metrics = {
        "Particle Filter": LocalizationMetrics(),
        "Extended Kalman Filter": LocalizationMetrics(),
        "Unscented Kalman Filter": LocalizationMetrics(),
    }
    
    # Simulation loop
    print("Starting localization comparison...")
    
    for step in range(num_steps):
        # Generate control input (circular motion)
        t = step * 0.1
        control_input = np.array([
            0.5 * np.cos(t * 0.5),  # vx
            0.5 * np.sin(t * 0.5),  # vy
            0.2,  # omega
        ])
        
        # Update robot
        sim.update_robot(control_input, dt=0.1)
        
        # Get measurements
        sensor_measurements = sim.get_sensor_measurements()
        odometry_measurement = sim.get_odometry_measurement()
        
        # Update Particle Filter
        start_time = time.time()
        pf.predict(control_input[:2], control_input[2], dt=0.1)
        if len(sensor_measurements) > 0:
            pf.update(sensor_measurements, sim.sensor_noise, landmarks)
        pf_position, pf_orientation = pf.estimate_position()
        pf_covariance = pf.estimate_covariance()
        pf_time = time.time() - start_time
        
        # Update Extended Kalman Filter
        start_time = time.time()
        ekf.predict(control_input, dt=0.1)
        if len(sensor_measurements) > 0:
            ekf.update(sensor_measurements, measurement_function, measurement_jacobian)
        ekf_position, ekf_orientation = ekf.get_position()
        ekf_covariance = ekf.get_covariance()
        ekf_time = time.time() - start_time
        
        # Update Unscented Kalman Filter
        start_time = time.time()
        ukf.predict(control_input, dt=0.1)
        if len(sensor_measurements) > 0:
            ukf.update(sensor_measurements, measurement_function)
        ukf_position, ukf_orientation = ukf.get_position()
        ukf_covariance = ukf.get_covariance()
        ukf_time = time.time() - start_time
        
        # Record metrics
        true_position = sim.robot_position[:2]
        true_orientation = sim.robot_position[2]
        
        metrics["Particle Filter"].add_measurement(
            true_position, pf_position, true_orientation, pf_orientation,
            pf_covariance, pf_time, pf.get_effective_particles()
        )
        
        metrics["Extended Kalman Filter"].add_measurement(
            true_position, ekf_position, true_orientation, ekf_orientation,
            ekf_covariance, ekf_time
        )
        
        metrics["Unscented Kalman Filter"].add_measurement(
            true_position, ukf_position, true_orientation, ukf_orientation,
            ukf_covariance, ukf_time
        )
        
        # Plot every 20 steps
        if show_plots and step % 20 == 0:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Plot Particle Filter
            axes[0].scatter(pf.particles[:, 0], pf.particles[:, 1], c='blue', s=1, alpha=0.3)
            axes[0].plot(true_position[0], true_position[1], 'ro', markersize=8, label='True')
            axes[0].plot(pf_position[0], pf_position[1], 'rx', markersize=12, label='Estimated')
            axes[0].set_title('Particle Filter')
            axes[0].legend()
            axes[0].set_xlim(0, sim.map_size)
            axes[0].set_ylim(0, sim.map_size)
            axes[0].grid(True, alpha=0.3)
            
            # Plot EKF
            axes[1].plot(true_position[0], true_position[1], 'ro', markersize=8, label='True')
            axes[1].plot(ekf_position[0], ekf_position[1], 'rx', markersize=12, label='Estimated')
            # Plot covariance ellipse
            eigenvals, eigenvecs = np.linalg.eigh(ekf_covariance)
            angle = np.degrees(np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0]))
            width, height = 2 * np.sqrt(eigenvals)
            from matplotlib.patches import Ellipse
            ellipse = Ellipse(ekf_position, width, height, angle=angle, alpha=0.3, color='red')
            axes[1].add_patch(ellipse)
            axes[1].set_title('Extended Kalman Filter')
            axes[1].legend()
            axes[1].set_xlim(0, sim.map_size)
            axes[1].set_ylim(0, sim.map_size)
            axes[1].grid(True, alpha=0.3)
            
            # Plot UKF
            axes[2].plot(true_position[0], true_position[1], 'ro', markersize=8, label='True')
            axes[2].plot(ukf_position[0], ukf_position[1], 'rx', markersize=12, label='Estimated')
            # Plot covariance ellipse
            eigenvals, eigenvecs = np.linalg.eigh(ukf_covariance)
            angle = np.degrees(np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0]))
            width, height = 2 * np.sqrt(eigenvals)
            ellipse = Ellipse(ukf_position, width, height, angle=angle, alpha=0.3, color='red')
            axes[2].add_patch(ellipse)
            axes[2].set_title('Unscented Kalman Filter')
            axes[2].legend()
            axes[2].set_xlim(0, sim.map_size)
            axes[2].set_ylim(0, sim.map_size)
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
    
    return metrics


def print_comparison_results(metrics: Dict[str, LocalizationMetrics]) -> None:
    """Print comparison results for all algorithms."""
    print("\n" + "="*60)
    print("LOCALIZATION ALGORITHM COMPARISON RESULTS")
    print("="*60)
    
    for algorithm_name, metric in metrics.items():
        print(f"\n{algorithm_name}:")
        print("-" * len(algorithm_name))
        metric.print_summary()
    
    # Create summary table
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    
    print(f"{'Algorithm':<25} {'Pos RMSE':<10} {'Orient RMSE':<12} {'NEES':<8} {'Time (ms)':<10}")
    print("-" * 70)
    
    for algorithm_name, metric in metrics.items():
        all_metrics = metric.get_all_metrics()
        pos_rmse = all_metrics.get('position_rmse', 0.0)
        orient_rmse = all_metrics.get('orientation_rmse', 0.0)
        nees = all_metrics.get('nees', 0.0)
        avg_time = all_metrics.get('avg_computation_time', 0.0) * 1000
        
        print(f"{algorithm_name:<25} {pos_rmse:<10.4f} {orient_rmse:<12.4f} {nees:<8.4f} {avg_time:<10.2f}")


def main():
    """Main function to run the localization demonstration."""
    print("Robot Localization System Demonstration")
    print("=====================================")
    
    # Run comparison
    metrics = run_localization_comparison(
        num_steps=100,
        seed=42,
        show_plots=True,
    )
    
    # Print results
    print_comparison_results(metrics)
    
    print("\nDemonstration completed!")


if __name__ == "__main__":
    main()
