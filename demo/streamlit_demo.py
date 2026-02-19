"""Streamlit demo for robot localization system."""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

from robot_localization.estimators.particle_filter import ParticleFilter
from robot_localization.estimators.ekf import ExtendedKalmanFilter
from robot_localization.estimators.ukf import UnscentedKalmanFilter
from robot_localization.simulation.environment import RobotSimulation
from robot_localization.utils.metrics import LocalizationMetrics
from robot_localization.utils.seeding import set_deterministic_seed


def create_ekf_measurement_functions(landmarks):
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


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Robot Localization System",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Robot Localization System")
    st.markdown("Interactive demonstration of particle filters, EKF, and UKF for robot localization")
    
    # Sidebar controls
    st.sidebar.header("Simulation Parameters")
    
    # Algorithm selection
    algorithms = st.sidebar.multiselect(
        "Select algorithms to compare:",
        ["Particle Filter", "Extended Kalman Filter", "Unscented Kalman Filter"],
        default=["Particle Filter", "Extended Kalman Filter"]
    )
    
    # Simulation parameters
    map_size = st.sidebar.slider("Map Size", 5.0, 20.0, 10.0, 0.5)
    sensor_noise = st.sidebar.slider("Sensor Noise", 0.01, 0.5, 0.1, 0.01)
    num_particles = st.sidebar.slider("Number of Particles (PF)", 100, 2000, 1000, 100)
    num_steps = st.sidebar.slider("Simulation Steps", 50, 200, 100, 10)
    
    # Control parameters
    st.sidebar.header("Robot Control")
    velocity_x = st.sidebar.slider("Velocity X", -2.0, 2.0, 0.5, 0.1)
    velocity_y = st.sidebar.slider("Velocity Y", -2.0, 2.0, 0.5, 0.1)
    angular_velocity = st.sidebar.slider("Angular Velocity", -1.0, 1.0, 0.2, 0.1)
    
    # Run simulation button
    if st.sidebar.button("🚀 Run Simulation", type="primary"):
        run_simulation(
            algorithms, map_size, sensor_noise, num_particles, 
            num_steps, velocity_x, velocity_y, angular_velocity
        )


def run_simulation(algorithms, map_size, sensor_noise, num_particles, num_steps, vx, vy, omega):
    """Run the localization simulation."""
    
    # Set up simulation
    set_deterministic_seed(42)
    sim = RobotSimulation(map_size=map_size, sensor_noise=sensor_noise, seed=42)
    landmarks = np.array(sim.landmarks)
    
    # Initialize estimators
    estimators = {}
    metrics = {}
    
    if "Particle Filter" in algorithms:
        estimators["Particle Filter"] = ParticleFilter(
            map_size=map_size,
            num_particles=num_particles,
            sensor_noise=sensor_noise,
            motion_noise=0.05,
            seed=42,
        )
        metrics["Particle Filter"] = LocalizationMetrics()
    
    if "Extended Kalman Filter" in algorithms:
        initial_state = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(len(landmarks) * 2) * sensor_noise**2
        
        estimators["Extended Kalman Filter"] = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        metrics["Extended Kalman Filter"] = LocalizationMetrics()
    
    if "Unscented Kalman Filter" in algorithms:
        initial_state = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        initial_covariance = np.eye(6) * 0.1
        process_noise = np.eye(6) * 0.01
        measurement_noise = np.eye(len(landmarks) * 2) * sensor_noise**2
        
        estimators["Unscented Kalman Filter"] = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        metrics["Unscented Kalman Filter"] = LocalizationMetrics()
    
    # Create measurement functions for EKF/UKF
    measurement_function, measurement_jacobian = create_ekf_measurement_functions(landmarks)
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Simulation loop
    for step in range(num_steps):
        # Generate control input
        control_input = np.array([vx, vy, omega])
        
        # Update robot
        sim.update_robot(control_input, dt=0.1)
        
        # Get measurements
        sensor_measurements = sim.get_sensor_measurements()
        
        # Update estimators
        for name, estimator in estimators.items():
            start_time = time.time()
            
            if name == "Particle Filter":
                estimator.predict(control_input[:2], control_input[2], dt=0.1)
                if len(sensor_measurements) > 0:
                    estimator.update(sensor_measurements, sensor_noise, landmarks)
                position, orientation = estimator.estimate_position()
                covariance = estimator.estimate_covariance()
                effective_particles = estimator.get_effective_particles()
                
            elif name == "Extended Kalman Filter":
                estimator.predict(control_input, dt=0.1)
                if len(sensor_measurements) > 0:
                    estimator.update(sensor_measurements, measurement_function, measurement_jacobian)
                position, orientation = estimator.get_position()
                covariance = estimator.get_covariance()
                effective_particles = None
                
            elif name == "Unscented Kalman Filter":
                estimator.predict(control_input, dt=0.1)
                if len(sensor_measurements) > 0:
                    estimator.update(sensor_measurements, measurement_function)
                position, orientation = estimator.get_position()
                covariance = estimator.get_covariance()
                effective_particles = None
            
            computation_time = time.time() - start_time
            
            # Record metrics
            true_position = sim.robot_position[:2]
            true_orientation = sim.robot_position[2]
            
            metrics[name].add_measurement(
                true_position, position, true_orientation, orientation,
                covariance, computation_time, effective_particles
            )
        
        # Update progress
        progress = (step + 1) / num_steps
        progress_bar.progress(progress)
        status_text.text(f"Step {step + 1}/{num_steps}")
    
    # Display results
    st.success("Simulation completed!")
    
    # Results tabs
    tab1, tab2, tab3 = st.tabs(["📊 Performance Metrics", "📈 Trajectory Plot", "🔍 Detailed Analysis"])
    
    with tab1:
        display_metrics(metrics)
    
    with tab2:
        display_trajectory_plot(sim, estimators, landmarks)
    
    with tab3:
        display_detailed_analysis(metrics)


def display_metrics(metrics):
    """Display performance metrics."""
    st.header("Performance Metrics")
    
    # Create metrics table
    data = []
    for name, metric in metrics.items():
        all_metrics = metric.get_all_metrics()
        data.append({
            "Algorithm": name,
            "Position RMSE (m)": f"{all_metrics.get('position_rmse', 0.0):.4f}",
            "Orientation RMSE (deg)": f"{np.degrees(all_metrics.get('orientation_rmse', 0.0)):.2f}",
            "NEES": f"{all_metrics.get('nees', 0.0):.4f}",
            "Avg Time (ms)": f"{all_metrics.get('avg_computation_time', 0.0)*1000:.2f}",
        })
    
    st.table(data)
    
    # Metrics plots
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Position RMSE")
        algorithms = list(metrics.keys())
        rmse_values = [metrics[alg].calculate_position_rmse() for alg in algorithms]
        
        fig, ax = plt.subplots()
        ax.bar(algorithms, rmse_values)
        ax.set_ylabel("RMSE (m)")
        ax.set_title("Position Root Mean Square Error")
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Computation Time")
        time_values = [metrics[alg].get_all_metrics().get('avg_computation_time', 0.0)*1000 for alg in algorithms]
        
        fig, ax = plt.subplots()
        ax.bar(algorithms, time_values)
        ax.set_ylabel("Time (ms)")
        ax.set_title("Average Computation Time")
        plt.xticks(rotation=45)
        st.pyplot(fig)


def display_trajectory_plot(sim, estimators, landmarks):
    """Display trajectory plot."""
    st.header("Trajectory Visualization")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot obstacles
    for obs_x, obs_y, obs_radius in sim.obstacles:
        circle = plt.Circle((obs_x, obs_y), obs_radius, color='black', alpha=0.7)
        ax.add_patch(circle)
    
    # Plot landmarks
    for landmark_x, landmark_y in landmarks:
        ax.plot(landmark_x, landmark_y, 'g^', markersize=10, label='Landmarks' if landmark_x == landmarks[0][0] else "")
    
    # Plot true trajectory
    ax.plot(sim.robot_position[0], sim.robot_position[1], 'ro', markersize=8, label='True Position')
    
    # Plot estimated trajectories
    colors = ['blue', 'red', 'orange']
    for i, (name, estimator) in enumerate(estimators.items()):
        if name == "Particle Filter":
            # Plot particles
            ax.scatter(estimator.particles[:, 0], estimator.particles[:, 1], 
                      c=colors[i], s=1, alpha=0.3, label=f'{name} Particles')
        
        # Plot estimated position
        if name == "Particle Filter":
            position, _ = estimator.estimate_position()
        else:
            position, _ = estimator.get_position()
        
        ax.plot(position[0], position[1], 'x', color=colors[i], markersize=12, label=f'{name} Estimate')
    
    ax.set_xlim(0, sim.map_size)
    ax.set_ylim(0, sim.map_size)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title('Robot Localization Results')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal')
    
    st.pyplot(fig)


def display_detailed_analysis(metrics):
    """Display detailed analysis."""
    st.header("Detailed Analysis")
    
    for name, metric in metrics.items():
        st.subheader(f"{name}")
        
        all_metrics = metric.get_all_metrics()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Position RMSE", f"{all_metrics.get('position_rmse', 0.0):.4f} m")
            st.metric("Position MAE", f"{all_metrics.get('position_mae', 0.0):.4f} m")
        
        with col2:
            st.metric("Orientation RMSE", f"{np.degrees(all_metrics.get('orientation_rmse', 0.0)):.2f}°")
            st.metric("Orientation MAE", f"{np.degrees(all_metrics.get('orientation_mae', 0.0)):.2f}°")
        
        with col3:
            st.metric("NEES", f"{all_metrics.get('nees', 0.0):.4f}")
            st.metric("Consistency Rate", f"{all_metrics.get('consistency_rate', 0.0):.1f}%")
        
        if 'avg_effective_particles' in all_metrics:
            st.metric("Avg Effective Particles", f"{all_metrics['avg_effective_particles']:.1f}")
        
        st.metric("Avg Computation Time", f"{all_metrics.get('avg_computation_time', 0.0)*1000:.2f} ms")


if __name__ == "__main__":
    main()
