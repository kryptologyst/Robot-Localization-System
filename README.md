# Robot Localization System

Research-ready implementation of robot localization algorithms including Particle Filters, Extended Kalman Filters (EKF), and Unscented Kalman Filters (UKF) for mobile robot state estimation.

## Features

- **Multiple Localization Algorithms**: Particle Filter, EKF, and UKF implementations
- **Comprehensive Evaluation**: Detailed metrics including RMSE, MAE, NEES, and consistency analysis
- **Simulation Environment**: 2D environment with obstacles, landmarks, and realistic sensor models
- **Modern Python**: Type hints, comprehensive docstrings, and deterministic seeding
- **Research Ready**: Clean, reproducible code suitable for education and research

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Robot-Localization-System.git
cd Robot-Localization-System

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```python
from robot_localization import ParticleFilter, RobotSimulation, LocalizationMetrics

# Create simulation environment
sim = RobotSimulation(map_size=10.0, sensor_noise=0.1)

# Initialize particle filter
pf = ParticleFilter(map_size=10.0, num_particles=1000)

# Run localization
for step in range(100):
    # Get control input and measurements
    control_input = np.array([0.5, 0.5, 0.2])  # [vx, vy, omega]
    measurements = sim.get_sensor_measurements()
    
    # Update particle filter
    pf.predict(control_input[:2], control_input[2], dt=0.1)
    pf.update(measurements, sim.sensor_noise, sim.landmarks)
    
    # Get position estimate
    position, orientation = pf.estimate_position()
```

### Run Demo

```bash
python demo/localization_demo.py
```

## Algorithm Comparison

The system provides three main localization algorithms:

### Particle Filter (PF)
- **Best for**: Non-Gaussian distributions, multi-modal uncertainty
- **Pros**: Handles arbitrary distributions, robust to outliers
- **Cons**: Computational cost scales with particle count

### Extended Kalman Filter (EKF)
- **Best for**: Smooth, well-modeled systems with Gaussian noise
- **Pros**: Computationally efficient, provides uncertainty estimates
- **Cons**: Assumes Gaussian distributions, linearization errors

### Unscented Kalman Filter (UKF)
- **Best for**: Non-linear systems with Gaussian noise
- **Pros**: Better handling of non-linearities than EKF
- **Cons**: More computationally expensive than EKF

## Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Accuracy**: Position RMSE, Orientation RMSE, MAE
- **Consistency**: NEES (Normalized Estimation Error Squared), Consistency Rate
- **Efficiency**: Computation time, Effective particles (for PF)
- **Trajectory**: Final error, Cumulative error, Trajectory length ratio

## Configuration

Configuration is managed through YAML files in the `config/` directory:

```yaml
simulation:
  map_size: 10.0
  sensor_range: 5.0
  sensor_noise: 0.1
  num_steps: 100

particle_filter:
  num_particles: 1000
  resample_threshold: 0.5
```

## Project Structure

```
robot-localization-system/
├── src/robot_localization/
│   ├── estimators/          # Localization algorithms
│   │   ├── particle_filter.py
│   │   ├── ekf.py
│   │   └── ukf.py
│   ├── simulation/          # Simulation environment
│   │   └── environment.py
│   └── utils/               # Utilities
│       ├── metrics.py
│       ├── device.py
│       └── seeding.py
├── demo/                    # Demonstration scripts
├── config/                  # Configuration files
├── tests/                   # Unit tests
├── assets/                  # Output artifacts
└── docs/                    # Documentation
```

## Safety and Limitations

**IMPORTANT DISCLAIMER**: This software is designed for research and educational purposes only. It is NOT intended for use in safety-critical applications or real-world robot deployment without extensive testing and expert review.

### Known Limitations

- Simulation environment is simplified (2D, ideal sensors)
- No real-time performance guarantees
- Limited to known landmark-based localization
- No consideration of dynamic obstacles or moving landmarks

### Safety Considerations

- All algorithms include dry-run simulation capabilities
- Velocity and effort limits should be implemented for real robots
- Emergency stop mechanisms must be added for hardware deployment
- Sensor failure modes are not modeled

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with proper tests
4. Ensure code passes linting (`black`, `ruff`)
5. Submit a pull request

## Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run linting
black src/ tests/
ruff check src/ tests/

# Install pre-commit hooks
pre-commit install
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{robot_localization_system,
  title={Robot Localization System: A Modern Implementation of State Estimation Algorithms},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Robot-Localization-System}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Based on classical localization algorithms from robotics literature
- Inspired by modern implementations in ROS 2 and robotics research
- Built with modern Python best practices and type safety
# Robot-Localization-System
