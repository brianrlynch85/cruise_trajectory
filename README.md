# Bézier-Guided Cruise-Missile Trajectory Simulation

<!-- About -->
## About The Project

A simple example of point-mass flight-mechanics modeling for a powered cruise-missile trajectory.

This project integrates the equations of motion in a planar inertial frame using a cubic Bézier curve to define terminal guidance. The model combines thrust, lift, drag, gravity, propellant mass loss, and an exponential atmospheric density model. The default driver evaluates terminal impact angles of -50, -60, -70, and -80 degrees and plots the resulting trajectories and vehicle response.

The objective is to demonstrate how prescribed terminal flight-path geometry can determine an instantaneous angle of attack for each integration step.

<!-- Model Description -->
## Model Description

The current model includes:

- Two-dimensional translational equations of motion
- A cubic Bézier terminal-guidance path
- Prescribed initial and terminal flight-path constraints
- Thrust and aerodynamic lift and drag forces
- Time-varying vehicle mass
- Exponential atmospheric density
- Angle-of-attack calculation using nonlinear least squares
- Fourth-order Runge-Kutta numerical integration
- Matplotlib output for time histories and trajectory plots

The model uses a flat-Earth point-mass representation to keep the dynamics and guidance construction compact and computationally accessible.

<!-- References -->
## References

Z. Qin, X. Qi, and Y. Fu, "Terminal Guidance Based on Bézier Curve for Climb-and-Dive Maneuvering Trajectory with Impact Angle Constraint," *IEEE Access*, vol. 7, pp. 2969-2977, 2019, doi: 10.1109/ACCESS.2018.2883405.

data/Terminal_Guidance_Based_on_Bezier_Curve_for_Climb-.pdf

<!-- Requirements -->
## Requirements

- Python 3.12+
- NumPy
- SciPy
- Matplotlib

Install dependencies:

```console
foo@bar:~$ cd cruise-missile
foo@bar:~/cruise-missile$ python -m venv .venv
foo@bar:~/cruise-missile$ source .venv/bin/activate
(.venv) foo@bar:~/cruise-missile$ python -m pip install numpy scipy matplotlib
(.venv) foo@bar:~/cruise-missile$ python -m pip install -e .
```

<!-- USAGE EXAMPLES -->
## Usage

Run all four configured impact-angle cases:

```console
(.venv) foo@bar:~/cruise-missile$ python driver.py
(.venv) foo@bar:~/cruise-missile$ cruise-missile
```

The command prints terminal conditions and simulation diagnostics, then opens two Matplotlib windows containing:

- Altitude, speed, and altitude-versus-downrange plots
- Flight-path angle, angle-of-attack, and normal-load-factor plots

Simulation parameters can be changed in `src/simulation_config.py`.

<!-- Limitations -->
## Simplifying Assumptions

The trajectory reconstruction employs the following simplifying assumptions:

- **Two-degree-of-freedom dynamics:** The vehicle is modeled as a point mass in the x-y plane containing a 2D Bezeier curve, neglecting out of plane movement and the Earth's rotation.
- **Constant vehicle coefficients:** Reference area and aerodynamic coefficients are held constant.
- **Linear angle-of-attack lift model:** Lift is modeled as a quadratic polynomial in angle of attack.
- **Exponential atmosphere:** Atmospheric density varies exponentially with altitude.
- **Constant thrust magnitude:** Thrust is modeled at a fixed maximum value and does not vary.

<!-- ROADMAP -->
## Roadmap

| Priority | Defect | Recommended action |
|---|---|---|
| **High** | Limited coefficient fidelity | Replace constant aerodynamic coefficients with Mach-, Reynolds-, and angle-of-attack-dependent models. |
| **Medium** | No automated comparison | Add regression tests for initial conditions, terminal states, Bézier geometry, conservation limits, and selected impact-angle cases. |
| **Medium** | Earth model limitation | Extend the dynamics to a spherical or higher-fidelity Earth model including rotational effects |

<!-- LICENSE -->
## License

See `LICENSE.txt` for more information.
