#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: driver.py
Description: Run the Bézier terminal-guidance simulation and plot its results.

Run from the project root:
   python driver.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import src.simulation_config as cfg
import src.bezier as bz
import src.constants as const
import src.forces as frc
from src.integrate_rk4 import solvesystem

###############################################################################
def run_simulation(impact_angle_deg_):
   """Integrate the equations of motion for a specified impact angle.

   Keyword arguments:
      impact_angle_deg_: Desired terminal flight-path angle in degrees.
         Uses the configured impact angle when None.

   Returns:
      Dictionary containing the integrated trajectory histories.
   """

   cfg.instance.select_impact_angle(impact_angle_deg_)

   theta0 = np.deg2rad(cfg.instance.initial_flight_path_angle)
   if impact_angle_deg_ is None:
      impact_angle_deg_ = cfg.instance.impact_angle
   impact_angle = np.deg2rad(impact_angle_deg_)

   P0 = bz.Point(cfg.instance.initial_x, cfg.instance.initial_y)
   PF = bz.Point(cfg.instance.final_x, cfg.instance.final_y)

   # Calculate both intermediate Bézier control points using the
   # selected Bézier parameters and endpoint flight-path angles.
   x1 = bz.x1(P0.x, PF.x, cfg.instance.bezier_parameter1)
   y1 = bz.y1(P0.x, x1, theta0, P0.y)
   P1 = bz.Point(x1, y1)

   x2 = bz.x2(P0.x, PF.x, cfg.instance.bezier_parameter2)
   y2 = bz.y2(x2, PF.x, impact_angle, PF.y)
   P2 = bz.Point(x2, y2)

   path_angle_constraints = bz.BoundaryConstraints(flight_path_angle=theta0, impact_angle=impact_angle)

   print("\n" + "=" * 75)
   print(f"SIMULATION INPUT DIAGNOSTICS")
   print("=" * 75)

   print("\n--- Simulation Configuration ---")
   print(f"Initial flight-path angle: {cfg.instance.initial_flight_path_angle:.12f} deg")
   print(f"Requested impact angle:    {impact_angle_deg_:.12f} deg")
   print(f"Integration start time:    {cfg.instance.start_time:.12f} s")
   print(f"Integration final time:    {cfg.instance.end_time:.12f} s")
   print(f"Number of time points:     {cfg.instance.num_time_points}")

   print("\n--- Initial Conditions ---")
   print(f"Initial velocity:          {cfg.instance.initial_speed}")
   print(f"Initial speed:             {np.linalg.norm(cfg.instance.initial_speed):.12f} m/s")
   print(f"Initial mass:              {cfg.instance.initial_mass:.12f} kg")

   print("\n--- Bézier Parameters ---")
   print(f"Control parameter 1:       {cfg.instance.bezier_parameter1:.12f}")
   print(f"Control parameter 2:       {cfg.instance.bezier_parameter2:.12f}")

   print("\n--- Bézier Control Points ---")
   print(f"P0: ({P0.x:.12f}, {P0.y:.12f})")
   print(f"P1: ({P1.x:.12f}, {P1.y:.12f})")
   print(f"P2: ({P2.x:.12f}, {P2.y:.12f})")
   print(f"PF: ({PF.x:.12f}, {PF.y:.12f})")

   print("\n--- Boundary Constraints ---")
   print(f"Initial flight-path angle: {np.rad2deg(path_angle_constraints.flight_path_angle):.12f} deg")
   print(f"Terminal impact angle:     {np.rad2deg(path_angle_constraints.impact_angle):.12f} deg")
   print(f"End-game mode:             True")

   print("\n--- Aerodynamic Parameters ---")
   print(f"Lift coefficient 1:        {cfg.instance.lift_coeff1:.12f}")
   print(f"Lift coefficient 2:        {cfg.instance.lift_coeff2:.12f}")
   print(f"Reference area:            {cfg.instance.reference_area:.12f} m^2")
   print(f"Maximum thrust:            {cfg.instance.max_thrust:.12f} N")

   print("\n--- Physical Constants ---")
   print(f"Surface gravity:           {const.GRAV_SURF:.12f} m/s^2")

   print("=" * 75 + "\n")

   x, y, speed, mass, time, flight_path_angle, angle_of_attack = solvesystem(
      cfg.instance.start_time,
      cfg.instance.end_time,
      cfg.instance.num_time_points,
      cfg.instance.initial_speed,
      cfg.instance.initial_mass,
      P0,
      P1,
      P2,
      PF,
      path_angle_constraints,
      isEndGame_=True
   )

   if len(time) == 0:
      raise RuntimeError(
         "The integrator returned no trajectory samples. "
         "Check the initial Bézier control points and integration limits."
      )

   density = frc.mass_density(y)
   lift_coefficient = (cfg.instance.lift_coeff1 * angle_of_attack+ cfg.instance.lift_coeff2 * angle_of_attack**2)
   lift = (0.5 * cfg.instance.reference_area * density * speed**2 * lift_coefficient)
   normal_load_factor = (cfg.instance.max_thrust * np.sin(angle_of_attack) + lift) / (mass * const.GRAV_SURF)

   return {
      "time": time,
      "x": x,
      "y": y,
      "speed": speed,
      "mass": mass,
      "flight_path_angle": flight_path_angle,
      "angle_of_attack": angle_of_attack,
      "normal_load_factor": normal_load_factor,
   }

###############################################################################
def plot_results(results_by_angle):
   """Plot four impact-angle simulations in two side-by-side figure windows.

   Keyword arguments:
      results_by_angle: Dictionary mapping impact angles in degrees to
         simulation result dictionaries.

   Returns:
      Tuple containing the two Matplotlib figure objects.
   """
   colors = {
      -50: "black",
      -60: "red",
      -70: "green",
      -80: "blue",
   }

   # Window 1: altitude, speed, and trajectory.
   fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5))

   # Window 2: flight-path angle, angle of attack, and normal load factor.
   fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))

   for impact_angle_deg_, results in results_by_angle.items():
      color = colors[impact_angle_deg_]
      time = results["time"]
      x = results["x"]
      y = results["y"]
      speed = results["speed"]
      theta = results["flight_path_angle"]
      alpha = results["angle_of_attack"]
      normal_load_factor = results["normal_load_factor"]
      label = f"{impact_angle_deg_} deg"

      axes1[0].plot(time, y / 1000.0, color=color, linewidth=1.8, label=label)
      axes1[1].plot(time, speed, color=color, linewidth=1.8, label=label)
      axes1[2].plot(x / 1000.0, y / 1000.0,color=color, linewidth=1.8, label=label)

      axes2[0].plot(time, np.rad2deg(theta),color=color, linewidth=1.8, label=label)
      axes2[1].plot(time, np.rad2deg(alpha),color=color, linewidth=1.8, label=label)
      axes2[2].plot(time, normal_load_factor,color=color, linewidth=1.8, label=label)

   axes1[0].set_title("Altitude versus time")
   axes1[0].set_xlabel("Time (s)")
   axes1[0].set_ylabel("Altitude (km)")

   axes1[1].set_title("Speed versus time")
   axes1[1].set_xlabel("Time (s)")
   axes1[1].set_ylabel("Speed (m/s)")

   axes1[2].set_title("Altitude versus horizontal displacement")
   axes1[2].set_xlabel("Horizontal displacement (km)")
   axes1[2].set_ylabel("Altitude (km)")

   axes2[0].set_title("Flight-path angle versus time")
   axes2[0].set_xlabel("Time (s)")
   axes2[0].set_ylabel("Flight-path angle (deg)")

   axes2[1].set_title("Angle of attack versus time")
   axes2[1].set_xlabel("Time (s)")
   axes2[1].set_ylabel("Angle of attack (deg)")

   axes2[2].set_title("Normal load factor versus time")
   axes2[2].set_xlabel("Time (s)")
   axes2[2].set_ylabel("Normal load factor (g)")

   for ax in (*axes1, *axes2):
      ax.grid(True, alpha=0.35)
      ax.legend()

   fig1.tight_layout()
   fig2.tight_layout()

   return fig1, fig2

###############################################################################
def main():
   """Run four impact-angle cases, report terminal conditions, and plot them.
   """
   impact_angles = (-50, -60, -70, -80)
   results_by_angle = {}

   for impact_angle_deg_ in impact_angles:
      print(f"Running simulation for {impact_angle_deg_} deg impact angle...")
      results = run_simulation(impact_angle_deg_)
      results_by_angle[impact_angle_deg_] = results

      print(f"  Integration samples: {len(results['time'])}")
      print(f"  Elapsed time:        {results['time'][-1]:.3f} s")
      print(f"  Final downrange:     {results['x'][-1]:.3f} m")
      print(f"  Final altitude:      {results['y'][-1]:.3f} m")
      print(f"  Final speed:         {results['speed'][-1]:.3f} m/s")
      print(f"  Final mass:          {results['mass'][-1]:.3f} kg")

   plot_results(results_by_angle)
   plt.show()

###############################################################################
if __name__ == "__main__":
   main()