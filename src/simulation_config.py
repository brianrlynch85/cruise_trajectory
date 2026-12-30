
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: simulation_config.py
Date: 2026-12-29
Version: 1.0
Description: Store simulation initial conditions and model parameters.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SimulationConfig:
   """Store simulation conditions, vehicle data, and numerical settings."""

   # Selected terminal impact angle.
   impact_angle: float = -60.0

   # Table I: Missile physical parameters.
   reference_area: float = 0.3376
   drag_coeff1: float = -1.9431
   drag_coeff2: float = -0.1499
   drag_coeff3: float = 0.2359
   lift_coeff1: float = 21.9
   lift_coeff2: float = 0.0
   max_thrust: float = 5000.0
   initial_mass: float = 1005.0
   mass_loss_rate: float = 8.0

   # Table II: Initial and terminal conditions.
   initial_x: float = 0.0
   initial_y: float = 50.0
   initial_speed: float = 300.0
   initial_flight_path_angle: float = 0.0

   final_x: float = 10000.0
   final_y: float = 0.0

   # Table III: Bézier parameters indexed by impact angle.
   bezier_parameters_lookup_table: Dict[float, Tuple[float, float]] = field(
      default_factory=lambda: {
         -50.0: (0.4360, 0.7772),
         -60.0: (0.4351, 0.7732),
         -70.0: (0.4438, 0.7811),
         -80.0: (0.4898, 0.8618),
      }
   )

   # Numerical integration settings.
   start_time: float = 0.0
   end_time: float = 50.0
   num_time_points: int = 5000

   def __post_init__(self):
      """Validate the initial configuration."""
      self.impact_angle = float(self.impact_angle)
      self.validate()

   def validate(self):
      """Validate simulation parameters."""

      if self.impact_angle not in self.bezier_parameters_lookup_table:
         raise ValueError(
            f"Unsupported impact angle: {self.impact_angle}. "
            f"Available angles: {tuple(self.bezier_parameters_lookup_table)}"
         )

      if self.final_x <= self.initial_x:
         raise ValueError("final_x must be greater than initial_x.")

      if self.initial_mass <= 0.0:
         raise ValueError("initial_mass must be positive.")

      if self.num_time_points < 2:
         raise ValueError("num_time_points must be at least 2.")

      if self.end_time <= self.start_time:
         raise ValueError("end_time must be greater than start_time.")

   def select_impact_angle(self, impact_angle_deg_):
      """Select and validate the terminal impact angle.

      Keyword arguments:
         impact_angle_deg_: Desired impact angle in degrees.

      Returns:
         Tuple containing the two Bézier parameters.
      """
      impact_angle_deg_ = float(impact_angle_deg_)

      if impact_angle_deg_ not in self.bezier_parameters_lookup_table:
         raise ValueError(
            f"Unsupported impact angle: {impact_angle_deg_}. "
            f"Available angles: {tuple(self.bezier_parameters_lookup_table)}"
         )

      self.impact_angle = impact_angle_deg_

      return (
         self.bezier_parameter1,
         self.bezier_parameter2
      )

   @property
   def bezier_parameter1(self) -> float:
      """Return the first Bézier parameter."""
      return self.bezier_parameters_lookup_table[self.impact_angle][0]

   @property
   def bezier_parameter2(self) -> float:
      """Return the second Bézier parameter."""
      return self.bezier_parameters_lookup_table[self.impact_angle][1]

   @property
   def time_step(self) -> float:
      """Return the integration time step."""
      return (
         self.end_time - self.start_time
      ) / self.num_time_points


# Create the process-wide singleton.
instance = SimulationConfig()