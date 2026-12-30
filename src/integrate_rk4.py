#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: integrate_rk4.py
Date: 2024-08-12
Version: 1.0
Description: This script contains a 4th order Runge Kutta integration of equations of motion
"""

# Import statements
import numpy as np
import scipy.optimize as opt

import src.forces as frc
import src.constants as const
import src.simulation_config as cfg

import src.bezier as bz

###############################################################################
def integrate_rk4_motion(x_, y_, v_, theta_, m_, alpha_, t_, dt_):
   """
   Standard 4th order Runge Kutta integration for a system of 1st order equations

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      x-position
   y_ : scalar(dtype=float, ndim=0)
      y-position
   v_ : scalar(dtype=float, ndim=0)
      Speed
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Mass
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack
   t_ : scalar(dtype=float, ndim=0)
      Time point at which integration is being performed
   dt_ : scalar(dtype=float, ndim=0)
      Small increment of time integrated forward

   Returns
   -------
   x_ : scalar(dtype=float, ndim=0)
      x-position
   y_ : scalar(dtype=float, ndim=0)
      y-position
   v_ : scalar(dtype=float, ndim=0)
      Speed
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Mass
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack
   t_ : scalar(dtype=float, ndim=0)
      Time point at which integration is being performed
      xs, ys, vs, thetas, ms, ts

   Other Parameters
   ----------------
   None

   Raises
   ------
   None

   Notes
   -----
   .. math:: ...

   References
   ----------
   N/A
   """

   k1mdot = frc.dm_dt(x_, y_, v_, theta_, m_, alpha_)
   k1ydot = frc.dy_dt(x_, y_, v_, theta_, m_, alpha_)
   k1xdot = frc.dx_dt(x_, y_, v_, theta_, m_, alpha_)
   k1vdot = frc.dv_dt(x_, y_, v_, theta_, m_, alpha_)
   k1tdot = frc.dtheta_dt(x_, y_, v_, theta_, m_, alpha_)

   k2mdot = frc.dm_dt(x_ + 0.5 * dt_ * k1xdot, y_ + 0.5 * dt_ * k1ydot, v_ + 0.5 * dt_ * k1vdot, theta_ + 0.5 * dt_ * k1tdot, m_ + 0.5 * dt_ * k1mdot, alpha_)
   k2ydot = frc.dy_dt(x_ + 0.5 * dt_ * k1xdot, y_ + 0.5 * dt_ * k1ydot, v_ + 0.5 * dt_ * k1vdot, theta_ + 0.5 * dt_ * k1tdot, m_ + 0.5 * dt_ * k1mdot, alpha_)
   k2xdot = frc.dx_dt(x_ + 0.5 * dt_ * k1xdot, y_ + 0.5 * dt_ * k1ydot, v_ + 0.5 * dt_ * k1vdot, theta_ + 0.5 * dt_ * k1tdot, m_ + 0.5 * dt_ * k1mdot, alpha_)
   k2vdot = frc.dv_dt(x_ + 0.5 * dt_ * k1xdot, y_ + 0.5 * dt_ * k1ydot, v_ + 0.5 * dt_ * k1vdot, theta_ + 0.5 * dt_ * k1tdot, m_ + 0.5 * dt_ * k1mdot, alpha_)
   k2tdot = frc.dtheta_dt(x_ + 0.5 * dt_ * k1xdot, y_ + 0.5 * dt_ * k1ydot, v_ + 0.5 * dt_ * k1vdot, theta_ + 0.5 * dt_ * k1tdot, m_ + 0.5 * dt_ * k1mdot, alpha_)

   k3mdot = frc.dm_dt(x_ + 0.5 * dt_ * k2xdot, y_ + 0.5 * dt_ * k2ydot, v_ + 0.5 * dt_ * k2vdot, theta_ + 0.5 * dt_ * k2tdot, m_ + 0.5 * dt_ * k2mdot, alpha_)
   k3ydot = frc.dy_dt(x_ + 0.5 * dt_ * k2xdot, y_ + 0.5 * dt_ * k2ydot, v_ + 0.5 * dt_ * k2vdot, theta_ + 0.5 * dt_ * k2tdot, m_ + 0.5 * dt_ * k2mdot, alpha_)
   k3xdot = frc.dx_dt(x_ + 0.5 * dt_ * k2xdot, y_ + 0.5 * dt_ * k2ydot, v_ + 0.5 * dt_ * k2vdot, theta_ + 0.5 * dt_ * k2tdot, m_ + 0.5 * dt_ * k2mdot, alpha_)
   k3vdot = frc.dv_dt(x_ + 0.5 * dt_ * k2xdot, y_ + 0.5 * dt_ * k2ydot, v_ + 0.5 * dt_ * k2vdot, theta_ + 0.5 * dt_ * k2tdot, m_ + 0.5 * dt_ * k2mdot, alpha_)
   k3tdot = frc.dtheta_dt(x_ + 0.5 * dt_ * k2xdot, y_ + 0.5 * dt_ * k2ydot, v_ + 0.5 * dt_ * k2vdot, theta_ + 0.5 * dt_ * k2tdot, m_ + 0.5 * dt_ * k2mdot, alpha_)

   k4mdot = frc.dm_dt(x_ + dt_ * k3xdot, y_ + dt_ * k3ydot, v_ + dt_ * k3vdot, theta_ + dt_ * k3tdot, m_ + dt_ * k3mdot, alpha_)
   k4ydot = frc.dy_dt(x_ + dt_ * k3xdot, y_ + dt_ * k3ydot, v_ + dt_ * k3vdot, theta_ + dt_ * k3tdot, m_ + dt_ * k3mdot, alpha_)
   k4xdot = frc.dx_dt(x_ + dt_ * k3xdot, y_ + dt_ * k3ydot, v_ + dt_ * k3vdot, theta_ + dt_ * k3tdot, m_ + dt_ * k3mdot, alpha_)
   k4vdot = frc.dv_dt(x_ + dt_ * k3xdot, y_ + dt_ * k3ydot, v_ + dt_ * k3vdot, theta_ + dt_ * k3tdot, m_ + dt_ * k3mdot, alpha_)
   k4tdot = frc.dtheta_dt(x_ + dt_ * k3xdot, y_ + dt_ * k3ydot, v_ + dt_ * k3vdot, theta_ + dt_ * k3tdot, m_ + dt_ * k3mdot, alpha_)

   ms = m_ + dt_ * (k1mdot + 2.0 * k2mdot + 2.0 * k3mdot + k4mdot) / 6.0
   ys = y_ + dt_ * (k1ydot + 2.0 * k2ydot + 2.0 * k3ydot + k4ydot) / 6.0
   xs = x_ + dt_ * (k1xdot + 2.0 * k2xdot + 2.0 * k3xdot + k4xdot) / 6.0
   thetas = theta_ + dt_ * (k1tdot + 2.0 * k2tdot + 2.0 * k3tdot + k4tdot) / 6.0
   vs = v_ + dt_ * (k1vdot + 2.0 * k2vdot + 2.0 * k3vdot + k4vdot) / 6.0
   ts = t_ + dt_

   return xs, ys, vs, ms, ts, thetas

###############################################################################
def solvesystem(to_, tf_, Ntimepoints_, v0_, m0_, P0_, P1_, P2_, PF_, path_angle_constraints_, isEndGame_ = True):
   """
   Standard 4th order Runge Kutta integration for a system of 1st order equations

   Parameters
   ----------
   to_ : scalar(dtype=float, ndim=0)
      Initial integration time
   tf_ : scalar(dtype=float, ndim=0)
      Final integration time (if not killed by hitting ground or diverging)
   Ntimepoints_ : scalar(dtype=int, ndim=0)
      # of integration steps (used to create dt)
   v0_ : scalar(dtype=float, ndim=0)
      Initial speed
   m0_ : scalar(dtype=float, ndim=0)
      Initial mass
   P0_ : dataclass()
      1st Bezier anchor point (x,y) where maneuvering begins
   P1_ : dataclass()
      2nd Bezier anchor point (x,y)
   P2_ : dataclass()
      3rd Bezier anchor point (x,y)
   PF_ : dataclass()
      4th Bezier anchor point (x,y) where impact is
   path_angle_constraints_ : dataclass()
      Point (initial flight angle, final flight/impact angle) at PF
   isEndGame_
      Boolean used to determine whether or not its maneuvering yet based on xc < x < P0_.x

   Returns
   -------
   x_ : scalar(dtype=float, ndim=0)
      x-position
   y_ : scalar(dtype=float, ndim=0)
      y-position
   v_ : scalar(dtype=float, ndim=0)
      Speed
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Mass
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack
   t_ : scalar(dtype=float, ndim=0)
      Time point at which integration is being performed
      xs, ys, vs, thetas, ms, ts

   Other Parameters
   ----------------
   None

   Raises
   ------
   None

   Notes
   -----
   .. math:: ...

   References
   ----------
   N/A
   """

   t = np.nan * np.zeros(Ntimepoints_)
   x = np.nan * np.zeros(Ntimepoints_)
   y = np.nan * np.zeros(Ntimepoints_)
   v = np.nan * np.zeros(Ntimepoints_)
   m = np.nan * np.zeros(Ntimepoints_)
   flight_path_angle = np.nan * np.zeros(Ntimepoints_)
   angle_of_attack = np.nan * np.zeros(Ntimepoints_)

   dt = (tf_ - to_) / Ntimepoints_

   t[0] = to_
   x[0] = cfg.instance.initial_x  # P0_.x
   y[0] = P0_.y
   v[0] = v0_
   m[0] = m0_
   flight_path_angle[0] = path_angle_constraints_.flight_path_angle
   angle_of_attack[0] = frc.compute_angle_of_attack(x[0], y[0], v[0], m[0], P1_, P2_, PF_, flight_path_angle[0], 0.0, False)

   for i in range(0, Ntimepoints_ - 1):

      x[i+1], y[i+1], v[i+1], m[i+1], t[i+1], flight_path_angle[i+1] = integrate_rk4_motion(x[i], y[i], v[i], flight_path_angle[i], m[i], angle_of_attack[i], t[i], dt)

      if y[i+1] < 0.0 or y[i+1] > 2.0 * P2_.y:  # Check if integration needs to be terminated
         print('Hit the ground or diverging solution: y[i+1] = ', y[i+1], '  y[i] = ', y[i])
         t = t[:i]
         x = x[:i]
         y = y[:i]
         v = v[:i]
         m = m[:i]
         flight_path_angle = flight_path_angle[:i]
         angle_of_attack = angle_of_attack[:i]
         break
      else:
         x1 = bz.x1(x[i+1], cfg.instance.final_x, cfg.instance.bezier_parameter1)
         y1 = bz.y1(x[i+1], x1, flight_path_angle[i+1], y[i+1])
         P1 = bz.Point(x1, y1)

         x2 = bz.x2(x[i+1], cfg.instance.final_x, cfg.instance.bezier_parameter2)
         y2 = bz.y2(x2, cfg.instance.final_x, path_angle_constraints_.impact_angle, cfg.instance.final_y)
         P2 = bz.Point(x2, y2)

         isEndGame = isEndGame_
         if x[i+1] < P0_.x:
            isEndGame = False

         angle_of_attack[i+1] = frc.compute_angle_of_attack(x[i+1], y[i+1], v[i+1], m[i+1], P1, P2, PF_, flight_path_angle[i+1], angle_of_attack[i], isEndGame)

   return x, y, v, m, t, flight_path_angle, angle_of_attack