#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: forces.py
Date: 2024-08-12
Version: 1.0
Description: This script contains forces for predicting motion in a non-inertial reference frame.
"""

# Import statements
import numpy as np
import scipy.optimize as opt

import src.constants as const
import src.simulation_config as cfg

import src.bezier as bz

###############################################################################
def mass_density(y_):
   """
   Compute atmospheric mass density as function of height

   Parameters
   ----------
   y_ : scalar(dtype=float, ndim=0)
      Height

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Atmospheric mass density in kg/m^3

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
   Exponential atmosphere
   """
   return const.rho0 * np.exp(-y_ / const.H0)

###############################################################################
def dm_dt(x_, y_, v_, theta_, m_, alpha_):
   """
   Compute mass loss rate

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   y_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   v_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   theta_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   m_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   alpha_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Mass loss rate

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
   Eqn. 1e
   """
   return -cfg.instance.mass_loss_rate

###############################################################################
def dy_dt(x_, y_, v_, theta_, m_, alpha_):
   """
   Compute y-component of the velocity

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   y_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   v_ : scalar(dtype=float, ndim=0)
      Current speed
   theta_ : scalar(dtype=float, ndim=0)
      Current flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   alpha_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      y-component of velocity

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
   Eqn. 1d
   """
   return v_ * np.sin(theta_)


###############################################################################
def dx_dt(x_, y_, v_, theta_, m_, alpha_):
   """
   Compute x-component of the velocity

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   y_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   v_ : scalar(dtype=float, ndim=0)
      Current speed
   theta_ : scalar(dtype=float, ndim=0)
      Current flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   alpha_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      x-component of velocity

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
   Eqn. 1c
   """
   return v_ * np.cos(theta_)

###############################################################################
def dtheta_dt(x_, y_, v_, theta_, m_, alpha_):
   """
   Compute time derivative of flight path angle

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   y_ : scalar(dtype=float, ndim=0)
      Height
   v_ : scalar(dtype=float, ndim=0)
      Speed
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Mass
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Time derivative of flight path angle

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
   Eqn. 1b
   """
   return (cfg.instance.max_thrust * np.sin(alpha_) + 0.5 * cfg.instance.reference_area * mass_density(y_) * v_**2 * (cfg.instance.lift_coeff1 * alpha_ + cfg.instance.lift_coeff2 * alpha_**2) - m_ * const.GRAV_SURF * np.cos(theta_)) / (m_ * v_)

###############################################################################
def dv_dt(x_, y_, v_, theta_, m_, alpha_):
   """
   Compute acceleration

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      Unused but present for consistent function signatures
   y_ : scalar(dtype=float, ndim=0)
      Height
   v_ : scalar(dtype=float, ndim=0)
      Speed
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   m_ : scalar(dtype=float, ndim=0)
      Mass
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Acceleration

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
   Eqn. 1a
   """
   return (cfg.instance.max_thrust * np.cos(alpha_) - 0.5 * cfg.instance.reference_area * mass_density(y_) * v_**2 * (cfg.instance.drag_coeff1 * alpha_**2 + cfg.instance.drag_coeff2 * alpha_)) / m_ - const.GRAV_SURF * np.sin(theta_)

###############################################################################
def nonlinear_angle_of_attack(alpha_, y_, v_, ay_, m_):
   """
   Transcendental equation which must be solved to find angle of attack

   Parameters
   ----------
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack
   y_ : scalar(dtype=float, ndim=0)
      Height
   v_ : scalar(dtype=float, ndim=0)
      Speed
   ay_ : scalar(dtype=float, ndim=0)
      Normal acceleration
   m_ : scalar(dtype=float, ndim=0)
      Mass

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Transcendental equation value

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
   Eqn. 2b
   """
   return ay_ - (cfg.instance.max_thrust * np.sin(alpha_) + 0.5 * cfg.instance.reference_area * mass_density(y_) * v_**2 * (cfg.instance.lift_coeff1 * alpha_ + cfg.instance.lift_coeff2 * alpha_**2)) / m_

###############################################################################
def compute_angle_of_attack(x_, y_, v_, m_, P1_, P2_, PF_, theta_, alpha_, isEndGame_ = True):
   """
   Perform nonlinear least squares to find angle of attack

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position
   y_ : scalar(dtype=float, ndim=0)
      Y-position
   v_ : scalar(dtype=float, ndim=0)
      Speed
   m_ : scalar(dtype=float, ndim=0)
      Mass
   P1_ : scalar(dtype=float, ndim=0)
      1st Bezier anchor point
   P2_ : scalar(dtype=float, ndim=0)
      2nd Bezier anchor point
   P3_ : scalar(dtype=float, ndim=0)
      3rd Bezier anchor point
   P4_ : scalar(dtype=float, ndim=0)
      4th Bezier anchor point
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle
   alpha_ : scalar(dtype=float, ndim=0)
      Angle of attack

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Angle of attack which solves transcendental function f(alpha_,...) = 0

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
   Eqn. 2b
   """
   if (True == isEndGame_):
      ay_ = bz.d2y_dx2(x_, y_, P1_.x, P1_.y, P2_.x, P2_.y, PF_.x, PF_.y, 0.0) * v_**2 * np.cos(theta_)**3 + const.GRAV_SURF * np.cos(theta_)
   else:
      ay_ = const.GRAV_SURF * np.cos(theta_)  # Trick from opening equation to balance thrust and lift with gravity

   soln = opt.least_squares(nonlinear_angle_of_attack, alpha_, args=(y_, v_, ay_, m_))

   return soln.x[0]