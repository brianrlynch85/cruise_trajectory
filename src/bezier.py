#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Compute trajectory Bezier parameters.
"""

import numpy as np
from dataclasses import dataclass

###############################################################################
@dataclass(slots=True)
class Point:
   x: float
   y: float

###############################################################################
@dataclass(slots=True)
class BezierParameters:
   bezier_parameter1: float
   bezier_parameter2: float

###############################################################################
@dataclass(slots=True)
class BoundaryConstraints:
   flight_path_angle: float
   impact_angle: float

###############################################################################
def bezier_parameter1(x0_, x1_, xf_):
   """
   Compute the 1st Bezier parameter.

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      X-position of 1st point along bezier curve
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd point along bezier curve
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th point along bezier curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      1st Bezier parameter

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
   Eqn. 12a
   """
   return (x1_ - x0_) / (xf_ - x0_)

###############################################################################
def bezier_parameter2(x0_, x2_, xf_):
   """
   Compute the 2nd Bezier parameter.

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      X-position of 1st point along bezier curve
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd point along bezier curve
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th point along bezier curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      2nd Bezier parameter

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
   Eqn. 12b
   """
   return (x2_ - x0_) / (xf_ - x0_)

###############################################################################
def flight_path_angle_estimate(x0_, x1_, y0_, y1_):
   """
   Estimate the initial flight path angle.

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      X-position of 1st point along bezier curve
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd point along bezier curve
   y0_ : scalar(dtype=float, ndim=0)
      Y-position of 1st point along bezier curve
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd point along bezier curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Flight path angle in degrees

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
   Eqn. 13a
   """
   return np.atan2((y1_ - y0_), (x1_ - x0_))

###############################################################################
def impact_angle_estimate(x2_, xf_, y2_, yf_):
   """
   Estimate the flight path angle at final position.

   Parameters
   ----------
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd point along bezier curve
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th point along bezier curve
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd point along bezier curve
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th point along bezier curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Flight path angle at final position in degrees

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
   Eqn. 12d
   """
   return np.atan2((yf_ - y2_), (xf_ - x2_))

###############################################################################
def flight_path_angle(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the instantaneous flight path angle

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Flight path angle in degrees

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
   Eqn. 18
   """
   return np.atan2(
      dy_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_),
      dx_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
   )

###############################################################################
def x1(x0_, xf_, bezier_parameter1_):
   """
   Compute the X-position of 2nd Bezier curve anchor point

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      Scalar input parameter
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   bezier_parameter1_ : scalar(dtype=float, ndim=0)
      1st Bezier parameter

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point of Bezier curve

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
   Eqn. 14a
   """
   return bezier_parameter1_ * (xf_ - x0_) + x0_

###############################################################################
def x2(x0_, xf_, bezier_parameter2_):
   """
   Compute the X-position of 3rd Bezier curve anchor point

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      Scalar input parameter
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   bezier_parameter2_ : scalar(dtype=float, ndim=0)
      2nd Bezier parameter

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point of Bezier curve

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
   Eqn. 14c
   """
   return bezier_parameter2_ * (xf_ - x0_) + x0_

###############################################################################
def y1(x0_, x1_, theta_, y0_):
   """
   Compute the Y-position of 2nd Bezier curve anchor point

   Parameters
   ----------
   x0_ : scalar(dtype=float, ndim=0)
      Scalar input parameter
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   theta_ : scalar(dtype=float, ndim=0)
      Flight path angle at x0_
   y0_ : scalar(dtype=float, ndim=0)
      Scalar input parameter

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point of Bezier curve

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
   Eqn. 14b
   """
   return np.tan(theta_) * (x1_ - x0_) + y0_

###############################################################################
def y2(x2_, xf_, impact_angle_, yf_):
   """
   Compute the Y-position of 3rd Bezier curve anchor point

   Parameters
   ----------
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   impact_angle_ : scalar(dtype=float, ndim=0)
      Impact angle at xf_
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point of Bezier curve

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
   Eqn. 14d
   """
   return -np.tan(impact_angle_) * (xf_ - x2_) + yf_

###############################################################################
def xb(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the X-position of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      X-position of Bezier curve as function of current e_ value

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
   Eqn. 11a
   """
   return ((1.0 - e_)**3 * x_
           + 3.0 * e_ * (1.0 - e_)**2 * x1_
           + 3.0 * e_**2 * (1.0 - e_) * x2_
           + e_**3 * xf_)

###############################################################################
def yb(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the Y-position of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      Y-position of Bezier curve as function of current e_ value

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
   Eqn. 11b
   """
   return ((1.0 - e_)**3 * y_
           + 3.0 * e_ * (1.0 - e_)**2 * y1_
           + 3.0 * e_**2 * (1.0 - e_) * y2_
           + e_**3 * yf_)

###############################################################################
def dx_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the dx/de of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      dx/de function of current e_ value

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
   Eqn. 21a
   """
   return (3.0 * (1.0 - e_)**2 * (x1_ - x_)
           + 6.0 * (1.0 - e_) * e_ * (x2_ - x1_)
           + 3.0 * e_**2 * (xf_ - x2_))

###############################################################################
def dy_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the dy/de of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      dy/de function of current e_ value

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
   Eqn. 21b
   """
   return (3.0 * (1.0 - e_)**2 * (y1_ - y_)
           + 6.0 * (1.0 - e_) * e_ * (y2_ - y1_)
           + 3.0 * e_**2 * (yf_ - y2_))

###############################################################################
def d2x_de2(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the d2x/de2 of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      d2x/de2 function of current e_ value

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
   Eqn. 21c
   """
   return (6.0 * (1.0 - e_) * (x2_ - 2.0 * x1_ + x_)
           + 6.0 * e_ * (xf_ - 2.0 * x2_ + x1_))

###############################################################################
def d2y_de2(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the d2y/de2 of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      d2y/de2 function of current e_ value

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
   Eqn. 21d
   """
   return (6.0 * (1.0 - e_) * (y2_ - 2.0 * y1_ + y_)
           + 6.0 * e_ * (yf_ - 2.0 * y2_ + y1_))

###############################################################################
def dy_dx(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the dy/dx of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      dy/dx function of current e_ value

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
   Eqn. 23
   """
   return (dy_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
           / dx_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_))

###############################################################################
def d2y_dx2(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_):
   """
   Compute the d2y/dx2 of Bezier curve given input parameter e_

   Parameters
   ----------
   x_ : scalar(dtype=float, ndim=0)
      X-position of 1st anchor point
   y_ : scalar(dtype=float, ndim=0)
      Y-position of 1st anchor point
   x1_ : scalar(dtype=float, ndim=0)
      X-position of 2nd anchor point
   y1_ : scalar(dtype=float, ndim=0)
      Y-position of 2nd anchor point
   x2_ : scalar(dtype=float, ndim=0)
      X-position of 3rd anchor point
   y2_ : scalar(dtype=float, ndim=0)
      Y-position of 3rd anchor point
   xf_ : scalar(dtype=float, ndim=0)
      X-position of 4th anchor point
   yf_ : scalar(dtype=float, ndim=0)
      Y-position of 4th anchor point
   e_ : scalar(dtype=float, ndim=0)
      Bezier curve parameter that varies on [0,1] to trace out curve

   Returns
   -------
   : scalar(dtype=float, ndim=0)
      d2y/dx2 function of current e_ value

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
   Eqn. 24
   """
   dx_ = dx_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
   dy_ = dy_de(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
   d2x_ = d2x_de2(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
   d2y_ = d2y_de2(x_, y_, x1_, y1_, x2_, y2_, xf_, yf_, e_)
   return (d2y_ * dx_ - d2x_ * dy_) / dx_**3