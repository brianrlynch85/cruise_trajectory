#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: physics_constants.py
Date: 2024-08-12
Version: 1.0
Description: This script contains physics constants
"""

import numpy as np

#
DEG_TO_RAD = np.pi / 180.0  # Convert degrees to radians
RAD_TO_DEG = 1.0 / DEG_TO_RAD  # Convert radians to degrees

GRAV_SURF = 9.81  # Gravitational acceleration at Earth's surface [m s^-2]

rho0 = 1.225  # Standard atmosphere reference density [kg m^-3]
H0 = 1.0e3 / 0.14  # Standard atmosphere reference height [m]