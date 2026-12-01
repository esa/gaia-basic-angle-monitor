#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""
Gaia DR4 BamObservation processing.

This module provides classes and methods to read and process Gaia Archive bam_observation data, namely:
  - Cosmic rays filtering: sigma clipping to a running median.
  - Forward model: fringe fit for the interference of two perfect Gaussian beams.
  - Cross-correlation: fringe fit using cross-correlation to a given reference interference pattern.
  - Cramér-Rao centroid error maximum likelihood lower bound: to estimate basic angle variations precision.

This is a companion to paper: Gaia Data Release 4: monitoring the Basic Angle
by A. Mora et al. to be published in Astronomy and Astrophysics.
"""

# Imports
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import math
from multiprocessing import Pool, cpu_count
from pathlib import PurePath
from typing import Iterable

from astropy.io import fits
from astropy.table import Table
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import roots_legendre


# Constants

class Fov(Enum):
    """Telescope"""
    FOV1 = 0
    """FoV1 = P = Preceding"""
    FOV2 = 1
    """FoV2 = F = Following"""

X_AL_SAMPLES = 1000
"""x-axis (AL) number of samples per BAM pattern."""

Y_AC_SAMPLES = 80
"""y-axis (AC) number of samples per BAM pattern."""

X_AL_SIZE = 10e-6
""""""

Y_AC_SIZE = 120e-6
"""y-axis (AC) sample size (m)."""

Y_AC_AL_SIZE_RATIO = Y_AC_SIZE / X_AL_SIZE
"""Ratio of y-axis (AC) over x-axis (AL) sample size"""

X_AL_SIZE_SKY = 58.933     # mas
"""x-axis (AL) nominal sample size projected on the sky (mas)."""

Y_REF_FRINGE_SAMPLE = 40 # y-axis (AC) location of a point located in reference fringe (sample).
TDI_PERIOD = 0.982800e-3
""" TDI period (s)."""

READ_OUT_NOISE = 8.366
""" CCD gaussian read-out noise (e-). AF 1,1 nominal value Çused."""

GAIN = 0.2566
""" CCD gain (ADU/e-). SM/AF nominal value used."""

BIAS = 2576.0
""" CCD bias (ADU). Scalar for BAM nominal, array for BAM redundant (commissioning and EoL tests)."""

BACKGROUND = {
    Fov.FOV1: np.array([ # Background introduced by TDI read-out for each AC sample (e-). FoV1 = P = Preceding = 0
    	 646.9,  693.7,  744.3,  798.9,  857.4,  919.7,  989.9, 1040.5, 1095.1, 1145.8,
    	1184.7, 1219.8, 1251.0, 1262.7, 1270.5, 1282.2, 1301.6, 1332.8, 1371.8, 1399.1,
    	1441.9, 1492.6, 1543.3, 1605.6, 1656.3, 1722.5, 1781.0, 1835.5, 1878.4, 1913.5,
    	1933.0, 1952.5, 1956.4, 1971.9, 1960.2, 1944.7, 1917.4, 1894.0, 1886.2, 1882.3,
    	1812.2, 1866.7, 1890.1, 1913.5, 1940.8, 1971.9, 2007.0, 2046.0, 2057.7, 2065.5,
    	2061.6, 2116.1, 1979.7, 1917.4, 1847.2, 1761.5, 1691.3, 1601.7, 1527.7, 1457.5,
    	1383.5, 1309.4, 1243.2, 1180.8, 1149.6, 1122.4, 1099.0, 1067.8, 1048.3, 1028.8,
    	1017.1, 1013.3,  986.0,  962.6,  923.6,  900.2,  857.4,  822.3,  791.1,  771.6,
    ]).reshape((-1, 1)),
    Fov.FOV2: np.array([ 
    	 966.5, 1036.6, 1118.5, 1215.9, 1305.5, 1403.0, 1496.5, 1516.0, 1660.2, 1745.9,
    	1831.6, 1897.9, 1964.1, 2014.8, 2061.6, 2120.0, 2162.9, 2205.8, 2252.5, 2279.8,
    	2318.8, 2353.9, 2392.8, 2427.9, 2466.9, 2513.6, 2548.7, 2591.6, 2642.2, 2681.2,
    	2724.1, 2759.2, 2813.7, 2852.7, 2876.1, 2911.1, 2942.3, 2973.5, 3008.6, 3032.0,
    	3074.8, 3109.9, 3141.1, 3152.8, 3156.7, 3152.8, 3129.4, 3094.3, 3055.3, 3028.1,
    	2973.5, 2926.7, 2860.5, 2774.7, 2669.5, 2572.1, 2463.0, 2361.7, 2256.4, 2147.3,
    	2030.4, 1925.2, 1823.9, 1722.5, 1625.1, 1539.4, 1457.5, 1375.7, 1293.8, 1219.8,
    	1141.9, 1067.8, 1009.4,  962.6,  911.9,  861.3,  818.4,  771.6,  724.9,  674.2,
    ]).reshape((-1, 1)),
}
"""
Background introduced by TDI read-out for each AC sample (e-). Index: field of view.
Background is different in the very early commissioning days and for BAM redundant.
"""

Y_AC_2D_INDICES, X_AL_2D_INDICES = np.mgrid[0:Y_AC_SAMPLES, 0:X_AL_SAMPLES]
"""x-AL and y-AC indices in 2D rearranged samples array."""

GAUSSIAN_QUADRATURE_DEGREE = 3
"""Pixel Gaussian integration order. Gauss-Legendre polynomial irradiance integration in AL and AC over a single pixel."""

GAUSSIAN_PIXEL_OFFSETS = (roots_legendre(GAUSSIAN_QUADRATURE_DEGREE)[0] + 1) / 2
"""Pixel Gaussian integration offsets with respect to centre (1D)."""

GAUSSIAN_PIXEL_WEIGHTS = roots_legendre(GAUSSIAN_QUADRATURE_DEGREE)[1] / roots_legendre(GAUSSIAN_QUADRATURE_DEGREE, True)[2]
"""Pixel Gaussian integration weights (1D)."""

GAUSSIAN_PIXEL_X_AL_OFFSETS_2D = np.broadcast_to(GAUSSIAN_PIXEL_OFFSETS, (GAUSSIAN_QUADRATURE_DEGREE, GAUSSIAN_QUADRATURE_DEGREE))
"""Pixel Gaussian x-AL integration offsets with respect to centre (2D)."""

GAUSSIAN_PIXEL_Y_AC_OFFSETS_2D = GAUSSIAN_PIXEL_X_AL_OFFSETS_2D.T
"""Pixel Gaussian y-AC integration offsets with respect to centre (2D)."""

GAUSSIAN_PIXEL_WEIGHTS_2D = GAUSSIAN_PIXEL_WEIGHTS.reshape((GAUSSIAN_QUADRATURE_DEGREE, 1)) \
                            @ GAUSSIAN_PIXEL_WEIGHTS.reshape((1, GAUSSIAN_QUADRATURE_DEGREE))
"""Pixel Gaussian integration weights (2D)."""

MEDIAN_RADIUS = 3
"""Number of preceding and following frames to use in a median calculation."""

ACQ_TIME_MAX_DIFFERENCE = 120000000000
"""Maximum time difference between valid preceding or following frames with respect to the reference one (ns)."""

MIN_FRAMES_FOR_MEDIAN = 3
"""Minimum number of frames needed for a valid median alculation."""

COSMICS_SIGMA_THRESHOLD = 4.5
"""Cosmic rays detection sigma-clipping threshold parameter."""

SATURATION = 190000
"""Nominal CCD saturation level (e-)."""

CHUNKSIZE_FORWARD_MODELING = 5
"""Chunk size for BAM fringes parallel forward modeling"""

PEAK_RADIUS = 8
"""Cross-correlation peak extraction radius (AL sample)."""

PEAK_X = range(-PEAK_RADIUS, PEAK_RADIUS + 1)
"""Cross-correlation peak offsets with respect to central sample (AL sample)"""

PERIOD_GUESS = 5.5
"""Cross-correlation harmonic function period (AL sample)."""

@dataclass
class BamVariablesForwardModeling:
    """
    BAM variables for a forward model fit. Used for initial guess and fit results.
    It stores all BAM forward model variables.
    """
    electrons_peak_1: float
    """Peak of first  gaussian component without considering interference (e-)."""
    electrons_peak_2: float
    """Peak of second gaussian component without considering interference (e-)."""
    waist: float
    """Beam waist of both gaussian components at focal plane (m)."""
    x_center_sample_1: float
    """x-axis (AL) location of first  gaussian component peak (sample)."""
    x_center_sample_2: float
    """x-axis (AL) location of second gaussian component peak (sample)."""
    y_center_sample_1: float
    """y-axis (AC) location of first  gaussian component peak (sample)."""
    y_center_sample_2: float
    """y-axis (AC) location of second gaussian component peak (sample)."""
    x_ref_fringe_sample: float
    """x-axis (AL) location of a point located in reference fringe at the window middle sample (sample)."""
    angle_ref_fringe: float
    """Angle of reference fringe with respect to the y-axis (degrees)."""
    fringe_period: float
    """2D fringe period. It is equal to the AL projected fringe period in case of zero inclination angle, and smaller otherwise (AL pix)."""
    sky: float
    """Uniform sky brightness (e-)."""

    def as_array(self) -> list[float]:
        """Return values as a list of floats."""
        return [self.electrons_peak_1, self.electrons_peak_2, self.waist,
                self.x_center_sample_1, self.x_center_sample_2, self.y_center_sample_1, self.y_center_sample_2,
                self.x_ref_fringe_sample, self.angle_ref_fringe, self.fringe_period, self.sky]


@dataclass
class BamVariablesCrossCorrelation:
    """
    BAM variables for a cross-correlation fit. Used for initial guess and fit results.
    It stores all cosine function fit variables. To be applied to a BAM cross-correlation peak.
    """
    offset: float
    """The A offset in the formula y = A + B cos (2 pi (x - x0) / L)."""
    amplitude: float
    """The B amplitude in the formula y = A + B cos (2 pi (x - x0) / L)."""
    center: float
    """The x0 center reference in the formula y = A + B cos (2 pi (x - x0) / L)."""
    period: float
    """The L period in the formula y = A + B cos (2 pi (x - x0) / L)."""

    def as_array(self) -> list[float]:
        """Return values as a list of floats."""
        return [self.offset, self.amplitude, self.center, self.period]

BAM_VARIABLES_GUESS_FORWARD_MODELING = pd.DataFrame.from_dict({
    'fov': [Fov.FOV1, Fov.FOV1, Fov.FOV1, Fov.FOV1,
            Fov.FOV2, Fov.FOV2, Fov.FOV2, Fov.FOV2,],
    'time_start': [18945698210620356, 27691200000000000, 28868500000000000, 67586400000000000,
                   18945698210620356, 27691200000000000, 28868500000000000, 31189598227939536 ],
    'bam_variables': [
        BamVariablesForwardModeling(
            electrons_peak_1 = 35835.35177967026,
            electrons_peak_2 = 22814.28593612971,
            waist = 0.0058566398190640625,
            x_center_sample_1 = 552.2279196419108,
            x_center_sample_2 = 351.13321381660717,
            y_center_sample_1 = 32.1655132272394,
            y_center_sample_2 = 45.241765490786655,
            x_ref_fringe_sample = 498.58570452458486,
            angle_ref_fringe = -0.1866442085729236,
            fringe_period = 5.485304465049323,
            sky = 892.4938856327891,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 23047.93600617735,
            electrons_peak_2 = 14295.56647934138,
            waist = 0.005885664335532569,
            x_center_sample_1 = 549.1011597646899,
            x_center_sample_2 = 358.41582795254436,
            y_center_sample_1 = 30.61637415824254,
            y_center_sample_2 = 45.14627067427593,
            x_ref_fringe_sample = 497.2314094910639,
            angle_ref_fringe = -0.18741781980858813,
            fringe_period = 5.485292361420661,
            sky = 142.04562958024357,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 38012.47808330669,
            electrons_peak_2 = 24655.799729617906,
            waist = 0.005425200826550078,
            x_center_sample_1 = 587.247693618488,
            x_center_sample_2 = 319.53739461241446,
            y_center_sample_1 = 14.081771001948738,
            y_center_sample_2 = 24.187607204041775,
            x_ref_fringe_sample = 495.7702783724648,
            angle_ref_fringe = -0.2059250026924599,
            fringe_period = 5.4860638652644305,
            sky = -983.5878148464266,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 30592.663612326265,
            electrons_peak_2 = 18755.067232805064,
            waist = 0.005864426312689715,
            x_center_sample_1 = 562.6965335358386,
            x_center_sample_2 = 361.5884721830618,
            y_center_sample_1 = 30.639466406113787,
            y_center_sample_2 = 44.51884099878861,
            x_ref_fringe_sample = 494.06951044474073,
            angle_ref_fringe = -0.18846568624524557,
            fringe_period = 5.485132166070315,
            sky = 494.5304868077633,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 84444.34589412612,
            electrons_peak_2 = 30234.66397122706,
            waist = 0.005994570180761331,
            x_center_sample_1 = 482.0846186463331,
            x_center_sample_2 = 475.44026625108893,
            y_center_sample_1 = 26.93462881051678,
            y_center_sample_2 = 26.656784674616496,
            x_ref_fringe_sample = 497.9472592621848,
            angle_ref_fringe = 0.02509632821980956,
            fringe_period = 5.497874013568966,
            sky = -1925.7116506429068,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 52847.264023183656,
            electrons_peak_2 = 20136.220906060433,
            waist = 0.006058007478081567,
            x_center_sample_1 = 483.5251552060872,
            x_center_sample_2 = 472.38971927612704,
            y_center_sample_1 = 25.987270091342275,
            y_center_sample_2 = 26.221269502747344,
            x_ref_fringe_sample = 495.9669232974627,
            angle_ref_fringe = 0.025996552922741525,
            fringe_period = 5.497892348651292,
            sky = -1517.1528147808442,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 87588.95137688033,
            electrons_peak_2 = 32279.848086500857,
            waist = 0.005950254247990251,
            x_center_sample_1 = 480.5087141757877,
            x_center_sample_2 = 462.8996329645374,
            y_center_sample_1 = 8.695832390052038,
            y_center_sample_2 = 9.281363345593588,
            x_ref_fringe_sample = 494.11127121212024,
            angle_ref_fringe = 0.020783557998593175,
            fringe_period = 5.498772806093954,
            sky = -1656.3650623645367,
        ),
        BamVariablesForwardModeling(
            electrons_peak_1 = 85145.7482,
            electrons_peak_2 = 29764.1739,
            waist = 0.0061652415,
            x_center_sample_1 = 479.349,
            x_center_sample_2 = 467.1938,
            y_center_sample_1 = 26.1374,
            y_center_sample_2 = 25.3974,
            x_ref_fringe_sample = 496.7342,
            angle_ref_fringe = 0.0252,
            fringe_period = 5.498,
            sky = -2366.4729,
        ),
    ]
})
"""
Initial guess for BAM forward modeling. It depends of field of view and time.
Validity interval lower bound (OBMT, inclusive).
"""

# Set indices to BAM_VARIABLES_GUESS_FORWARD_MODELING DataFrame
BAM_VARIABLES_GUESS_FORWARD_MODELING.set_index(['fov', 'time_start'], inplace=True)
BAM_VARIABLES_GUESS_FORWARD_MODELING.sort_index(inplace=True)

BAM_OBSERVATION_DISCARD_COLUMNS = ['solution_id', 'sw_cmd_ack', 'ccd_row', 'num_packets', 'ac', 'samples']
"""DR4 BamObservation non-informative columns"""

def get_bam_irradiances_phase_ref_fringe_angles(
    bam_variables: BamVariablesForwardModeling, x_al: np.ndarray, y_ac: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Compute the basic elements of the BAM forward model interference function.
    :param bam_variables: Forward model BAM variables.
    :param x_al: 1D x-AL pixel positions reshaped as a 1D array
    :param y_ac: 1D y-AC pixel positions reshaped as a 1D array
    :return: First gaussian per-sample flux,
                Second Gaussian per-sample flux,
                Interference per-sample phase,
                Reference fringe angle sine with respect to y-AC axis,
                Reference fringe angle cosine with respect to y-AC axis,
    """
    
    # First Gaussian
    irradiance_1 = bam_variables.electrons_peak_1 * np.exp(
        -2 * ((x_al - bam_variables.x_center_sample_1) ** 2 * X_AL_SIZE ** 2
              + (y_ac - bam_variables.y_center_sample_1) ** 2 * Y_AC_SIZE ** 2)
        / bam_variables.waist ** 2)
    
    # Second Gaussian
    irradiance_2 = bam_variables.electrons_peak_2 * np.exp(
        -2 * ((x_al - bam_variables.x_center_sample_2) ** 2 * X_AL_SIZE ** 2
              + (y_ac - bam_variables.y_center_sample_2) ** 2 * Y_AC_SIZE ** 2)
        / bam_variables.waist ** 2)

    # Reference fringe angle with respect to y-AC axis
    sine_ref_fringe = np.sin(np.radians(bam_variables.angle_ref_fringe))
    cosine_ref_fringe = np.cos(np.radians(bam_variables.angle_ref_fringe))

    # Interference phase
    phase = (cosine_ref_fringe * (x_al - bam_variables.x_ref_fringe_sample)
             + sine_ref_fringe * Y_AC_AL_SIZE_RATIO * (y_ac - Y_REF_FRINGE_SAMPLE)) \
            * 2 * np.pi / bam_variables.fringe_period
    
    return irradiance_1, irradiance_2, phase, sine_ref_fringe, cosine_ref_fringe


def get_bam_interference_pattern_value(
    bam_variables: BamVariablesForwardModeling, x_al: np.ndarray, y_ac: np.ndarray) -> np.ndarray:
    """
    Compute a BAM forward model interference pattern.
    :param bam_variables: Forward model BAM variables.
    :param x_al: 1D x-AL pixel positions reshaped as a 1D array
    :param y_ac: 1D y-AC pixel positions reshaped as a 1D array
    :return: the forward model interference pattern
    """

    # Get intermediate results
    irradiance_1, irradiance_2, phase, _, _ = get_bam_irradiances_phase_ref_fringe_angles(bam_variables, x_al, y_ac)

    # Compute and return interference pattern
    value = irradiance_1 + irradiance_2 \
            + 2 * np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase) \
            + bam_variables.sky
    return value


def get_bam_pixel_integrated_interference_pattern_value(
    bam_variables: BamVariablesForwardModeling, x_al: np.ndarray, y_ac: np.ndarray) -> np.ndarray:
    """
    Compute a BAM forward model interference pattern using per-pixel Gaussian integration.
    :param bam_variables: Forward model BAM variables.
    :param x_al: 1D x-AL pixel positions reshaped as a 1D array
    :param y_ac: 1D y-AC pixel positions reshaped as a 1D array
    :return: the forward model interference pattern
    """

    # Get per-pixel integration knots
    x_al_integration = x_al.reshape(*x_al.shape, 1) + GAUSSIAN_PIXEL_X_AL_OFFSETS_2D.reshape(-1)
    y_ac_integration = y_ac.reshape(*y_ac.shape, 1) + GAUSSIAN_PIXEL_Y_AC_OFFSETS_2D.reshape(-1)

    # Evaluate the BAM interference in each pixel knot, apply Gaussian integration weights and return output
    value_integration = get_bam_interference_pattern_value(bam_variables, x_al_integration, y_ac_integration)
    value_integrated = np.sum(value_integration * GAUSSIAN_PIXEL_WEIGHTS_2D.reshape(-1), axis=-1)
    return value_integrated


def get_bam_interference_pattern_jacobian(
    bam_variables: BamVariablesForwardModeling, x_al: np.ndarray, y_ac: np.ndarray) -> np.ndarray:
    """
    Compute a BAM forward model interference pattern Jacobian matrix.
    :param bam_variables: Forward model BAM variables.
    :param x_al: 1D x-AL pixel positions reshaped as a 1D array
    :param y_ac: 1D y-AC pixel positions reshaped as a 1D array
    :return: the forward model interference pattern Jacobian matrix. First index: sample. Second index: derivative
    """

    # Get intermediate results
    irradiance_1, irradiance_2, phase, sine_ref_fringe, cosine_ref_fringe \
        = get_bam_irradiances_phase_ref_fringe_angles(bam_variables, x_al, y_ac)

    # Compute Jacobian components
    derivative_electrons_peak_1 = (irradiance_1 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                                    / bam_variables.electrons_peak_1
    derivative_electrons_peak_2 = (irradiance_2 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                                    / bam_variables.electrons_peak_2
    # DPAC error x_center_sample_2 => x_center_sample_1, y_center_sample_2 => y_center_sample_1
    derivative_waist = \
        (irradiance_1 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) * 4 \
            * ((x_al - bam_variables.x_center_sample_1) ** 2 * X_AL_SIZE ** 2 \
               + (y_ac - bam_variables.y_center_sample_1) ** 2 * Y_AC_SIZE ** 2) \
        / bam_variables.waist ** 3 \
        + (irradiance_2 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) * 4 \
            * ((x_al - bam_variables.x_center_sample_2) ** 2 * X_AL_SIZE ** 2 \
               + (y_ac - bam_variables.y_center_sample_2) ** 2 * Y_AC_SIZE ** 2) \
        / bam_variables.waist ** 3
    derivative_x_center_sample_1 = (irradiance_1 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                * 4 * (x_al - bam_variables.x_center_sample_1) * X_AL_SIZE ** 2 / bam_variables.waist ** 2
    derivative_x_center_sample_2 = (irradiance_2 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                * 4 * (x_al - bam_variables.x_center_sample_2) * X_AL_SIZE ** 2 / bam_variables.waist ** 2
    derivative_y_center_sample_1 = (irradiance_1 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                * 4 * (y_ac - bam_variables.y_center_sample_1) * Y_AC_SIZE ** 2 / bam_variables.waist ** 2
    derivative_y_center_sample_2 = (irradiance_2 + np.sqrt(irradiance_1 * irradiance_2) * np.cos(phase)) \
                * 4 * (y_ac - bam_variables.y_center_sample_2) * Y_AC_SIZE ** 2 / bam_variables.waist ** 2
    derivative_x_ref_fringe_sample = np.sqrt(irradiance_1 * irradiance_2) * np.sin(phase) \
                * 4 * np.pi / bam_variables.fringe_period * cosine_ref_fringe
    derivative_angle_ref_fringe = np.sqrt(irradiance_1 * irradiance_2) * np.sin(phase) * np.pi ** 2 / bam_variables.fringe_period / 45 \
                * (sine_ref_fringe * (x_al - bam_variables.x_ref_fringe_sample)
                   - Y_AC_AL_SIZE_RATIO * cosine_ref_fringe * (y_ac - Y_REF_FRINGE_SAMPLE))
    derivative_fringe_period = np.sqrt(irradiance_1 * irradiance_2) * 2 * np.sin(phase) * phase / bam_variables.fringe_period
    derivative_sky = np.broadcast_to(1, derivative_fringe_period.shape)

    # Assemble and return Jacobian
    jacobian = np.moveaxis((
        derivative_electrons_peak_1,
        derivative_electrons_peak_2,
        derivative_waist,
        derivative_x_center_sample_1,
        derivative_x_center_sample_2,
        derivative_y_center_sample_1,
        derivative_y_center_sample_2,
        derivative_x_ref_fringe_sample,
        derivative_angle_ref_fringe,
        derivative_fringe_period,
        derivative_sky,
    ), 0, -1)
    return jacobian


def get_bam_pixel_integrated_interference_pattern_jacobian(
    bam_variables: BamVariablesForwardModeling, x_al: np.ndarray, y_ac: np.ndarray) -> np.ndarray:
    """
    Compute a BAM forward model interference pattern Jacobian matrix using per-pixel Gaussian integration.
    :param bam_variables: Forward model BAM variables.
    :param x_al: 1D x-AL pixel positions reshaped as a 1D array
    :param y_ac: 1D y-AC pixel positions reshaped as a 1D array
    :return: the forward model interference pattern Jacobian matrix. First index: sample. Second index: derivative
    """

    # Get per-pixel integration knots
    x_al_integration = x_al.reshape(*x_al.shape, 1) + GAUSSIAN_PIXEL_X_AL_OFFSETS_2D.reshape(-1)
    y_ac_integration = y_ac.reshape(*y_ac.shape, 1) + GAUSSIAN_PIXEL_Y_AC_OFFSETS_2D.reshape(-1)
    
    # Evaluate the BAM interference Jacobian in each pixel knot, apply Gaussian integration weights and return output
    jacobian_integration = get_bam_interference_pattern_jacobian(bam_variables, x_al_integration, y_ac_integration)
    jacobian_integrated = np.sum(np.moveaxis(jacobian_integration, -1, -2) * GAUSSIAN_PIXEL_WEIGHTS_2D.reshape(-1), axis=-1)
    return jacobian_integrated


def cross_correlate_2d(array1: np.ndarray, array2: np.ndarray, lag_radius: int) -> np.ndarray:
    """
    Compute the cross-correlation between two 2-D arrays. It is computed row by row.
    The intermediate results are then summed to provide a single 1-D array.
    :param array1: First array.
    :param array2: Second array.
    :param lag_radius: Discrete shifts to apply around the central position.
    :return: The 1-D cross-correlation.
    """
    cross_correlation = [
        *[np.sum(array1[:,:i] * array2[:,-i:]) for i in range(-lag_radius, 0)],
        np.sum(array1 * array2),
        *[np.sum(array1[:,i:] * array2[:,:-i]) for i in range(1, lag_radius + 1)]
    ]
    return cross_correlation


def fit_cosine_cross_correlation_peak(y: np.ndarray, x: np.ndarray = PEAK_X):
    """
    Fit a cosine function to a cross-correlation peak.
    f(x) = offset + amplitude * cos(2 * pi(x - center) / period)
    :param y: The cross-correlation peak.
    :param x: The cross-correlation lags.
    :return: Cosine model fit parameters (full scipy curve_fit output).
    """
        
    def value(x, offset, amplitude, center, period):
        """
        Cosine function.
        :param x: The cross-correlation lags.
        :param offset: Additive constant.
        :param amplitude: The cosine amplitude.
        :param center: The position of the cosine maximum.
        :param period: The fringe period projected on the x-AL axis.
        :return: function value.
        """
        return offset + amplitude * np.cos (2 * np.pi * (x - center) / period)
        
    def jacobian(x, offset, amplitude, center, period):
        """
        Cosine function Jacobian.
        :param x: The cross-correlation lags.
        :param offset: Additive constant.
        :param amplitude: The cosine amplitude.
        :param center: The position of the cosine maximum.
        :param period: The fringe period projected on the x-AL axis.
        :return: function Jacobian matrix. First index: sample. Second index: derivative.
        """

        # Compute Jacobian components
        derivative_offset = np.ones(len(y))
        derivative_amplitude = np.cos (2 * np.pi * (x - center) / period)
        derivative_center = 2 * np.pi * amplitude / period \
                            * np.sin(2 * np.pi * (x - center) / period)
        derivative_period = 2 * np.pi * amplitude * (x - center) / period ** 2 \
                            * np.sin(2 * np.pi * (x - center) / period)
    
        # Assemble and return Jacobian
        jacobian = np.moveaxis((
            derivative_offset,
            derivative_amplitude,
            derivative_center,
            derivative_period,
        ), 0, -1)
        return jacobian

    # Initial guess
    cosine_variables_guess = [
        np.mean(y),
        np.std(y) * np.sqrt(2),
        0,
        PERIOD_GUESS,
    ]

    # Scipy curve_fit optimisation
    optimum, covariance, infodict, mesg, ier = curve_fit(
        f = value,
        xdata = x,
        ydata = y,
        p0 = cosine_variables_guess,
        absolute_sigma = True,
        method = 'lm',
        jac = jacobian,
        full_output = True,
    )
    return optimum, covariance, infodict, mesg, ier


# Classes and methods

@dataclass
class BamObservation:
    """
    Class to store and manipulate Gaia DR4 bam_observation.
    It can estimate quantities based on forward modeling.
    """
    
    solution_id: int
    """Solution Identifier."""
    
    bam_id: int
    """Unique identifier of the BAM Measurement."""
    
    acq_time: int
    """Acquisition time (OBMT)."""
    
    ac: int
    """AC position of the window.""" 
    
    fov: Fov
    """FoV associated with this BA measurement."""
    
    samples: np.ndarray
    """BAM pattern."""

    def get_electrons_2d(self, bias: float = BIAS, gain: float = GAIN) -> np.ndarray:
        """
        Estimate the full 2-D interference pattern
        :param bias: CCD bias (ADU).
        :param gain: CCD gain (ADU/e-).
        :return: the interference pattern (e-)
        """
        electrons_2d = (self.samples.reshape((X_AL_SAMPLES, Y_AC_SAMPLES)).T - bias) / gain
        return electrons_2d

    def get_electrons_2d_minus_background(self, background: np.ndarray, bias: float = BIAS, gain: float = GAIN, ) -> np.ndarray:
        """
        Estimate the full 2-D interference pattern after subtracting a background
        :param background: the per-sample background (e-).
        :param bias: CCD bias (ADU).
        :param gain: CCD gain (ADU/e-).
        :return: the background subtracted interference pattern (e-)
        """
        electrons_2d = self.get_electrons_2d(bias, gain)
        electrons_2d_minus_background = electrons_2d - background
        return electrons_2d_minus_background

    def get_noise_2d(self, bias: float = BIAS, gain: float = GAIN, read_out_noise: float = READ_OUT_NOISE) -> np.ndarray:
        """
        Estimate the total noise per sample: Gaussian read-out + Poisson shot noise.
        :param bias: CCD bias (ADU).
        :param gain: CCD gain (ADU/e-).
        :param read_out_noise: CCD gaussian read-out noise (e-).
        :return: the total noise per sample (e-)
        """
        electrons_2d = self.get_electrons_2d(bias, gain)
        noise_2d = np.sqrt(np.maximum(electrons_2d, 0) + read_out_noise ** 2)
        return noise_2d

    def get_background(self) -> np.ndarray:
        """
        Get the background from the look-up tables.
        :return: the per-sample background (e-). 
        """
        return BACKGROUND[self.fov]

    def get_bam_variables_guess_forward_modeling(self) -> BamVariablesForwardModeling:
        """
        Get the forward model variables initial guess from the look-up tables.
        :return: the initial guess per forward model variable. 
        """
        return BAM_VARIABLES_GUESS_FORWARD_MODELING.loc[self.fov].iloc[
            BAM_VARIABLES_GUESS_FORWARD_MODELING.loc[self.fov].index.searchsorted(
                self.acq_time, side='right') - 1]['bam_variables'] 

    def fit_bam_variables_forward_modeling(
        self,
        bam_variables_guess: BamVariablesForwardModeling = None,
        background: np.ndarray = None,
        bias: float = BIAS,
        gain: float = GAIN,
        integrate: bool = False):
        """
        Forward model fit.
        :param bam_variables_guess: forward model variables initial guess overriding LUT values.
        :param background: the per-sample background (e-).
        :param bias: CCD bias (ADU).
        :param gain: CCD gain (ADU/e-).
        :param integrate: optional subpixel irradiance integration (multiplies execution time by ~9).
        :return: forward model fit parameters (full scipy curve_fit output).
        """

        # Get default background and variable initial guess values, if needed.
        if background is None:
            background = self.get_background()
        if bam_variables_guess is None:
            bam_variables_guess = self.get_bam_variables_guess_forward_modeling()

        # Estimate total noise, subtract background and reshape x-AL, y-AC sample coordinates.
        noise_2d = self.get_noise_2d(bias, gain)
        electrons_2d_minus_background = self.get_electrons_2d_minus_background(background, bias, gain)
        xy_combined_1d = np.array((X_AL_2D_INDICES.reshape(-1), Y_AC_2D_INDICES.reshape(-1)))
        
        def value(xy, electrons_peak_1, electrons_peak_2, waist,
                    x_center_sample_1, x_center_sample_2, y_center_sample_1, y_center_sample_2,
                    x_ref_fringe_sample, angle_ref_fringe, fringe_period, sky):
            """
            Forward model function.
            :param xy: Reshaped x-AL, y-AC sample coordinates.
            :param electrons_peak_1: Peak of first  gaussian component without considering interference (e-).
            :param electrons_peak_2: Peak of second  gaussian component without considering interference (e-).
            :param waist: Beam waist of both gaussian components at focal plane (m).
            :param x_center_sample_1: x-axis (AL) location of first  gaussian component peak (sample).
            :param x_center_sample_2: x-axis (AL) location of second gaussian component peak (sample).
            :param y_center_sample_1: y-axis (AC) location of first  gaussian component peak (sample).
            :param y_center_sample_2: y-axis (AC) location of second gaussian component peak (sample).
            :param x_ref_fringe_sample: x-axis (AL) location of a point located in reference fringe at the window middle sample (sample).
            :param angle_ref_fringe: Angle of reference fringe with respect to the y-axis (degrees).
            :param fringe_period: 2D fringe period. It is equal to the AL projected fringe period
                                    in case of zero inclination angle, and smaller otherwise (AL pix).
            :param sky: Uniform sky brightness (e-).
            :return: function value.
            """
            # Encapsulate input variables into BamVariablesForwardModeling
            bam_variables = BamVariablesForwardModeling(electrons_peak_1, electrons_peak_2, waist,
                    x_center_sample_1, x_center_sample_2, y_center_sample_1, y_center_sample_2,
                    x_ref_fringe_sample, angle_ref_fringe, fringe_period, sky)

            # Evaluate and return forward model.
            # Sub-pixel irradiance integration?
            if integrate:
                # Yes
                return get_bam_pixel_integrated_interference_pattern_value(bam_variables, *xy)
            else:
                # No
                return get_bam_interference_pattern_value(bam_variables, *xy)
            
        def jacobian(xy, electrons_peak_1, electrons_peak_2, waist,
                       x_center_sample_1, x_center_sample_2, y_center_sample_1, y_center_sample_2,
                       x_ref_fringe_sample, angle_ref_fringe, fringe_period, sky):
            """
            Forward model function Jacobian.
            :param xy: Reshaped x-AL, y-AC sample coordinates.
            :param electrons_peak_1: Peak of first  gaussian component without considering interference (e-).
            :param electrons_peak_2: Peak of second  gaussian component without considering interference (e-).
            :param waist: Beam waist of both gaussian components at focal plane (m).
            :param x_center_sample_1: x-axis (AL) location of first  gaussian component peak (sample).
            :param x_center_sample_2: x-axis (AL) location of second gaussian component peak (sample).
            :param y_center_sample_1: y-axis (AC) location of first  gaussian component peak (sample).
            :param y_center_sample_2: y-axis (AC) location of second gaussian component peak (sample).
            :param x_ref_fringe_sample: x-axis (AL) location of a point located in reference fringe at the window middle sample (sample).
            :param angle_ref_fringe: Angle of reference fringe with respect to the y-axis (degrees).
            :param fringe_period: 2D fringe period. It is equal to the AL projected fringe period
                                    in case of zero inclination angle, and smaller otherwise (AL pix).
            :param sky: Uniform sky brightness (e-).
            :return: function Jacobian matrix. First index: sample. Second index: derivative.
            """
            # Encapsulate input variables into BamVariablesForwardModeling
            bam_variables = BamVariablesForwardModeling(electrons_peak_1, electrons_peak_2, waist,
                    x_center_sample_1, x_center_sample_2, y_center_sample_1, y_center_sample_2,
                    x_ref_fringe_sample, angle_ref_fringe, fringe_period, sky)

            # Evaluate and return forward model
            # Sub-pixel irradiance integration?
            if integrate:
                # Yes
                return get_bam_pixel_integrated_interference_pattern_jacobian(bam_variables, *xy)
            else:
                # No
                return get_bam_interference_pattern_jacobian(bam_variables, *xy)

        # Scipy curve_fit optimisation
        optimum, covariance, infodict, mesg, ier = curve_fit(
            f = value,
            xdata = xy_combined_1d,
            ydata = electrons_2d_minus_background.reshape(-1),
            p0 = bam_variables_guess.as_array(),
            sigma = noise_2d.reshape(-1),
            absolute_sigma = True,
            method = 'lm',
            jac = jacobian,
            full_output=True
        )
        return optimum, covariance, infodict, mesg, ier

    def fit_bam_variables_cross_correlation(self, reference_electrons_2d: np.ndarray):
        """
        Cross-correlate to reference pattern and cosine fit.
        :param reference_electrons_2d: The reference (median) BAM interference pattern.
        :return: Cosine model fit parameters (full scipy curve_fit output).
        """
        # 2D cross-correlation
        cross_correlation_peak = cross_correlate_2d(
            self.get_electrons_2d(), reference_electrons_2d, PEAK_RADIUS)

        # Compute and return cosine fit
        return fit_cosine_cross_correlation_peak(cross_correlation_peak)


def get_bam_observations(table: pd.DataFrame) -> pd.DataFrame:
    """
    Parse Gaia Archive bam_observation table rows into BamObservatin objects and auxiliary data.
    It is used extensively in the BAM processing routines in this module.
    The output is another DataFrame with a 1:1 correspondence between rows.
    Additional columns in the input DataFrame are ignored.
    :param table: The input DataFrame
    :return: The output DataFrame, one BamObservation per row
    """
    bam_observations_list = [
        BamObservation(row['solution_id'], row['bam_id'], row['acq_time'],
                       row['ac'], Fov(row['fov']), row['samples'], ) for _, row in table.iterrows()]
    fovs = [bam_observation.fov for bam_observation in bam_observations_list]
    acq_times = [bam_observation.acq_time for bam_observation in bam_observations_list]
    bam_ids = [bam_observation.bam_id for bam_observation in bam_observations_list]
    return pd.DataFrame.from_dict({
        'fov': fovs,
        'acq_time': acq_times,
        'bam_id': bam_ids,
        'bam_observation': bam_observations_list,
    })


def read_bam_observation_file(input_file: str) -> pd.DataFrame:
    """
    Read a Gaia Archive bam_observation file and parse it into a Dataframe containing BamObservation and auxiliary data.
    Additional columns in the input file are ignored.
    :param input_file: The input file
    :return: The output DataFrame, one BamObservation per row
    """
    return get_bam_observations(Table.read(input_file).to_pandas())


def get_bam_variables_guess_forward_modeling(bam_observations: pd.DataFrame) -> list[BamVariablesForwardModeling]:
    """
    Get the Forward model fit initial guess for a BamObservation DataFrame.
    :param bam_observations: The BamObservation DataFrame.
    :return: The forward model fit initial guesses.
    """
    return [
        BAM_VARIABLES_GUESS_FORWARD_MODELING.loc[row['fov']].iloc[
        BAM_VARIABLES_GUESS_FORWARD_MODELING.loc[row['fov']].index.searchsorted(
            row['acq_time'], side='right') - 1]['bam_variables'] 
        for _, row in bam_observations.iterrows()
    ]        


def fit_bam_observation_forward_modeling(bam_observation: BamObservation, integrate: bool = False):
    """
    Extract the BamObservation.fit_bam_variables_forward_modeling method for multithread processing
    :param bam_observation: the input BamObservation
    :return: forward model fit parameters (full scipy curve_fit output).
    """
    return bam_observation.fit_bam_variables_forward_modeling(integrate=integrate)


def parallel_fit_bam_observations_forward_modeling(
    bam_observations: Iterable[BamObservation],
    n_threads: int = cpu_count(),
    chunksize: int = CHUNKSIZE_FORWARD_MODELING,
    integrate: bool = False):
    """
    Multithread execution of fit_bam_variables_forward_modeling for a bunch of BamObservation
    :param bam_observations: the input BamObservation (e.g. list or DataFrame column)
    :param n_threads: Maximum number of parallel threads. Defaults to number of available CPUs.
    :param chunksize: Multithread chunk size parameter (reduce if system runs out of memory).
    :param integrate: Optional subpixel irradiance integration (multiplies execution time by ~9).
    :return: Iterable with the forward model fit parameters (full scipy curve_fit output).
    """
    with Pool(n_threads) as p:
        return p.starmap(
            fit_bam_observation_forward_modeling,
            list((bam_observation, integrate) for bam_observation in bam_observations),
            chunksize=chunksize)


def fit_bam_observation_cross_correlation(bam_observation: BamObservation, reference: BamObservation):
    """
    Extract the BamObservation.fit_bam_variables_cross_correlation method for multithread processing
    :param bam_observation: the input BamObservation
    :param reference: The reference (median) BAM interference pattern.
    :return: Cosine model fit parameters (full scipy curve_fit output).
    """
    return bam_observation.fit_bam_variables_cross_correlation(reference.get_electrons_2d())


def parallel_fit_bam_observations_cross_correlation(
    bam_observations: Iterable[BamObservation],
    references: dict[Fov, BamObservation] = None,
    n_threads: int = cpu_count()):
    """
    Multithread execution of fit_bam_variables_cross_correlation for a bunch of BamObservation
    :param bam_observations: the input BamObservation (e.g. list or DataFrame column)
    :param references: The reference (median) BAM interference pattern for each field of view.
                        Default: first BamObservation for each field of view.
    :param n_threads: Maximum number of parallel threads. Defaults to number of available CPUs.
    :return: Iterable with the cosine model fit parameters (full scipy curve_fit output).
    """
    
    # Construct reference dictionary using first observations for each field of view, if needed
    if references is None:
        bam_observations_list = list(bam_observations)
        fovs = [obs.fov for obs in bam_observations_list]
        unique_fovs = set(fovs)
        references = {
            unique_fov: bam_observations_list[fovs.index(unique_fov)]
            for unique_fov in unique_fovs
        }

    # Create a reference per input BamObservation for parallel processing
    reference_list = [references[obs.fov] for obs in bam_observations]

    # Multi-thread execution
    with Pool(n_threads) as p:
        return p.starmap(fit_bam_observation_cross_correlation,
                         zip(bam_observations, reference_list))


def bam_fit_results_forward_modeling_to_table(results) -> pd.DataFrame:
    """
    Parse Forward model fit output to a DataFrame including value and error columns for each variable.
    Correlations between variables are ignored.
    :param results: Iterable with the forward model fit parameters (full or reduced scipy curve_fit output).
    :return: DataFrame with value and error columns for each variable. 
    """
    
    # Get values from curve_fit output
    column_data_values = np.transpose([result[0] for result in results])
    
    # Get values from curve_fit output (covariance matrix diagonal elements)
    column_data_errors = np.transpose([np.sqrt(np.diag(result[1])).astype(np.float32) for result in results])

    # Create DataFrame from dictionary and return. Column names constructed from BamVariablesForwardModeling fields
    dictionary = {}
    for name, data_values, data_errors in zip(
        vars(BamVariablesForwardModeling)['__dataclass_fields__'].keys(),
        column_data_values, column_data_errors):
        dictionary[name] = data_values
        dictionary[name + '_error'] = data_errors
    return pd.DataFrame.from_dict(dictionary)
    

def bam_fit_results_cross_correlation_to_table(results) -> pd.DataFrame:
    """
    Parse Forward model fit output to a DataFrame including value columns for each variable.
    Formal errors and correlations between variables are ignored.
    :param results: Iterable with the forward model fit parameters (full or reduced scipy curve_fit output).
    :return: DataFrame with value columns for each variable. 
    """
    
    # Get values from curve_fit output
    column_data = np.transpose([result[0] for result in results])

    # Create DataFrame from dictionary and return. Column names taken from BamVariablesCrossCorrelation fields
    return pd.DataFrame.from_dict({
        name: data
        for name, data in zip(
        vars(BamVariablesCrossCorrelation)['__dataclass_fields__'].keys(),
        column_data)
    })


def merge_bam_observation_and_results_forward_modeling(
    observations: pd.DataFrame, results) -> pd.DataFrame:
    """
    Enrich a BamObservation DataFrame adding the forward model fit results.
    :param observations: the input BamObservation DataFrame
    :return: the enriched BamObservation DataFrame
    """
    results_table = bam_fit_results_forward_modeling_to_table(results)
    return pd.concat([observations, results_table], axis=1)


def merge_bam_observation_and_results_cross_correlation(
    observations: pd.DataFrame, results) -> pd.DataFrame:
    """
    Enrich a BamObservation DataFrame adding the cross-correlation cosine model fit results.
    :param observations: the input BamObservation DataFrame
    :return: the enriched BamObservation DataFrame
    """
    results_table = bam_fit_results_cross_correlation_to_table(results)
    return pd.concat([observations, results_table], axis=1)


def bam_observation_cosmics_filter(
    bam_observations: Iterable[BamObservation],
    bias: float = BIAS,
    gain: float = GAIN,
    read_out_noise: float = READ_OUT_NOISE,
    saturation: float = SATURATION, 
    sigma_threshold: float = COSMICS_SIGMA_THRESHOLD,
    median_radius: int = MEDIAN_RADIUS,
    cosmics_and_noise: bool = False):
    """
    Remove cosmic rays from a bunch of BamObservation (single-threaded).
    :param bias: CCD bias (ADU).
    :param gain: CCD gain (ADU/e-).
    :param read_out_noise: CCD gaussian read-out noise (e-).
    :param saturation: Nominal CCD saturation level (e-).
    :param sigma_threshold: Cosmic rays detection sigma-clipping threshold parameter.
    :param median radius: Number of preceding and following frames to use in a median calculation
    :param cosmics_and_noise: Return optional arrays with the detected cosmic rays and total noise per sample
    :return: The cosmic-rays filtered BamObservation,
                the total number of electrons per frame,
                the filtered total number of electrons per frame,
                the arrays with the detected cosmic rays per BamObservation (optional)
                and the arrays with the total noise per sample per BamObservation (optional).
    """
    
    # Create intermediate auxiliary Pandas table
    fovs = [bam_observation.fov for bam_observation in bam_observations]
    acq_times = [bam_observation.acq_time for bam_observation in bam_observations]
    original_order = np.arange(len(bam_observations))
    table = pd.DataFrame.from_dict({
        'fov': fovs,
        'acq_time': acq_times,
        'original_order': original_order,
        'bam_observation': bam_observations
    }).set_index(
        ['fov', 'acq_time']
    ).sort_index(
    ).assign(
        table_order = np.arange(len(bam_observations))
    )

    # Buffer arrays
    filtered_samples_buffer = []
    electrons_buffer = []
    filtered_electrons_buffer = []
    if cosmics_and_noise:
        cosmic_electrons_buffer = []
        noise_electrons_buffer = []
    
    # Loop on FoV
    fovs = table.index.get_level_values(0).drop_duplicates()
    for fov in fovs:
        fov_table = table.loc[fov]

        # Loop on rows (time)
        for row in range(len(fov_table)):

            # Select by row radius (sequence)
            row_min = max(row - median_radius, 0)
            row_max = min(row + median_radius, len(fov_table) - 1)
            row_table = fov_table.iloc[row_min:row_max+1]

            # Further filter for maximum time difference
            acq_time = fov_table.index[row]
            time_table = row_table.loc[acq_time - ACQ_TIME_MAX_DIFFERENCE : acq_time + ACQ_TIME_MAX_DIFFERENCE]

            # Do nothing if not enough BAM patterns
            if len(time_table) < MIN_FRAMES_FOR_MEDIAN:
                filtered_samples_buffer.append(fov_table.bam_observation.iloc[row].samples)
                if cosmics_and_noise:
                    cosmic_electrons_buffer.append(None)
                    noise_electrons_buffer.append(None)
                continue
            
            # Cosmic rays filter
            median_samples = np.median(
                [bam_observation.samples for bam_observation in time_table.bam_observation], axis=0)
            median_electrons = (median_samples - bias) / gain
            samples = fov_table.bam_observation.iloc[row].samples
            electrons = (samples - bias) / gain
            noise_electrons = np.sqrt(np.maximum(median_electrons, 0) + read_out_noise ** 2)
            above_sigma = ((electrons - median_electrons) / noise_electrons) > sigma_threshold
            below_sigma = ((electrons - median_electrons) / noise_electrons) < -sigma_threshold
            filtered_samples = np.where(above_sigma, median_samples, samples)
            filtered_samples = np.where(above_sigma | below_sigma, median_samples, samples)
            cosmic_electrons = np.where(
                above_sigma | below_sigma, np.where(
                    electrons > saturation, np.inf, electrons - median_electrons),
                0)
            filtered_samples_buffer.append(filtered_samples)
            electrons_buffer.append(np.sum(electrons))
            filtered_electrons_buffer.append(electrons_buffer[-1]
                                             - np.sum(cosmic_electrons[np.isfinite(cosmic_electrons)]))
            if cosmics_and_noise:
                cosmic_electrons_buffer.append(cosmic_electrons)
                noise_electrons_buffer.append(noise_electrons)

    # Rearrange buffers following original order
    table_order = table.set_index('original_order').sort_index().table_order.array
    filtered_samples_original_order = [filtered_samples_buffer[i] for i in table_order]
    electrons_original_order = [electrons_buffer[i] for i in table_order]
    filtered_electrons_original_order = [filtered_electrons_buffer[i] for i in table_order]
    if cosmics_and_noise:
        cosmic_electrons_original_order = [cosmic_electrons_buffer[i] for i in table_order]
        noise_electrons_original_order = [noise_electrons_buffer[i] for i in table_order]
    
    # Create filtered BamObservation
    filtered_bam_observations_original_order = [
        BamObservation(
            bam_observation.solution_id,
            bam_observation.bam_id,
            bam_observation.acq_time,
            bam_observation.ac,
            bam_observation.fov,
            filtered_samples,
        )
        for bam_observation, filtered_samples in zip(bam_observations, filtered_samples_original_order)
    ]

    # Return output. Add optional cosmics and total per-pixel noise arrays?
    if cosmics_and_noise:
        # Yes
        return (filtered_bam_observations_original_order,
                electrons_original_order,
                filtered_electrons_original_order,
                cosmic_electrons_original_order,
                noise_electrons_original_order)
    else:
        # No
        return (filtered_bam_observations_original_order,
                electrons_original_order,
                filtered_electrons_original_order)


def bam_observations_cosmic_filter_files_chunk(
    input_files: Iterable[str],
    output_files: Iterable[str] = None,
    output_folder: str = '.',
    previous_file: str = None,
    next_file: str = None,
    bias: float = BIAS,
    gain: float = GAIN,
    read_out_noise: float = READ_OUT_NOISE,
    saturation: float = SATURATION, 
    sigma_threshold: float = COSMICS_SIGMA_THRESHOLD,
    median_radius: int = MEDIAN_RADIUS,):
    """
    Apply cosmic rays filtering to a chunk of BamObservation (single threaded).
    Input data need to be sorted by acquisition time at two levels: by file and within each file. 
    A small number of BamObservation is read from the preceding and next files, if available, to avoid median discontinuities.
    :param input_files: BamObservation input file list sorted by time. 
    :param output_files: Output parquet file list (one per input).
    :param output_folder: Optional output folder.
    :param previous_file: Previous file. Needed to avoid discontinuities in median calculations.
    :param next_file: Next file. Needed to avoid discontinuities in median calculations.
    :param bias: CCD bias (ADU).
    :param gain: CCD gain (ADU/e-).
    :param read_out_noise: CCD gaussian read-out noise (e-).
    :param saturation: Nominal CCD saturation level (e-).
    :param sigma_threshold: Cosmic rays detection sigma-clipping threshold parameter.
    :param median radius: Number of preceding and following frames to use in a median calculation.
    """

    # Ensure input files are on a list
    input_files = list(input_files)

    # Get output file names
    if output_files is None:
        output_files = [
            PurePath(output_folder).joinpath(
                PurePath(input_file).stem + '_filtered').with_suffix('.parquet')
            for input_file in input_files]
    else:
        output_files = list(output_files)

    # Read first input file
    table = pd.read_parquet(input_files[0]).copy()

    # Read previous file BamObservation, if available
    if previous_file is not None:
        previous_bam_observations = get_bam_observations(
            pd.read_parquet(previous_file).iloc[-2 * MEDIAN_RADIUS:].copy()
        ).bam_observation.array
    else:
        previous_bam_observations = []

    # Read next file BamObservation, if available
    if next_file is not None:
        last_bam_observations = get_bam_observations(
            pd.read_parquet(next_file).iloc[:2 * MEDIAN_RADIUS].copy()
        ).bam_observation.array
    else:
        last_bam_observations = []

    # Loop on input files
    for i in range(len(input_files)):

        # Read input files as needed. Done in sequence to avoid multiple reads.
        bam_observations = get_bam_observations(table).bam_observation.array
        output_file = output_files[i]
        if i < len(input_files) - 1:
            next_table = pd.read_parquet(input_files[i + 1]).copy()
            next_bam_observations = get_bam_observations(
                next_table.iloc[:2 * MEDIAN_RADIUS].copy()).bam_observation.array
        else:
            next_table = None
            next_bam_observations = last_bam_observations

        # Create list with BamObservation to process
        extended_bam_observations_list = []
        extended_bam_observations_list.extend(previous_bam_observations)
        extended_bam_observations_list.extend(bam_observations)
        extended_bam_observations_list.extend(next_bam_observations)

        # Create masks identifying which BamObservation correspond to the current file
        # and which ones are a margin added for median computation continuity.
        extended_bam_observations_mask = []
        extended_bam_observations_mask += [False,] * len(previous_bam_observations)
        extended_bam_observations_mask += [True,] * len(bam_observations)
        extended_bam_observations_mask += [False,] * len(next_bam_observations)

        # Apply cosmic rays filter and rearrange output
        extended_filtered_bam_observations, extended_electrons, extended_filtered_electrons \
            = bam_observation_cosmics_filter(
                extended_bam_observations_list,
                bias=bias, gain=gain,
                read_out_noise=read_out_noise,
                saturation=saturation,
                sigma_threshold=sigma_threshold, 
                median_radius=median_radius)
        filtered_bam_observations = np.array(
            extended_filtered_bam_observations)[extended_bam_observations_mask]
        electrons = np.array(
            extended_electrons)[extended_bam_observations_mask]
        filtered_electrons = np.array(
            extended_filtered_electrons)[extended_bam_observations_mask]

        # Save output to parquet file
        table.samples = [bam_observation.samples for bam_observation in filtered_bam_observations]
        table['electrons'] = electrons
        table['filtered_electrons'] = filtered_electrons
        table.to_parquet(output_file, compression='zstd')

        # Rearrange data to avoid multiple file reads
        previous_bam_observations = bam_observations[-2 * MEDIAN_RADIUS:]
        table = next_table


def bam_observations_cosmic_filter_files(
    input_files: Iterable[str],
    output_files: Iterable[str] = None,
    output_folder: str = '.',
    n_threads: int = cpu_count(),
    files_per_chunk: int = 20,
    bias: float = BIAS,
    gain: float = GAIN,
    read_out_noise: float = READ_OUT_NOISE,
    saturation: float = SATURATION, 
    sigma_threshold: float = COSMICS_SIGMA_THRESHOLD,
    median_radius: int = MEDIAN_RADIUS,
    chunksize: int = 1):
    """
    Cosmic ray filtering to multiple BAM observations files.
    Input data need to be sorted by acquisition time at two levels: by file and within each file. 
    A small number of BamObservation is read from the preceding and next files, if available, to avoid median discontinuities.
    :param input_files: BamObservation input file list sorted by time. 
    :param output_files: Output parquet file list (one per input).
    :param output_folder: Optional output folder.
    :param n_threads: Maximum number of parallel threads. Defaults to number of available CPUs.
    :param files_per_chunk: Number of files to process per thread.
    :param bias: CCD bias (ADU).
    :param gain: CCD gain (ADU/e-).
    :param read_out_noise: CCD gaussian read-out noise (e-).
    :param saturation: Nominal CCD saturation level (e-).
    :param sigma_threshold: Cosmic rays detection sigma-clipping threshold parameter.
    :param median radius: Number of preceding and following frames to use in a median calculation
    :param chunksize: Multithread chunk size parameter (increase if needed).
    """

    # Distribute input files into processing chunks.
    input_files = list(input_files)
    n_chunks = (len(input_files) + files_per_chunk - 1) // files_per_chunk
    input_files_chunks = [input_files[chunk * files_per_chunk: (chunk + 1) * files_per_chunk]
                          for chunk in range(n_chunks)]
    
    # Distribute output files into processing chunks
    if output_files is None:
        output_files_chunks = [None,] * len(input_files_chunks)
    else:
        output_files_chunks = [output_files[chunk * files_per_chunk: (chunk + 1) * files_per_chunk]
                               for chunk in range(n_chunks)]

    # Determine previous and next file for each processing chunk
    previous_files = [None,] + [input_files[(chunk + 1) * files_per_chunk - 1]
                                for chunk in range(n_chunks - 1)]
    next_files = [input_files[(chunk + 1) * files_per_chunk]
                  for chunk in range(n_chunks - 1)] + [None,]

    # Single or multi threaded calculation
    if n_threads == 1:

        # Single thread
        for input_files_chunk, output_files_chunk, previous_file, next_file in zip(
            input_files_chunks, output_files_chunks, previous_files, next_files):
            bam_observations_cosmic_filter_files_chunk(
                input_files_chunk, output_files_chunk, output_folder, previous_file, next_file,
                 bias, gain, read_out_noise, saturation, sigma_threshold, median_radius)
    else:

        #Multi-thread
        with Pool(n_threads) as p:
            parameters = [
                (input_files_chunk, output_files_chunk, output_folder, previous_file, next_file,
                 bias, gain, read_out_noise, saturation, sigma_threshold, median_radius)
                for input_files_chunk, output_files_chunk, previous_file, next_file in zip(
                    input_files_chunks, output_files_chunks, previous_files, next_files)
            ]
            p.starmap(bam_observations_cosmic_filter_files_chunk, parameters, chunksize=chunksize)



def process_fm_bam_observation_file(
    input_file: str,
    output_file: str,
    integrate: bool = False):
    """
    Process a BAM observations file using forward modeling.
    :param input_file: Input BamObservation file.
    :param output_file: Output parquet file.
    :param integrate: Optional subpixel irradiance integration (multiplies execution time by ~9).
    """
    # Read input file
    table = Table.read(input_file).to_pandas().reset_index()

    # Parse into BamObservation
    bam_observations = get_bam_observations(table)

    # BAM fringes forward modeling
    results_fm = [bam_observation.fit_bam_variables_forward_modeling(integrate=integrate)
                  for bam_observation in bam_observations.bam_observation.array]
    table_results_fm = bam_fit_results_forward_modeling_to_table(results_fm)

    # Remove unnecessary columns
    for column in table.columns:
        if column in BAM_OBSERVATION_DISCARD_COLUMNS:
            table.drop(column, axis=1, inplace=True)

    # Save results to parquet
    table = pd.concat([table, table_results_fm], axis=1)
    table.to_parquet(output_file)


def process_fm_bam_observation_files(
    input_files: Iterable[str],
    output_files: Iterable[str] = None,
    output_folder: str = '.',
    n_threads: int = cpu_count(),
    chunksize: int = CHUNKSIZE_FORWARD_MODELING,
    integrate: bool = False):
    """
    Process multiple BAM observations files using forward modeling.
    Input data need to be sorted by acquisition time at two levels: by file and within each file. 
    A small number of BamObservation is read from the preceding and next files, if available, to avoid median discontinuities
    :param input_files: BamObservation input file list sorted by time. 
    :param output_files: Output parquet file list (one per input).
    :param output_folder: Optional output folder.
    :param n_threads: Maximum number of parallel threads. Defaults to number of available CPUs.
    :param chunksize: Multithread chunk size parameter (reduce if system runs out of memory).
    :param integrate: Optional subpixel irradiance integration (multiplies execution time by ~9).
    """

    # Input file lists
    input_files = list(input_files)
    previous_input_files = [None, *input_files[:-1]]
    next_input_files = [*input_files[1:], None]
    if output_files is None:
        output_files = [
            PurePath(output_folder).joinpath(
                PurePath(input_file).stem + '_filtered_fm').with_suffix('.parquet')
            for input_file in input_files]
    
    # Loop on input files
    for previous_input_file, input_file, next_input_file, output_file in zip(
        previous_input_files, input_files, next_input_files, output_files):

        # Lists with BamObservation sorted by time for median calculation. 
        # A few BamObservation from previous and next files to avoid median discontinuities
        extended_bam_observations_array = []
        extended_bam_observations_mask = []

        # Add BamObservation from previous file
        if previous_input_file is not None:
            previous_bam_observations = read_bam_observation_file(
                previous_input_file).iloc[-2 * MEDIAN_RADIUS:].copy()
            extended_bam_observations_array.append(previous_bam_observations)
            extended_bam_observations_mask += [False,] * len(previous_bam_observations)

        # Add BamObservation from current file
        table = Table.read(input_file).to_pandas().reset_index()
        bam_observations = get_bam_observations(table)
        extended_bam_observations_array.append(bam_observations)
        extended_bam_observations_mask += [True,] * len(bam_observations)

        # Add BamObservation from next file
        if next_input_file is not None:
            next_bam_observations = read_bam_observation_file(
                next_input_file).iloc[:2 * MEDIAN_RADIUS].copy()
            extended_bam_observations_array.append(next_bam_observations)
            extended_bam_observations_mask += [False,] * len(next_bam_observations)

        extended_bam_observations = pd.concat(extended_bam_observations_array, axis=0).reset_index()

        # Cosmic ray filtering
        extended_filtered_bam_observations, extended_electrons, extended_filtered_electrons \
            = bam_observation_cosmics_filter(extended_bam_observations.bam_observation)
        filtered_bam_observations = np.array(extended_filtered_bam_observations)[extended_bam_observations_mask]
        electrons = np.array(extended_electrons)[extended_bam_observations_mask]
        filtered_electrons = np.array(extended_filtered_electrons)[extended_bam_observations_mask]
        table['electrons'] = electrons
        table['filtered_electrons'] = filtered_electrons

        # Replace cosmic filtered samples in BamObservations DataFrame
        bam_observations.bam_observation = filtered_bam_observations
        
        # Forward modeling
        results_fm = parallel_fit_bam_observations_forward_modeling(
            bam_observations.bam_observation.array, n_threads, chunksize, integrate)
        table_results_fm = bam_fit_results_forward_modeling_to_table(results_fm)
    
        # Remove unnecessary columns
        for column in table.columns:
            if column in BAM_OBSERVATION_DISCARD_COLUMNS:
                table.drop(column, axis=1, inplace=True)
    
        # Save results to parquet
        table = pd.concat([table, table_results_fm], axis=1)
        table.to_parquet(output_file)


# Cramér-Rao lower bound for PSF centroiding precision

class Derivative(Enum):
    """
    Finite difference derivative estimators
    """
    LEFT   = (-1, 0)
    CENTER = (-1, 1)
    RIGHT  = ( 0, 1)


@lru_cache()
def get_lsf_derivatives(n_samples: int, derivative: Derivative) -> list[Derivative]:
    """
    Get the finite difference derivative estimator for each sample in an unmasked LSF.
    Right/left derivatives are used at the interval boundaries as appropriate.
    :param n_samples: The number of LSF samples
    :param derivative: The desired finite difference derivative flavour. It will be used when possible
    :return: The list of finite difference derivatives per sample
    """
    derivatives = []
    for i in range(n_samples):
        if i == 0:
            derivatives.append(Derivative.RIGHT)
        elif i == n_samples - 1:
            derivatives.append(Derivative.LEFT)
        else:
            derivatives.append(derivative)
    return derivatives


@lru_cache()
def get_lsf_derivative_indices(n_samples: int, derivative: Derivative) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the left and right indices for estimating finite difference derivatives in an unmasked LSF
    :param n_samples: The LSF number of samples
    :param derivative: The desired type of finite difference derivative (can be different at interval boundaries)
    :return: The left and right finite difference derivative indices for each sample
    """
    derivatives = get_lsf_derivatives(n_samples, derivative)
    left_indices = []
    right_indices = []
    for i in range(n_samples):
        left_indices.append(i + derivatives[i].value[0])
        right_indices.append(i + derivatives[i].value[1])
    return np.array(left_indices, dtype=int), np.array(right_indices, dtype=int)


def get_lsf_derivative(lsf: np.ndarray, derivative: Derivative) -> np.ndarray:
    """
    Estimate the derivatives for a given unmasked LSF
    :param lsf: The input LSF
    :param derivative: The finite difference derivative type
    :return: The LSF derivatives
    """
    indices = get_lsf_derivative_indices(lsf.shape[0], derivative)
    return (lsf[indices[1]] - lsf[indices[0]]) / (indices[1] - indices[0])


def get_cramer_rao_lower_bound(lsf: np.ndarray, lsf_derivative: np.ndarray,
                               read_out_noise: float, background: float) -> float:
    """
    Get the Cramer-Rao lower bound for astrometric precision coresponding to a given unmasked LSF
    :param lsf: The input LSF (e-)
    :param lsf_derivative: The LSF finite difference derivative estimate (e-)
    :param read_out_noise: The detector read-out noise (e-)
    :param background: The additional subtracted image background (e-)
    :return: The Cramer-Rao lower bound for astrometric centroiding precision for the first and second indices (sample)
    """
    try:
        return 1 / math.sqrt(np.nansum(lsf_derivative ** 2 / (lsf + background + read_out_noise ** 2)))
    except ValueError:
        return math.nan


def get_psf_centroid_location_precision(
        psf: np.ndarray, read_out_noise: float, background: float, derivative: Derivative) -> tuple[float, float]:
    """
    Get the Cramer-Rao centroid location precision for a given input masked PSF
    :param psf: The 2D input PSF (e-)
    :param read_out_noise: The detector read-out noise (e-)
    :param background: The additional subtracted image background (e-)
    :param derivative: The finite difference derivative type. It will ignored (CENTER) for masked estimates
    :return: The Cramer-Rao lower bound for astrometric centroiding precision for the first and second indices (sample)
    """
    # Estimate derivatives from finite differences
    psf_derivative_first_index: np.ndarray
    psf_derivative_second_index: np.ndarray
    psf_derivative_first_index  = np.apply_along_axis(get_lsf_derivative, 0, psf, derivative)
    psf_derivative_second_index = np.apply_along_axis(get_lsf_derivative, 1, psf, derivative)

    # Flattened PSF and derivatives. Binning is applied if unmasked and collapse_to_psf is True
    psf_1d_first_index:             np.ndarray
    psf_1d_second_index:            np.ndarray
    psf_derivative_1d_first_index:  np.ndarray
    psf_derivative_1d_second_index: np.ndarray
    
    # 2D computation (i.e. no binning)
    psf_1d_first_index  = np.reshape(psf, -1)
    psf_1d_second_index = psf_1d_first_index
    psf_derivative_1d_first_index  = np.reshape(psf_derivative_first_index, -1)
    psf_derivative_1d_second_index = np.reshape(psf_derivative_second_index, -1)

    # Return output value
    precision_first_index  = get_cramer_rao_lower_bound(
        psf_1d_first_index,  psf_derivative_1d_first_index,  read_out_noise, background)
    precision_second_index = get_cramer_rao_lower_bound(
        psf_1d_second_index, psf_derivative_1d_second_index, read_out_noise, background)
    return precision_first_index, precision_second_index
