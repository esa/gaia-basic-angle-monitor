<!--
#  Copyright (c) European Space Agency, 2026.
#
#  This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#  is part of this source code package. No part of the package, including
#  this file, may be copied, modified, propagated, or distributed except according to
#  the terms contained in the file "LICENSE.txt".
-->

[![License: ESA permissive](https://img.shields.io/badge/ESA%20Public%20License-Permissive-blue.svg)](LICENSE.txt)

<img src="gaia_logo.png" alt="drawing" width="200"/>

# gaia-basic-angle-monitor

The `gaia-basic-angle-monitor` module is a companion to paper A. Mora et al. 2026 "Gaia Data Release 4: monitoring the Basic Angle", submitted to Astronomy & Astrophysics. It provides Python code to interpret and process ESA Gaia Data Release 4 ([Gaia DR4](https://www.cosmos.esa.int/web/gaia/data-release-4)) Basic Angle Monitor (BAM) data, contained in the Archive table `gaiadr4.bam_observation`.

## Features

This module is composed of two elements:

+ [bam_processing.py](bam_processing.py) the Python module
+ [bam_processing_tutorial.ipynb](bam_processing_tutorial.ipynb) a Jupyter notebook showcasing how to use the module. Among other things, it generates several plots from the reference paper.

Note only the code is provided, not a distribution package.

## Installation

This module requires **Python 3** and the following dependencies:

+ astropy
+ astroquery
+ pandas
+ pyarrow
+ scipy
+ jupyterlab
+ matplotlib

They can be installed using the [requirements.txt](requirements.txt) file within:

- A pip environment: `$ pip install -r requirements.txt`
- A conda environment: `$ conda install -r requirements.txt`

## Usage examples

Clone this repository, activate the pip or conda environment, open [bam_processing_tutorial.ipynb](bam_processing_tutorial.ipynb) within Jupyter lab, analyze it and execute it block by block. It needs [bam_processing.py](bam_processing.py) located in the same folder.

## Documentation

Please, look at the code (module and Jupyter notebook) inline documentation.


## Citation

If you make use of `gaia-basic-angle-monitor` in your research or otherwise, we would appreciate a citation of A. Mora et al. 2026 "Gaia Data Release 4: monitoring the Basic Angle", submitted to Astronomy & Astrophysics and an acknowledgement along the lines of: 

"This work made use of the `gaia-basic-angle-monitor` module that is described at https://github.com/esa/gaia-basic-angle-monitor".

More information on how to acknowledge Gaia resources is available at [Gaia credits and acknowledgements](https://www.cosmos.esa.int/web/gaia-users/credits).


## Acknowledgements

This code was written by A. Mora inspired by the Java code used in the Gaia DPAC reduction pipelines, also authored by him.


## License

The details of the license of this package can be found in the file [LICENSE.txt](LICENSE.txt).

[European Space Agency Public License (ESA-PL) Permissive – v2.5](https://essr.esa.int/license/european-space-agency-public-license-esa-pl-permissive-v2-5).
