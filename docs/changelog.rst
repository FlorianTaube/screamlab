=========
Changelog
=========

This page contains a summary of changes between the official screamlab releases. Only the biggest changes are listed here.

Version 0.3.4
=============
Released 2026-12-13
The following bugs have been fixed:

* Duplication of peak labels is no longer possible
* Divide-by-zero errors has been fixed.

Implemented functionalities:
* "satrec" (saturation recovery) option for experimental data fitting
* "spectra_selection": For Pseudo2D analysis -> Allows to select specific spectra for buildup analysis
* "var_peak_center": More control over fitting range of peak center parameter
* "global" fitting with Jacobian-accelerated optimization

Version 0.3.3
=============

Released 2026-03-06

The following bugs have been fixed:

* Importer are able to deal with time values given with 'm' and 'u' for milie and micro
* Importer automatically detects nucleus measured and adds this to labels in plots

Version 0.3.2
=============

Released 2026-02-06

The following bugs have been fixed:

* lmfit result files are saved again

Implemented functionalities:
* Fit experimental data to stretched exponential decay
* Fit experimental data to biexponential decay


Version 0.3.1
=============

Released 2026-02-05

The following bugs have been fixed:

* Independent fitter now fits each spectrum individually, speeding up calculation times
* Uses either trapz or trapezoid from NumPy, depending on the version

Implemented functionalities:
* Fit experimental data to exponential decay
* Import pseudo-2D NMR experiments from TopSpin files (may be buggy—please report any issues)

Version 0.3.0
=============

Released 2025-08-11

The following bugs have been fixed:

* Fixed issues in default option assignment
* Resolved error in reading the correct number of scans

Version 0.1.0
=============

Released 2025-08-05

* First public pre-release on Zenodo

Version 0.1.0.rc1
=================

Released 2025-08-04

* First public pre-release on Zenodo

