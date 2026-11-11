.. _benchmarks:

===========================
Perfomance index benchmarks
===========================

.. image:: pw-perf-index.svg
.. image:: lcao-perf-index.svg
.. image:: fd-perf-index.svg

See :git:`gpaw/benchmark/performance_index.py`.

.. contents::


Test systems
============

.. csv-table::
    :file: systems.csv
    :header-rows: 1


Parameters
==========

* PBE

* k-point density: 5.0 Å

* 14 electron potential for Cr

* PW: 800 eV plane-wave cutoff

* LCAO: 0.15 Å grid-spacing and ``dzp`` basis sets

* FD: 0.15 Å grid-spacing

* default parameters for everything else
  (except for the :mol:`Au_309` cluster where a Fermi-Dirac smearing of
  width 0.1 eV is used)


PW-mode performance index
=========================

The total time for one material is the sum of two steps
(`t=\Delta t_1 + \Delta t_2`):

1) time for a complete SCF calculation
2) time for second SCF calculation after a small displacement
   of positions (or cell)

.. autofunction:: gpaw.benchmark.performance_index.score

.. image:: score.png


Results
=======

PW-mode results for latest version:

.. csv-table::
    :file: benchmark.csv
    :header-rows: 1


History
=======

2025, July
----------

* Initial run with 14 systems (score set to 100.0).
* Niflheim (``xeon24el8``, ``xeon40el8_clx``, ``xeon56``).
* Easy-build foss-2025b toolchain
  (Python-3.13.5, Numpy-2.3.2, Scipy-1.16.1, Libxc-7.0).


2025, November
--------------

* Added three more systems (``MnVS2-2M``, ``PtLi2O6-2M``, ``V3Cl6-2N``).
* Switched to :ref:`newgpaw`.


2025, November 26
-----------------

* Changed initial magnetic moments for ``MnVS2-2M`` from ``[2, 2, 0, 0]``
  to ``[2, -2, 0, 0]`` and rescaled timings.  See :mr:`3032`.

2025, December
--------------

* Added LCAO and FD results to the graphs.


2026, January
-------------

* Added two more systems (``ErGe-2M``, ``Fe8O8-3M``).


2026, April
-----------

* Added one more system: ``Mn2O2-3M``.
* Modified all the initial magnetic moments, s.t. the correct ground
  states are found.
* Modified expected timings, s.t. the PW score remains unchanged.


2026, August
------------

* Using old default for density convergence.


2026, October
-------------

* Using default for density convergence again.
* No longer using "Xeon40" nodes.
* Update reference timings to those from August 23, 2026, where the PW-score
  was 135.37.
* Using geometric mean for the score formula


2026, November
--------------

* Using "epyc96" instead of "xeon56" for ``Mo60S120-1`` system.  Rescaled
  the score to match old value.
* Add :mol:`Au_309` cluster.
