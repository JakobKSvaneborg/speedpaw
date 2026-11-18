.. _ecosystem:

GPAW ecosystem
==============

This is a list of projects related to GPAW or using GPAW.  If you know of
a project which should be listed here, but isn’t, please open a merge
request adding link and descriptive paragraph.


Software using GPAW
-------------------

* `abTEM <https://github.com/abTEM/abTEM/pulls>`__.
  ``abTEM`` is the most widely used TEM/STEM simulation package, which
  directly interfaces with GPAW for all-electron electrostatic potentials and
  core ionization transition potentials.
  See examples for `ab initio potentials with GPAW <https://abtem.github.io/doc/user_guide/tutorials/charge_density.html>`__,
  and `core-loss filtered imaging <https://abtem.github.io/doc/user_guide/tutorials/core_loss.html>`__.

* `GPAW Viewer <https://gitlab.com/karstenwj/gpaw_viewer>`__.
  A browser-based viewer for GPAW output files.
  No installation required — just open the HTML file in your browser.

* `Nanoworks <https://nanoworks.readthedocs.io/>`__.
  ``Nanoworks`` is a unified, high-level Python interface that orchestrates
  Density Functional Theory (using GPAW), Molecular-Dynamics (MD), and modern
  machine-learning (ML) potentials to simplify advanced materials simulations.
  The project is the successor to ``gpaw-tools`` and provides dedicated
  solver commands for conventional DFT, MD and ML workflows that use input files.

* `rhodent <https://rhodent.materialsmodeling.org/>`__.
  ``rhodent`` allows one to analyze hot-carrier distributions based
  on input from real-time time-dependent density functional theory simulations.

* `Wannier Berri <https://wannier-berri.org/>`__.
  Calculate different properties by means of Wannier interpolation:
  Berry curvature, orbital moment and derived properties.
  See examples for
  `diamond <https://github.com/wannier-berri/WannierBerri-tutorial/tree/
  main/tutorials/8_GPAW/1.diamond/diamond.ipynb>`__,
  `Fe <https://github.com/wannier-berri/WannierBerri-tutorial/tree/
  main/tutorials/8_GPAW/2.Fe/bccFe.ipynb>`__ and
  `MnTe <https://github.com/wannier-berri/WannierBerri-tutorial/tree/
  main/tutorials/8_GPAW/3.MnTe/mnte.ipynb>`__.


Databases of calculations done with GPAW
----------------------------------------

* `2DHub.org <https://2dhub.org/>`__.
  2DHub provides access to a curated set of open databases and software
  tools for two-dimensional materials science.

* `CMR <https://cmr.fysik.dtu.dk/>`__.  Computational materials repository
  is a collection of data calculated using GPAW.
