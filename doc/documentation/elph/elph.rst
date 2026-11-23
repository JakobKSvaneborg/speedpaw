.. _elphtheory:

===============================
Electron-Phonon Coupling Theory
===============================

Phonons can interact with the electrons in a variety of ways. For example, when an electron moves through the crystal, it can scatter off of a phonon, thereby transferring some of its energy to the lattice. Conversely, when a phonon vibrates, it can create an oscillating electric field that can interact with the electrons, inducing a change in their energies and momenta.
The coupling between electrons and lattice vibrations is responsible for a range of interesting and important phenomena, from electrical and thermal conductivity to superconductivity.

The first order electron-phonon coupling matrix `g_{n_1n_2}^l(\mathbf{k}, \mathbf{q})` describes the coupling between the electronic states `\psi_{n_1}(\mathbf{k}+ \mathbf{q})` and `\psi_{n_2}(\mathbf{k})` through a phonon with mode index `l` at wave vector `\mathbf{q}` and frequency `\omega_l(\mathbf{q})`:[#Giustino2017]_

.. math::

    g_{n_1n_2}^l(\mathbf{k}, \mathbf{q}) = \sqrt{  \frac{\hbar}{2 m_0 \omega_l(\mathbf{q})}} M_{n_1n_2}^l(\mathbf{k}, \mathbf{q}) ,

with

.. math::

    M_{n_1n_2}^l(\mathbf{k}, \mathbf{q}) = \sum_{av} \sqrt{\frac{m_0}{m_a}}\, e_{av}^l(\mathbf{q})\,
    \langle \psi_{n_1 \mathbf{k}+ \mathbf{q}}  \vert \partial_{\mathbf{q}, av} V_\mathrm{KS} \vert \psi_{n_2\mathbf{k}} \rangle ,
    \qquad
    \partial_{\mathbf{q}, av} V_\mathrm{KS} = \sum_N e^{2\pi i \mathbf{q} \cdot \mathbf{R}_N} \frac{\partial V_\mathrm{KS}}{\partial u_{Nav}} .

Here `e^l_{av}(\mathbf{q})` are the normalised eigenvectors of the dynamical matrix, `m_a` the mass of atom `a`, `u_{Nav}` the displacement of atom `a` in cell `N` in Cartesian direction `v`, and the Bloch states are normalised in the unit cell. Wave vectors are given in units of the reciprocal lattice vectors and lattice vectors `\mathbf{R}_N` in units of the cell vectors. `m_0` is an arbitrary reference mass: `g` does not depend on it, but the bare matrix `M` does. GPAW uses `m_0` = 1 amu, consistent with the mass-scaled eigenvectors `e / \sqrt{m_a}` of ASE, so that the bare matrix (``prefactor=False``) is in units of eV/(Å `\sqrt{\text{amu}}`). Other choices in the literature, e.g. the total mass of the unit cell, follow by multiplying with `\sqrt{m_0 / \text{amu}}`.

By the acoustic sum rule, `g` vanishes for the three translational modes at `\mathbf{q}` equivalent to `\Gamma`. With ``accoustic=True`` (default) these modes are identified by their overlap with rigid translations and set to zero; this is not possible if only a subset of atoms is displaced. Modes with imaginary frequencies give nan when the prefactor is applied.

--------------
Implementation
--------------

Within the PAW framework the Kohn-Sham potential can be split into a local part `V(\mathbf{r})` represented on a regular grid and a nonlocal part `\Delta H^a_{i_1 i_2}`:

.. math::

    V_\mathrm{KS} = V + \Delta H^a_{i_1 i_2}.

In GPAW `\nabla_u V_\mathrm{KS}(\mathbf{r})` is determined using the finite difference method in a supercell. The potential at the displaced coordinates is computed by the :meth:`~gpaw.elph.DisplacementRunner` class, which is based on ASEs ``ase.phonon.Displacement`` class. The central difference derivative with respect to the displacement of atom `b`, as evaluated in the :meth:`~gpaw.elph.Supercell` class, consists of four contributions:

.. math::

    \langle \psi_{i}  \vert \nabla_u V_\mathrm{KS} \vert \psi_{j} \rangle =
    \langle \tilde \psi_{i}  \vert \nabla_u V(\mathbf{r}) \vert \tilde \psi_{j} \rangle +
    \sum_{a, i_1 i_2} \langle  \tilde \psi_{i} \vert \tilde p^a_{i_1} \rangle (\nabla_u \Delta H^a_{i_1 i_2}) \langle \tilde p^a_{i_2} \vert \tilde \psi_{j} \rangle +
    \sum_{i_1 i_2} \langle  \tilde \psi_{i} \vert \nabla_u  \tilde p^b_{i_1} \rangle \Delta H^b_{i_1 i_2} \langle \tilde p^b_{i_2} \vert \tilde \psi_{j} \rangle +
    \sum_{i_1 i_2} \langle  \tilde \psi_{i} \vert \tilde p^b_{i_1} \rangle \Delta H^b_{i_1 i_2} \langle \nabla_u \tilde p^b_{i_2} \vert \tilde \psi_{j} \rangle .

The change of the atomic Hamiltonians `\Delta H^a` has contributions from all atoms `a`, while only the projectors of the displaced atom `b` move, so the last two terms involve atom `b` only.

Here we do not project the derivatives onto electronic states, but onto LCAO orbitals `\Phi_{NM}`, where `N` denotes the cell index and `M` the orbital index, and `\Phi_{NM}(\mathbf{k})` are their Bloch sums in the supercell calculation. The supercell matrix is the real-space block in which both orbitals belong to the same copy of the supercell. It is obtained from the Bloch matrices of the supercell calculation as the average over its `\mathbf{k}`-points, i.e. the `\mathbf{R} = 0` term of the inverse Fourier transform:

.. math::

    \mathbf{g}_{\substack{N M\\ N^\prime M^\prime}}^{sc} = \frac{1}{N_\mathbf{k}} \sum_\mathbf{k} \langle \Phi_{NM}(\mathbf{k}) \vert \nabla_u V_\mathrm{KS} \vert \Phi_{N^\prime M^\prime}(\mathbf{k}) \rangle
    = \mathrm{Re} \sum_{\mathbf{k}}{}^{'} \, w_\mathbf{k} \langle \Phi_{NM}(\mathbf{k}) \vert \nabla_u V_\mathrm{KS} \vert \Phi_{N^\prime M^\prime}(\mathbf{k}) \rangle .

In the second form, `\sum'` runs over the k-points of the calculation, where only time-reversal symmetry may be used to keep one of each pair `\pm\mathbf{k}` (point-group symmetry is not allowed), and `w_\mathbf{k}` are their weights. It holds because the real-space matrix is real (non-collinear spins are not supported by the electron-phonon code), so the matrices at `\mathbf{k}` and `-\mathbf{k}` are complex conjugates. With a `\Gamma`-only supercell calculation the matrix elements between an orbital and the periodic images of another orbital are included as well.

Finally, the electron-phonon coupling matrix is obtained by projecting the supercell matrix into the primitive unit cell bands `n_1, n_2` and phonon modes `l` in :meth:`~gpaw.elph.ElectronPhononMatrix`:

.. math::

    M_{n_1n_2}^l(\mathbf{k}, \mathbf{q}) = \sum_{\substack{N M\\ N^\prime M^\prime}} C_{n_1M}^{\star}(\mathbf{k}+\mathbf{q}) \, C_{n_2M^\prime}(\mathbf{k}) \, e^{-2\pi i (\mathbf{k}+\mathbf{q})\cdot \mathbf{R}_N} e^{2\pi i \mathbf{k}\cdot \mathbf{R}_{N^\prime}} \, \mathbf{g}_{\substack{N M\\ N^\prime M^\prime}}^{sc} \cdot \mathbf{u}_{\mathbf{q} l},

where `C_{nM}(\mathbf{k})` are the LCAO coefficients of the Bloch states `\psi_{n\mathbf{k}} = \sum_{\mathbf{R}, M} e^{2\pi i \mathbf{k}\cdot\mathbf{R}} C_{nM}(\mathbf{k}) \Phi_M(\mathbf{r}-\mathbf{R})`\ [#blochphase]_, the lattice vectors `\mathbf{R}_N` are counted from the cell of the displaced atom, and `\mathbf{u}_{\mathbf{q} l}` are the mass-scaled phonon displacement vectors in the unit-cell convention: atom `a` in cell `N` is displaced along `\mathbf{u}_{\mathbf{q} l, a} e^{2\pi i \mathbf{q}\cdot\mathbf{R}_N}`. ASE versions newer than 3.29, which GPAW requires for this, return the eigenvectors with the phase `e^{2\pi i \mathbf{q}\cdot(\mathbf{R}_N + \boldsymbol{\tau}_a)}`, so they are multiplied by `e^{2\pi i \mathbf{q}\cdot\boldsymbol{\tau}_a}`, where `\boldsymbol{\tau}_a` is the scaled position of atom `a`.


Checkout :ref:`elph` for an example and exercise and :ref:`raman` and :ref:`elphraman` for an application.

----------
References
----------

.. [#Giustino2017] F. Giustino, "Electron-phonon interactions from first principles", Reviews of Modern Physics 89, 015003 (2017).

.. [#blochphase] In GPAW, the image of a basis function displaced by ``sdisp`` `= -\mathbf{R}` carries the phase ``conj(phase_qW)`` with ``phase_qW`` `= e^{2\pi i \mathbf{k}\cdot \texttt{sdisp}}`, see :git:`gpaw/lfc.py` and ``lcao_to_grid`` in :git:`c/lfc.cpp`.


Code
====

.. autoclass:: gpaw.elph.DisplacementRunner
    :members:

.. autoclass:: gpaw.elph.Supercell
    :members:

.. autoclass:: gpaw.elph.ElectronPhononMatrix
    :members:
