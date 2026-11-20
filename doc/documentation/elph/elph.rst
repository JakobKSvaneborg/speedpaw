.. _elphtheory:

===============================
Electron-Phonon Coupling Theory
===============================

Phonons can interact with the electrons in a variety of ways. For example, when an electron moves through the crystal, it can scatter off of a phonon, thereby transferring some of its energy to the lattice. Conversely, when a phonon vibrates, it can create an oscillating electric field that can interact with the electrons, inducing a change in their energies and momenta.
The coupling between electrons and lattice vibrations is responsible for a range of interesting and important phenomena, from electrical and thermal conductivity to superconductivity.

The first order electron-phonon coupling matrix `g_{mn}^\nu(\mathbf{k}, \mathbf{q})` couples the electronic states `m(\mathbf{k}+ \mathbf{q}),n(\mathbf{k})` via phonons `\nu` at wave vectors `\mathbf{q}` and frequencies `\omega_\nu`:[#Giustino2017]_

.. math::

    g_{mn}^\nu(\mathbf{k}, \mathbf{q}) = \sqrt{  \frac{\hbar}{2 m_0 \omega_\nu}} M_{mn}^\nu(\mathbf{k}, \mathbf{q}) .

with

.. math::

    M_{mn}^\nu(\mathbf{k}, \mathbf{q}) = \langle \psi_{m \mathbf{k}+ \mathbf{q}}  \vert \nabla_u V^{KS} \cdot \mathbf{e}_\nu \vert \psi_{n\mathbf{k}} \rangle.

Here `m_0` is the sum of the masses of all the atoms in the unit cell and `\nabla_u` denotes the gradient with respect to atomic displacements. For the three translational modes at `\vert \mathbf{q} \vert = 0` the matrix elements `g_{mn}^\nu = 0`, as a consequence of the acoustic sum rule.

--------------
Implementation
--------------

Within the PAW framework to Kohn-Sham potential can be split into a local part `V(\mathbf{r})` represented on a regular grid and a nonlocal part `\Delta H^a_{i_1 i_2}`:

.. math::

    V^{KS} = V + \Delta H^a_{i_1 i_2}.

In GPAW `\nabla_u V^{KS}(\mathbf{r})` is determined using the finite difference method in a supercell. The potential at the displaced coordinates is computed by the :meth:`~gpaw.elph.DisplacementRunner` class, which is based on ASEs ``ase.phonon.Displacement`` class. The central difference derivative with respect to the displacement of atom `b`, as evaluated in the :meth:`~gpaw.elph.Supercell` class, consists of four contributions:

.. math::

    \langle \psi_{i}  \vert \nabla_u V^{KS} \vert \psi_{j} \rangle =
    \langle \tilde \psi_{i}  \vert \nabla_u V(\mathbf{r}) \vert \tilde \psi_{j} \rangle +
    \sum_{a, i_1 i_2} \langle  \tilde \psi_{i} \vert \tilde p^a_{i_1} \rangle (\nabla_u \Delta H^a_{i_1 i_2}) \langle \tilde p^a_{i_2} \vert \tilde \psi_{j} \rangle +
    \sum_{i_1 i_2} \langle  \tilde \psi_{i} \vert \nabla_u  \tilde p^b_{i_1} \rangle \Delta H^b_{i_1 i_2} \langle \tilde p^b_{i_2} \vert \tilde \psi_{j} \rangle +
    \sum_{i_1 i_2} \langle  \tilde \psi_{i} \vert \tilde p^b_{i_1} \rangle \Delta H^b_{i_1 i_2} \langle \nabla_u \tilde p^b_{i_2} \vert \tilde \psi_{j} \rangle .

The change of the atomic Hamiltonians `\Delta H^a` has contributions from all atoms `a`, while only the projectors of the displaced atom `b` move, so the last two terms involve atom `b` only.

Here we do not project the derivatives onto electronic states, but onto LCAO orbitals `\Psi_{NM}`, where `N` denotes the cell index and `M` the orbital index. The supercell matrix is the real-space block in which both orbitals belong to the same copy of the supercell. It is obtained from the Bloch matrices of the supercell calculation as the average over its `\mathbf{k}`-points, i.e. the `\mathbf{R} = 0` term of the inverse Fourier transform:

.. math::

    \mathbf{g}_{\substack{N M\\ N^\prime M^\prime}}^{sc} = \frac{1}{N_\mathbf{k}} \sum_\mathbf{k} \langle \Psi_{NM}(\mathbf{k}) \vert \nabla_u V^{KS} \vert \Psi_{N^\prime M^\prime}(\mathbf{k}) \rangle
    = \mathrm{Re} \sum_{\mathbf{k}}{}^{'} \, w_\mathbf{k} \langle \Psi_{NM}(\mathbf{k}) \vert \nabla_u V^{KS} \vert \Psi_{N^\prime M^\prime}(\mathbf{k}) \rangle .

In the second form, `\sum'` runs over the k-points of the calculation, where only time-reversal symmetry may be used to keep one of each pair `\pm\mathbf{k}` (point-group symmetry is not allowed), and `w_\mathbf{k}` are their weights. It holds because the real-space matrix is real (non-collinear spins are not supported by the electron-phonon code), so the matrices at `\mathbf{k}` and `-\mathbf{k}` are complex conjugates. With a `\Gamma`-only supercell calculation the matrix elements between an orbital and the periodic images of another orbital are included as well.

Finally, the electron-phonon coupling matrix is obtained by projecting the supercell matrix into the primitive unit cell bands `m, n` and phonon modes `\nu` in :meth:`~gpaw.elph.ElectronPhononMatrix`:

.. math::

    M_{mn}^\nu(\mathbf{k}, \mathbf{q}) = \sum_{\substack{N M\\ N^\prime M^\prime}} C_{mM}^{\star}(\mathbf{k}+\mathbf{q}) \, C_{nM^\prime}(\mathbf{k}) \, e^{-2\pi i (\mathbf{k}+\mathbf{q})\cdot \mathbf{R}_N} e^{2\pi i \mathbf{k}\cdot \mathbf{R}_{N^\prime}} \, \mathbf{g}_{\substack{N M\\ N^\prime M^\prime}}^{sc} \cdot \mathbf{u}_{\mathbf{q} \nu},

where `C_{nM}(\mathbf{k})` are the LCAO coefficients of the Bloch states `\psi_{n\mathbf{k}} = \sum_{\mathbf{R}, M} e^{2\pi i \mathbf{k}\cdot\mathbf{R}} C_{nM}(\mathbf{k}) \Phi_M(\mathbf{r}-\mathbf{R})`, the lattice vectors `\mathbf{R}_N` are counted from the cell of the displaced atom, and `\mathbf{u}_{\mathbf{q} \nu}` are the mass-scaled phonon displacement vectors in the unit-cell convention: atom `a` in cell `L` is displaced along `\mathbf{u}_{\mathbf{q} \nu, a} e^{2\pi i \mathbf{q}\cdot\mathbf{R}_L}`. ASE versions newer than 3.29, which GPAW requires for this, return the eigenvectors with the phase `e^{2\pi i \mathbf{q}\cdot(\mathbf{R}_L + \boldsymbol{\tau}_a)}`, so they are multiplied by `e^{2\pi i \mathbf{q}\cdot\boldsymbol{\tau}_a}`, where `\boldsymbol{\tau}_a` is the scaled position of atom `a`.


Checkout :ref:`elph` for an example and exercise and :ref:`raman` and :ref:`elphraman` for an application.

----------
References
----------

.. [#Giustino2017] F. Giustino, "Electron-phonon interactions from first principles", Reviews of Modern Physics 89, 015003 (2017).


Code
====

.. autoclass:: gpaw.elph.DisplacementRunner
    :members:

.. autoclass:: gpaw.elph.Supercell
    :members:

.. autoclass:: gpaw.elph.ElectronPhononMatrix
    :members:
