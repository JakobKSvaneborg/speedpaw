.. _elph:

========================
Electron-phonon coupling
========================

At the heart of the electron-phonon coupling is the calculation of the gradient of the effective potential, which is done using finite displacements just like the phonons. Those two calculations can run simultaneous, if the required set of parameters coincide. The electron-phonon matrix is quite sensitive to self-interaction of a displaced atom with its periodic images, so a sufficiently large supercell needs to be used. The (3x3x3) supercell used in this example is a bit too small. When using a supercell for the calculation you have to consider, that the atoms object needs to contain the primitive cell, not the supercell, while the parameters for the calculator object need to be good for the supercell, not the primitive cell. Convergence parameters and k-points need to be tuned to ensure convergence. (:git:`~doc/tutorialsexercises/vibrational/elph/effective_potential.py`)

.. literalinclude:: effective_potential.py

This script executes `2*3*N` displacements and saves the change in total energy and effective potential into a file cache in the directory `elph`.
The phonon/effective potential calculation can take quite some time, but can be distributed over several images. The :meth:`~gpaw.elph.DisplacementRunner` class is based on ASEs ``ase.phonon.Displacement`` class, which allows to select atoms to be displaced using the ``set_atoms`` function.

.. note::

    If you use the ``calculate_forces=True`` option, you can load the phonon part of the cache using ``Phonons(..., name='elph', center_refcell=True)``, with ``center_refcell=True`` being crucial. Else calculated phonon energies will be wrong, as ``ase.phonons.Phonons`` defaults to ``center_refcell=False``.


In the second step we map the gradient of the effective potential to the LCAO orbitals of the supercell (:git:`~doc/tutorialsexercises/vibrational/elph/supercell.py`).

.. literalinclude:: supercell.py

This does not require a full GPAW calculation and should not take too long. You need to specify two options as a dictonary, which will be used to create a GPAW object internally:  The size of the LCAO basis and the size of the k-point grid. The last line invokes the calculation of the supercell matrix, which is stored in the `supercell` file cache. It is also possible to pass a full GPAW calculator instead of a dictonary.

.. note::

    If you give a full GPAW calculator instead of a dictonary to ``calculate_supercell_matrix`` you need to consider a few things. ``calculate_supercell_matrix`` currently only works for k-point parallelization, so you need to include ``parallel={'domain': 1, 'band': 1}`` in your script. Also, the real space grids used in the finite displacement calculations needs to be the same as the one used in the supercell matrix calculation. If you use planewave mode for the finite displacement calculation you should set the required grid manually, for example by adding ``gpts=(nx, ny, nz)`` where ``nx, ny, nz`` need be substituted with the required number of grid points in each direction. You can use ``python3 -m gpaw.elph.gpts`` to get help with this.


After both calculations are finished the final electron-phonon matrix can be constructed. (:git:`~doc/tutorialsexercises/vibrational/elph/gmatrix.py`)

.. literalinclude:: gmatrix.py

For this we need to perform another ground state calculation
(:git:`~doc/tutorialsexercises/vibrational/elph/scf.py`) to obtain the wave
function used to project the electron-phonon coupling matrix into. The
electron-phonon matrix is computed for a list of **q** values, which need to
be commensurate with the **k**-point mesh chosen. The
``ElectronPhononMatrix`` class doesn't like parallelization so much and
should be done separately from the rest.


----------
Exercise
----------

The electron-phonon matrix can be used to extract deformation potentials.
As described in :ref:`elphtheory`, the coupling can be written as

.. math::

    g^l_{n_1n_2} = \sqrt{\frac{\hbar}{2 m_0 \omega_l}} M^l_{n_1n_2}

with a reference mass `m_0`. The coupling `g^l_{n_1n_2}` (in eV) does not
depend on `m_0`, but `M^l_{n_1n_2}` does:

* ``bloch_matrix(..., prefactor=True)`` returns `g^l_{n_1n_2}` in eV.
* ``bloch_matrix(..., prefactor=False)`` returns `M^l_{n_1n_2}` for
  `m_0` = 1 amu, in eV/(Å `\sqrt{\text{amu}}`).

Ref. [#Li2017]_ defines the optical deformation potential as `M^l_{n_1n_2}`
with the total mass of the unit cell `m_\text{cell}` as reference mass, in
eV/Å. It follows from the output of ``prefactor=False`` as

.. math::

    M^l_{n_1n_2}(m_\text{cell}) = \sqrt{m_\text{cell} / \text{amu}}\;
    M^l_{n_1n_2}(1\,\text{amu}) .

In the following, `M^l_{n_1n_2}` denotes this deformation potential.

At the valence band maximum of Si at `\Gamma`, both the three valence bands
and the three optical phonon modes at `\Gamma` are degenerate. The
individual matrix elements depend on the arbitrary choice of basis within
these degenerate subspaces and have no meaning on their own; only
combinations that are invariant under such rotations do. A suitable
measure is

.. math::

    D = \sqrt{\sum_{l n_1 n_2} \vert M^l_{n_1n_2} \vert^2} ,

summed over the three optical modes and the three valence bands. By
symmetry, the matrix
`A_{n_2n_2'} = \sum_{l n_1} (M^l_{n_1n_2})^* M^l_{n_1n_2'}` must be proportional
to the identity, which is a useful check of the calculation.

`D` contains all three optical modes and should therefore be larger than
the LO-only value `D_\text{tot} = 10.65` eV/Å of Ref. [#Li2017]_, which was
obtained close to, but not at, `\Gamma` and with a different lattice
constant. The individual matrix elements of about 3.6 eV/Å for the LO
mode next to `\Gamma` shown in Ref. [#Li2017]_ depend on the choice of
mode and band basis and cannot be compared to `D` directly.

Converge `D` with respect to the supercell size, **k**-points, grid spacing
and SCF convergence parameters.

----------
References
----------

.. [#Li2017] Z. Li, P. Graziosi, and N. Neophytou, "Deformation potential extraction and computationally efficient mobility calculations in silicon from first principles", Physical Review B 104, 195201 (2021)

