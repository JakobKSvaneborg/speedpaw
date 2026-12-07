"""Gather and scatter homogeneous PAW XC tensor batches."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.gpu import as_np, cpupy, cupy_is_fake
from gpaw.sphere.lebedev import weight_n
from gpaw.utilities import pack_hermitian, unpack_hermitian


class PAWXCBatch:
    """One shape-compatible collection of PAW XC tensor inputs."""
    def __init__(self, c_a, D_asii, V_aL, setups, functional):
        self.functional = functional

        xp = D_asii.layout.xp
        self.xp = xp
        nspins = D_asii.mydims[0]
        self.spinpol = nspins == 2
        self.atom_indices = c_a
        if V_aL is None:
            self.V_aL = None
        else:
            self.V_aL = (xp.stack([V_aL[c] for c in c_a]) if c_a
                         else xp.empty((0, 0), dtype=float))
        D_asii_range = {a[0]: (a[1], a[2]) for a in D_asii.layout.myindices}
        self._layout_myindices = tuple(D_asii.layout.myindices)
        atom_ranges = [D_asii_range[c] for c in c_a]
        if atom_ranges and all(
                atom_ranges[k][1] == atom_ranges[k + 1][0]
                for k in range(len(atom_ranges) - 1)):
            self._dH_contig_slice: slice | None = slice(
                atom_ranges[0][0], atom_ranges[-1][1])
        else:
            self._dH_contig_slice = None

        # Construct indices
        D_saii = D_asii.data
        setup = setups[c_a[0]]
        self.setup = setup
        D_indices_aii = xp.empty((len(c_a), setup.ni, setup.ni), dtype=int)
        for D_index_ii, c in zip(D_indices_aii, c_a):
            D_index_ii[:] = xp.arange(D_asii_range[c][0],
                                      D_asii_range[c][1]).reshape(
                                          (setup.ni, setup.ni))
        self.D_indices_ap = pack_hermitian(D_indices_aii, xp=self.xp)
        diag_p = self.xp.eye(setup.ni, dtype=bool)[
            self.xp.triu_indices(setup.ni)]
        self.nondiag_p = self.xp.where(~diag_p)[0]

        # Construct arrays
        self.density_sap = D_saii.real[:, self.D_indices_ap]
        self.density_sap[..., self.nondiag_p] *= 2
        self.gradient_sap = xp.zeros_like(self.density_sap)

        xcc = setup.xc_correction

        if xcc is not None:
            rgd = xcc.rgd
            ng = xcc.ng
            self.basis_pqL = xp.asarray(xcc.B_pqL)
            self.ae_radial_qg = xp.asarray(xcc.n_qg)
            self.pseudo_radial_qg = xp.asarray(xcc.nt_qg)
            self.nc_g = xp.asarray(xcc.nc_g)
            self.nct_g = xp.asarray(xcc.nct_g)
            self.nc0_sg = xp.empty_like(self.nc_g, shape=(nspins, ng))
            self.nct0_sg = xp.empty_like(self.nct_g, shape=(nspins, ng))

            self.nc0_sg[:] = xp.sqrt(4 * xp.pi) / nspins * self.nc_g
            self.nct0_sg[:] = xp.sqrt(4 * xp.pi) / nspins * self.nct_g

            if xcc.nc_corehole_g is not None and self.spinpol:
                self.nc0_sg += 0.5 * xp.sqrt(4 * xp.pi) \
                    * xp.asarray(xcc.nc_corehole_g[None, :]) \
                    * xp.array([-1, 1])[:, None]

            self.angular_nL = xp.asarray(xcc.Y_nL)
            self.angular_weight_n = xp.asarray(weight_n)

            self.radial_weight_g = xp.asarray(rgd.dv_g)
            self.reference_energy = xp.asarray(xcc.e_xc0)

        self.K_p = xp.asarray(setup.K_p)
        self.M_p = xp.asarray(setup.M_p)
        self.MB_p = xp.asarray(setup.MB_p)
        self.M_pp = xp.asarray(setup.M_pp)
        self.Delta_pL = xp.asarray(setup.Delta_pL)

    def set_density(self, D_asii, V_aL):
        D_saii = D_asii.data.real
        self.density_sap = D_saii[:, self.D_indices_ap]
        self.density_sap[..., self.nondiag_p] *= 2
        self.gradient_sap[:] = 0
        if V_aL is None:
            self.V_aL = None
        else:
            self.V_aL = (
                self.xp.stack([V_aL[c] for c in self.atom_indices])
                if self.atom_indices
                else self.xp.empty((0, 0), dtype=float))

    def evaluate(self):
        if self.setup.xc_correction is None:
            return self.xp.zeros(len(self.atom_indices)), self.gradient_sap

    def unpack(self):
        setup = self.setup
        D_ap = self.density_sap.sum(axis=0)
        D_Mpp = D_ap @ self.M_pp.T
        dH_ap = (self.K_p + self.M_p +
                 self.MB_p + 2.0 * D_Mpp +
                 self.V_aL @ self.Delta_pL.T)
        ekin_a = D_ap @ self.K_p + setup.Kc
        e0_a = setup.MB + D_ap @ self.MB_p
        ecou_a = setup.M + (D_ap * (self.M_p + D_Mpp)).sum(axis=1)
        return as_np(ekin_a), as_np(e0_a), as_np(ecou_a), dH_ap

    def unpack_device(self, energies, gradients, dH_asii, e_dev) -> None:
        """Assemble dH_asii and accumulate PAW energies on-device."""
        setup = self.setup
        xp = self.xp
        natoms = len(self.atom_indices)
        D_ap = self.density_sap.sum(axis=0)
        D_Mpp = D_ap @ self.M_pp.T
        dH_ap = (self.K_p + self.M_p +
                 self.MB_p + 2.0 * D_Mpp +
                 self.V_aL @ self.Delta_pL.T)
        gradients += dH_ap

        # Packed-Hermitian contraction matches sum_{i,j} Re(D_{ij}) * dH_{ij}
        # because density_sap already carries the factor of 2 on off-diagonals.
        ekin_sum = ((D_ap @ self.K_p).sum() + natoms * setup.Kc
                    - (self.density_sap * gradients).sum())
        ecou_sum = natoms * setup.M + (D_ap * (self.M_p + D_Mpp)).sum()
        e0_sum = natoms * setup.MB + (D_ap @ self.MB_p).sum()
        exc_sum = energies.sum()

        e_dev[0] += ekin_sum
        e_dev[1] += ecou_sum
        e_dev[2] += e0_sum
        e_dev[3] += exc_sum

        gradients_saii = unpack_hermitian(gradients, xp=xp)
        if (self._dH_contig_slice is not None
                and dH_asii.data.dtype == gradients_saii.dtype
                and tuple(dH_asii.layout.myindices) == self._layout_myindices):
            dH_asii.data[:, self._dH_contig_slice] = gradients_saii.reshape(
                (gradients_saii.shape[0], -1))
        else:
            for position, atom in enumerate(self.atom_indices):
                dH_asii[atom][:] = gradients_saii[:, position]


def _evaluate_lda_gpu_fallback(kernel, density_sx, potential_sx, energy_x):
    """Evaluate non-PW92 LDA kernels on GPU via LibXC GPU or CPU staging."""
    if getattr(kernel, 'gpu_available', False):
        kernel.calculate_gpu(energy_x, density_sx, potential_sx)
        return
    e_cpu = np.empty(energy_x.shape, dtype=energy_x.dtype)
    v_cpu = np.zeros(potential_sx.shape, dtype=potential_sx.dtype)
    kernel.calculate(e_cpu, as_np(density_sx), v_cpu)
    energy_x.set(e_cpu)
    potential_sx.set(v_cpu)


def pack_xc_batches(D_asii, V_aL, setups, *, functional,
                    max_batch_size: int = 32) -> list[PAWXCBatch]:
    """Group local atoms by tensor shape and gather their input arrays."""
    from gpaw.xc.libvdwxc import VDWXC

    myid_a = {ind: setups.id_a[ind] for ind in D_asii.layout.atomdist.indices}
    atoms_batch: dict[int, list[Any]] = {}
    for a, id in myid_a.items():
        atoms_batch.setdefault(id, []).append(a)

    xc = getattr(functional, 'xc', None)
    xc_base = xc.semilocal_xc if isinstance(xc, VDWXC) else xc
    xc_type = getattr(xc_base, 'type', None) or getattr(
        functional, 'type', None)
    if xc_type is None:
        if functional.name == 'LDA':
            xc_type = 'LDA'
        elif functional.name == 'PBE':
            xc_type = 'GGA'

    cls: type[PAWXCBatch]
    if xc_type == 'LDA':
        from gpaw.new.xc.lda_xc_batch import LDAXCCorrection as cls
    elif xc_type == 'GGA':
        from gpaw.new.xc.gga_xc_batch import GGAXCCorrection as cls
    elif xc_type == 'MGGA':
        from gpaw.new.xc.mgga_xc_batch import MGGAXCCorrection as cls
    else:
        raise ValueError(
            f'Unsupported XC functional for PAW batching: '
            f'{functional.name} (type={xc_type})')

    xp = D_asii.layout.xp
    custom_lda_gpu = (xc_type == 'LDA' and xp is not np and xp is not cpupy
                      and not cupy_is_fake and functional.name != 'LDA'
                      and xc_base is not None)

    batches = []
    for a_a in atoms_batch.values():
        for start in range(0, len(a_a), max_batch_size):
            batch = cls(a_a[start:start + max_batch_size],
                        D_asii, V_aL, setups, functional=functional)
            if custom_lda_gpu:
                batch.evaluate_xc = partial(
                    _evaluate_lda_gpu_fallback, xc_base.kernel)
            batches.append(batch)
    return batches


def unpack_xc_batches(batches, results) -> dict[int, dict[str, Any]]:
    """Unpack xc batch energies and gradients into atom-indexed mappings."""
    corr_a = {}

    for batch, (energies, gradients) in zip(batches, results, strict=True):
        ekin_a, e0_a, ecou_a, dH_ap = batch.unpack()

        exc_a = as_np(energies)
        gradients += dH_ap
        gradients_saii = unpack_hermitian(gradients, xp=batch.xp)
        for position, atom in enumerate(batch.atom_indices):
            corr_a[atom] = {'e_xc': float(exc_a[position]),
                            'e_kin': float(ekin_a[position]),
                            'e_0': float(e0_a[position]),
                            'e_cou': float(ecou_a[position]),
                            'e_soc': float(0),
                            'gradient_sp': gradients[:, position],
                            'gradient_sii': gradients_saii[:, position]}
    return corr_a


def unpack_xc_batches_device(batches, results, dH_asii) -> np.ndarray:
    """Assemble dH_asii and reduce PAW energies on-device with one host sync.

    Returns a 4-element host ``float64`` array
    ``[e_kin, e_coulomb, e_zero, e_xc]`` for the local rank.
    """
    xp = dH_asii.layout.xp
    if not batches:
        return np.zeros(4, dtype=np.float64)
    e_dev = xp.zeros(4, dtype=np.float64)
    for batch, (energies, gradients) in zip(batches, results, strict=True):
        batch.unpack_device(energies, gradients, dH_asii, e_dev)
    return np.asarray(as_np(e_dev), dtype=np.float64)


def plan_paw_xc_load_balance(setups, owner_a: np.ndarray,
                             nspins: int, comm_size: int) -> np.ndarray | None:
    """Return a deterministic balanced helper-rank assignment, or None.

    Uses zero MPI communication because ``setups`` and ``owner_a`` are
    replicated across all ranks of the domain communicator.
    """
    natoms = len(setups)
    if comm_size <= 1 or natoms < 2:
        return None
    w_a = np.zeros(natoms, dtype=np.int64)
    for a, setup in enumerate(setups):
        xcc = setup.xc_correction
        if xcc is not None:
            w_a[a] = int(xcc.Y_nL.shape[0]) * int(xcc.ng) * int(nspins)
    total_work = int(w_a.sum())
    if total_work == 0:
        return None

    work_r = np.zeros(comm_size, dtype=np.int64)
    np.add.at(work_r, owner_a, w_a)
    max_work = int(work_r.max())
    min_work = int(work_r.min())
    avg_work = total_work / float(comm_size)

    # Preserve local execution when PAW XC work is small or already balanced:
    if max_work < 8000 or max_work <= 1.25 * avg_work or (
            max_work - min_work) < 4000:
        return None

    helper_a = owner_a.copy()
    load_r = np.zeros(comm_size, dtype=np.int64)
    active = [a for a in range(natoms) if w_a[a] > 0]
    active.sort(key=lambda a: (-int(w_a[a]), repr(setups.id_a[a]), a))
    for a in active:
        min_load = int(load_r.min())
        owner = int(owner_a[a])
        if load_r[owner] == min_load:
            dst = owner
        else:
            dst = int(np.argmin(load_r))
        helper_a[a] = dst
        load_r[dst] += w_a[a]

    new_max = int(load_r.max())
    if new_max >= 0.85 * max_work:
        return None
    return helper_a


def evaluate_paw_xc_load_balanced(batches, D_asii, setups, functional, comm):
    """Evaluate CPU PAW XC batches with deterministic MPI load balancing.

    Returns ``results`` matching ``[batch.evaluate() for batch in batches]``,
    or ``None`` if load balancing is not worthwhile.
    """
    if D_asii.layout.xp is not np or comm is None or comm.size <= 1:
        return None
    atomdist = D_asii.layout.atomdist
    if atomdist.comm.size != comm.size or atomdist.comm.rank != comm.rank:
        return None

    nspins = int(D_asii.mydims[0])
    owner_a = np.asarray(atomdist.rank_a, dtype=np.int64)
    helper_a = plan_paw_xc_load_balance(setups, owner_a, nspins, comm.size)
    if helper_a is None:
        return None

    my_rank = int(comm.rank)
    send_to: dict[int, list[int]] = {}
    recv_from: dict[int, list[int]] = {}
    stay_local: list[int] = []
    for a in range(len(setups)):
        own = int(owner_a[a])
        hlp = int(helper_a[a])
        if own == my_rank and hlp == my_rank:
            stay_local.append(a)
        elif own == my_rank:
            send_to.setdefault(hlp, []).append(a)
        elif hlp == my_rank:
            recv_from.setdefault(own, []).append(a)

    # Phase 1: send D_sii.real from atom owners to assigned helper ranks
    reqs = []
    recv_d_bufs: dict[int, np.ndarray] = {}
    for src in sorted(recv_from):
        n_el = sum(nspins * setups[a].ni * setups[a].ni
                   for a in recv_from[src])
        rbuf = np.empty(n_el, dtype=np.float64)
        recv_d_bufs[src] = rbuf
        reqs.append(comm.receive(rbuf, src, tag=7100, block=False))

    send_d_bufs: list[np.ndarray] = []
    for dst in sorted(send_to):
        atoms_dst = send_to[dst]
        n_el = sum(nspins * setups[a].ni * setups[a].ni for a in atoms_dst)
        sbuf = np.empty(n_el, dtype=np.float64)
        pos = 0
        for a in atoms_dst:
            d_arr = np.ascontiguousarray(D_asii[a].real, dtype=np.float64)
            sz = d_arr.size
            sbuf[pos:pos + sz] = d_arr.ravel()
            pos += sz
        send_d_bufs.append(sbuf)
        reqs.append(comm.send(sbuf, dst, tag=7100, block=False))

    if reqs:
        comm.waitall(reqs)

    # Phase 2: build/reuse helper batches and run exact batch.evaluate()
    helper_atomdist = AtomDistribution(helper_a, comm)
    helper_layout = AtomArraysLayout(
        [(s.ni, s.ni) for s in setups],
        helper_atomdist,
        dtype=np.float64,
        xp=np)
    D_helper = helper_layout.empty(nspins)
    for a in stay_local:
        D_helper[a][:] = D_asii[a].real
    for src, atoms_src in recv_from.items():
        rbuf = recv_d_bufs[src]
        pos = 0
        for a in atoms_src:
            ni = setups[a].ni
            sz = nspins * ni * ni
            D_helper[a][:] = rbuf[pos:pos + sz].reshape((nspins, ni, ni))
            pos += sz

    lb_key = (nspins, helper_a.tobytes(), tuple(id(s) for s in setups))
    if (getattr(functional, '_paw_xc_lb_key', None) == lb_key
            and getattr(functional, '_paw_xc_lb_batches', None) is not None):
        helper_batches = functional._paw_xc_lb_batches
        for batch in helper_batches:
            batch.set_density(D_helper, None)
    else:
        helper_batches = pack_xc_batches(
            D_helper, None, setups, functional=functional)
        functional._paw_xc_lb_batches = helper_batches
        functional._paw_xc_lb_key = lb_key

    eval_by_atom: dict[int, tuple[float, np.ndarray]] = {}
    for batch in helper_batches:
        e_a, g_sap = batch.evaluate()
        for pos, atom in enumerate(batch.atom_indices):
            eval_by_atom[atom] = (float(e_a[pos]), g_sap[:, pos, :])

    # Phase 3: return (e_xc, gradient_sp) from helpers back to atom owners
    reqs = []
    recv_res_bufs: dict[int, np.ndarray] = {}
    for dst in sorted(send_to):
        n_el = sum(1 + nspins * (setups[a].ni * (setups[a].ni + 1) // 2)
                   for a in send_to[dst])
        rbuf = np.empty(n_el, dtype=np.float64)
        recv_res_bufs[dst] = rbuf
        reqs.append(comm.receive(rbuf, dst, tag=7200, block=False))

    send_res_bufs: list[np.ndarray] = []
    for src in sorted(recv_from):
        atoms_src = recv_from[src]
        n_el = sum(1 + nspins * (setups[a].ni * (setups[a].ni + 1) // 2)
                   for a in atoms_src)
        sbuf = np.empty(n_el, dtype=np.float64)
        pos = 0
        for a in atoms_src:
            e_val, g_sp = eval_by_atom[a]
            sbuf[pos] = e_val
            pos += 1
            sz = g_sp.size
            sbuf[pos:pos + sz] = np.ascontiguousarray(
                g_sp, dtype=np.float64).ravel()
            pos += sz
        send_res_bufs.append(sbuf)
        reqs.append(comm.send(sbuf, src, tag=7200, block=False))

    if reqs:
        comm.waitall(reqs)

    for dst, atoms_dst in send_to.items():
        rbuf = recv_res_bufs[dst]
        pos = 0
        for a in atoms_dst:
            np_packed = setups[a].ni * (setups[a].ni + 1) // 2
            e_val = float(rbuf[pos])
            pos += 1
            sz = nspins * np_packed
            g_sp = rbuf[pos:pos + sz].reshape((nspins, np_packed)).copy()
            pos += sz
            eval_by_atom[a] = (e_val, g_sp)

    # Phase 4: populate owner batch results in exact native order
    results = []
    for batch in batches:
        e_a = np.empty(len(batch.atom_indices), dtype=np.float64)
        for pos, atom in enumerate(batch.atom_indices):
            e_val, g_sp = eval_by_atom[atom]
            e_a[pos] = e_val
            batch.gradient_sap[:, pos, :] = g_sp
        results.append((e_a, batch.gradient_sap))
    return results
