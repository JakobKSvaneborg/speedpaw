import numpy as np

from gpaw.core import PWDesc
from gpaw.core.uniform_grid import _pw_to_ug_distributed
from gpaw.fftw import ESTIMATE
from gpaw.gpu import as_np
from gpaw.mpi import broadcast_float
from gpaw.new import spinsum, trace, zips
from gpaw.new.pot_calc import PotentialCalculator
from gpaw.new.pw.paw_poisson import SlowPAWPoissonSolver
from gpaw.new.pw.poisson import PWPoissonSolver
from gpaw.new.pw.stress import calculate_stress
from gpaw.setup import Setups


class PlaneWavePotentialCalculator(PotentialCalculator):
    def __init__(self,
                 grid,
                 fine_grid,
                 pw: PWDesc,
                 setups: Setups,
                 xc,
                 poisson_solver,
                 *,
                 relpos_ac,
                 atomdist,
                 wf_grid,  # grid for wave functions
                 wf_atomdist,  # atom-distribution for wave functions
                 kpt_band_comm,  # complementary comm for wave functions
                 extensions,
                 soc=False,
                 xp=np):
        """PW-mode potential calculator.

        The distribution of the density is described by grid, fine_grid,
        pw and atomsdist.

        The wave functions are distributes via wf_grid and wf_atomdist.
        """
        self.xp = xp
        self.pw = pw
        super().__init__(xc, poisson_solver, setups,
                         relpos_ac=relpos_ac,
                         extensions=extensions,
                         grid=grid,
                         wf_grid=wf_grid,
                         wf_atomdist=wf_atomdist,
                         kpt_band_comm=kpt_band_comm,
                         soc=soc)

        self.vbar_ag = setups.create_local_potentials(
            pw, relpos_ac, atomdist, xp)

        self.fftplan = grid.fft_plans(xp=xp)
        self.fftplan2 = fine_grid.fft_plans(flags=ESTIMATE, xp=xp)

        self.grid = grid
        self.fine_grid = fine_grid

        self.vbar_g = pw.zeros(xp=xp)
        self.vbar_ag.add_to(self.vbar_g)
        self.vbar0_g = self.vbar_g.gather()

        # For forces and stress:
        self._nt_g = None
        self._vt_g = None
        self._dedtaut_g = None
        self._energy_pair_dev = None

    def interpolate(self, a_R, a_r=None):
        return a_R.interpolate(plan1=self.fftplan, plan2=self.fftplan2,
                               grid=self.fine_grid, out=a_r)

    def restrict(self, a_r, a_R=None):
        return a_r.fft_restrict(self.fftplan2, self.fftplan,
                                grid=self.grid, out=a_R)

    def _interpolate_density(self, nt_sR):
        nt_sr = self.fine_grid.empty(nt_sR.dims, xp=self.xp)
        pw = self.vbar_g.desc

        if pw.comm.rank == 0:
            pw0 = self.poisson_solver.pwg0
            indices = self.xp.asarray(pw0.indices(self.fftplan.shape))
            nt0_g = pw0.zeros(xp=self.xp)
        else:
            nt0_g = None

        ndensities = nt_sR.dims[0] % 3
        for spin, (nt_R, nt_r) in enumerate(zips(nt_sR, nt_sr)):
            self.interpolate(nt_R, nt_r)
            if spin < ndensities and pw.comm.rank == 0:
                nt0_g.data += self.xp.asarray(
                    self.fftplan.tmp_Q.ravel()[indices])

        return nt_sr, nt0_g

    def _interpolate_density_distributed(self, nt_sR):
        nt_sr = self.fine_grid.empty(nt_sR.dims, xp=self.xp)
        pw = self.vbar_g.desc
        nt_g = pw.zeros(xp=self.xp)
        ndensities = nt_sR.dims[0] % 3
        for spin, (nt_R, nt_r) in enumerate(zips(nt_sR, nt_sr)):
            nt_R.interpolate(
                plan1=None, plan2=None, grid=self.fine_grid, out=nt_r,
                pw_out=nt_g if spin < ndensities else None)
        return nt_sr, nt_g

    def _interpolate_and_calculate_xc(self, xc, density):
        nt_sr, nt0_g = self._interpolate_density(density.nt_sR)

        if density.taut_sR is not None:
            taut_sr = self.interpolate(density.taut_sR)
        else:
            taut_sr = None

        e_xc, vxct_sr, dedtaut_sr = xc.calculate(nt_sr, taut_sr)

        return nt_sr, nt0_g, taut_sr, e_xc, vxct_sr, dedtaut_sr

    def calculate_non_selfconsistent_exc(self, xc, density):
        _, _, _, e_xc, _, _ = self._interpolate_and_calculate_xc(xc, density)
        return e_xc

    @trace
    def calculate_pseudo_potential(self, density, vHt_h=None):
        pw = self.vbar_g.desc
        defer_gpu = (
            self.xp is not np and
            isinstance(self.poisson_solver, SlowPAWPoissonSolver) and
            type(self.poisson_solver.poisson_solver) is PWPoissonSolver)
        use_direct_dist = (
            pw.comm.size > 1 and
            not self.extensions and
            isinstance(self.poisson_solver, SlowPAWPoissonSolver) and
            type(self.poisson_solver.poisson_solver) is PWPoissonSolver and
            self.poisson_solver.poisson_solver.charge == 0.0 and
            density.nt_sR.desc.comm.size == pw.comm.size and
            not density.nt_sR.desc.zerobc_c.any() and
            not density.nt_sR.desc.kpt_c.any())

        if use_direct_dist:
            nt_sr, nt_g = self._interpolate_density_distributed(density.nt_sR)
            if density.taut_sR is not None:
                taut_sr = self.interpolate(density.taut_sR)
            else:
                taut_sr = None
            e_xc, vxct_sr, dedtaut_sr = self.xc.calculate(nt_sr, taut_sr)

            e_zero_dev = None
            if defer_gpu:
                e_zero_dev = self.vbar_g._integrate_array(nt_g)
            else:
                e_zero = float(self.vbar_g.integrate(nt_g))

            vt_g = self.vbar_g.copy()
            Q_aL = density.calculate_compensation_charge_coefficients()

            if defer_gpu:
                e_coulomb_dev, vHt_h, V_aL = (
                    self.poisson_solver._solve_distributed(
                        nt_g, Q_aL, vt_g, vHt_h, defer_energy=True))
            else:
                e_coulomb, vHt_h, V_aL = (
                    self.poisson_solver._solve_distributed(
                        nt_g, Q_aL, vt_g, vHt_h, defer_energy=False))

            vt_sR = density.nt_sR.new()
            _pw_to_ug_distributed(vt_g, vt_sR[0])
            if density.ndensities == 2:
                vt_sR.data[1] = vt_sR.data[0]
            vt_sR.data[density.ndensities:] = 0.0

            vtmp_R = vt_sR.desc.empty(xp=self.xp)
            for spin, (vt_R, vxct_r) in enumerate(zips(vt_sR, vxct_sr)):
                self.restrict(vxct_r, vtmp_R)
                vt_R.data += vtmp_R.data

            self._reset()

            if defer_gpu:
                if self._energy_pair_dev is None:
                    self._energy_pair_dev = self.xp.empty(2, dtype=np.float64)
                self._energy_pair_dev[0] = e_zero_dev
                self._energy_pair_dev[1] = e_coulomb_dev
                energies_host = as_np(self._energy_pair_dev)
                e_zero = float(energies_host[0])
                e_coulomb = float(energies_host[1])

            e_stress = e_coulomb + e_zero
            return ({'coulomb': e_coulomb,
                     'zero': e_zero,
                     'xc': e_xc},
                    vt_sR,
                    dedtaut_sr,
                    vHt_h,
                    V_aL,
                    e_stress)

        nt_sr, nt0_g, taut_sr, e_xc, vxct_sr, dedtaut_sr = (
            self._interpolate_and_calculate_xc(self.xc, density))

        e_zero_dev = None
        if pw.comm.rank == 0:
            nt0_g.data *= 1 / np.prod(density.nt_sR.desc.size_c)
            if defer_gpu:
                e_zero_dev = self.vbar0_g._integrate_array(nt0_g)
            else:
                e_zero = self.vbar0_g.integrate(nt0_g)
        elif not defer_gpu:
            e_zero = 0.0
        if not defer_gpu:
            e_zero = broadcast_float(float(e_zero), pw.comm)

        if pw.comm.rank == 0:
            vt0_g = self.vbar0_g.copy()
        else:
            vt0_g = None

        for ext in self.extensions:
            ext.update1pw(nt0_g)

        Q_aL = density.calculate_compensation_charge_coefficients()

        if defer_gpu:
            e_coulomb_dev, vHt_h, V_aL = self.poisson_solver._solve(
                nt0_g, Q_aL, vt0_g, vHt_h, defer_energy=True)
        else:
            e_coulomb, vHt_h, V_aL = self.poisson_solver.solve(
                nt0_g, Q_aL, vt0_g, vHt_h)

        if pw.comm.rank == 0:
            vt0_R = vt0_g.ifft(
                plan=self.fftplan,
                grid=density.nt_sR.desc.new(comm=None))

        vt_sR = density.nt_sR.new()
        vt_sR[0].scatter_from(vt0_R if pw.comm.rank == 0 else None)
        if density.ndensities == 2:
            vt_sR.data[1] = vt_sR.data[0]
        vt_sR.data[density.ndensities:] = 0.0

        for ext in self.extensions:
            ext.update2pw(nt0_g, vHt_h, vxct_sr)

        vtmp_R = vt_sR.desc.empty(xp=self.xp)
        for spin, (vt_R, vxct_r) in enumerate(zips(vt_sR, vxct_sr)):
            self.restrict(vxct_r, vtmp_R)
            vt_R.data += vtmp_R.data

        self._reset()

        if defer_gpu:
            if self._energy_pair_dev is None:
                self._energy_pair_dev = self.xp.empty(2, dtype=np.float64)
            self._energy_pair_dev[0] = (
                e_zero_dev if e_zero_dev is not None else 0.0)
            self._energy_pair_dev[1] = e_coulomb_dev
            energies_host = as_np(self._energy_pair_dev)
            e_zero = float(energies_host[0])
            if pw.comm.size > 1:
                e_zero = broadcast_float(e_zero, pw.comm)
            e_coulomb = float(energies_host[1])

        e_stress = e_coulomb + e_zero

        return ({'coulomb': e_coulomb,
                 'zero': e_zero,
                 'xc': e_xc},
                vt_sR,
                dedtaut_sr,
                vHt_h,
                V_aL,
                e_stress)

    def move(self, relpos_ac, atomdist, wf_atomdist):
        super().move(relpos_ac, atomdist, wf_atomdist)
        self.poisson_solver.move(relpos_ac, atomdist)
        self.vbar_ag.move(relpos_ac, atomdist)
        self.vbar_g.data[:] = 0.0
        self.vbar_ag.add_to(self.vbar_g)
        self.vbar0_g = self.vbar_g.gather()
        self._reset()

    def _reset(self):
        self._vt_g = None
        self._nt_g = None
        self._dedtaut_g = None

    def _force_stress_helper(self, density, potential):
        # Only do the work once - in case both forces and stresses are needed:
        if self._vt_g is not None:
            return self._vt_g, self._nt_g, self._dedtaut_g

        pw1 = self.vbar0_g.desc if self.vbar0_g is not None else None
        pw = self.pw

        nt_R = spinsum(density.nt_sR)
        self._nt_g = nt_R.fft(self.fftplan, pw=self.pw)

        self._vt_g = fft_and_scatter(
            potential.vt_sR, pw1, pw, self.fftplan, self.kpt_band_comm,
            self.distribute_density)

        dedtaut_sR = potential.dedtaut_sR
        if dedtaut_sR is not None:
            self._dedtaut_g = fft_and_scatter(
                dedtaut_sR, pw1, pw, self.fftplan, self.kpt_band_comm,
                self.distribute_density)
        else:
            self._dedtaut_g = None

        return self._vt_g, self._nt_g, self._dedtaut_g

    def force_contributions(self, Q_aL, density, potential):
        if potential.vHt_x is None:
            raise RuntimeError(ERROR.format(thing='forces'))
        vt_g, nt_g, dedtaut_g = self._force_stress_helper(density, potential)
        if dedtaut_g is None:
            Ftauct_av = None
        else:
            Ftauct_av = density.tauct_aX.derivative(dedtaut_g)

        ext_force_av = np.zeros((len(self.setups), 3))
        for ext in self.extensions:
            ext_force_av += ext.force_contribution(nt_g, potential.vHt_x)

        return (
            self.poisson_solver.force_contribution(Q_aL,
                                                   potential.vHt_x,
                                                   nt_g),
            density.nct_aX.derivative(vt_g),
            Ftauct_av,
            self.vbar_ag.derivative(nt_g),
            ext_force_av)

    def stress(self, ibzwfs, density, potential):
        if potential.vHt_x is None:
            raise RuntimeError(ERROR.format(thing='stress'))
        vt_g, nt_g, dedtaut_g = self._force_stress_helper(density, potential)
        stress_vv = calculate_stress(self, ibzwfs, density, potential,
                                     vt_g, nt_g, dedtaut_g)
        for ext in self.extensions:
            stress_vv += ext.stress_contribution()
        return stress_vv


def fft_and_scatter(a_sR,
                    pw1,
                    pw,
                    fftplan,
                    kpt_band_comm,
                    distribute_density):
    if not distribute_density:
        a1_g = None
        a1_R = spinsum(a_sR, mean=True).gather()
        if a1_R is not None:
            a1_g = a1_R.fft(fftplan, pw=pw1)
        if pw.comm.size == 1:
            return a1_g
        a_g = pw.empty(xp=a_sR.xp)
        a_g.scatter_from(a1_g)
        return a_g

    a1_g = None
    if kpt_band_comm.rank == 0:
        a1_R = spinsum(a_sR, mean=True).gather()
        if a1_R is not None:
            a1_g = a1_R.fft(fftplan, pw=pw1)
    if pw.comm.size == 1:
        return a1_g
    a_g = pw.empty(xp=a_sR.xp)
    a_g.scatter_from(a1_g)
    return a_g


ERROR = (
    'Unable to calculate {thing}.  Are you restarting from an old '
    'gpw-file?  In that case, calculate the {thing} before writing '
    'the gpw-file or switch to new GPAW.')
