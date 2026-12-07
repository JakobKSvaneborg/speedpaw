from __future__ import annotations

from math import pi

import numpy as np

from gpaw.core import UGDesc
from gpaw.gpu import as_np
from gpaw.new import spinsum, trace, zips
from gpaw.new.pot_calc import PotentialCalculator
from gpaw.mpi import serial_comm


class FDPotentialCalculator(PotentialCalculator):
    def __init__(self,
                 grid: UGDesc,
                 fine_grid: UGDesc,
                 setups,
                 xc,
                 poisson_solver,
                 *,
                 relpos_ac,
                 atomdist,
                 wf_grid,  # grid for wave functions
                 wf_atomdist,  # atom-distribution for wave functions
                 kpt_band_comm,  # complementary comm for wave functions
                 interpolation_stencil_range=3,
                 extensions=None,
                 xp=np):
        self.fine_grid = fine_grid

        self.vbar_ar = setups.create_local_potentials(fine_grid, relpos_ac,
                                                      atomdist, xp=xp)
        self.ghat_aLr = setups.create_compensation_charges(fine_grid,
                                                           relpos_ac,
                                                           atomdist,
                                                           xp=xp)

        self.vbar_r = fine_grid.empty(xp=xp)
        self.vbar_ar.to_uniform_grid(out=self.vbar_r)

        n = interpolation_stencil_range
        self.interpolation_stencil_range = n
        self._interpolate = grid.transformer(fine_grid, n, xp=xp)
        self._restrict = fine_grid.transformer(grid, n, xp=xp)

        self.xp = xp

        super().__init__(xc, poisson_solver, setups,
                         grid=grid,
                         wf_grid=wf_grid,
                         wf_atomdist=wf_atomdist,
                         kpt_band_comm=kpt_band_comm,
                         relpos_ac=relpos_ac,
                         extensions=extensions)

    def __str__(self):
        txt = super().__str__()
        degree = self.interpolation_stencil_range * 2 - 1
        name = ['linear', 'cubic', 'quintic', 'heptic'][degree // 2]
        txt += (f'interpolation: tri-{name}' +
                f' # {degree}. degree polynomial\n')
        return txt

    def interpolate(self, a_xR, a_xr=None):
        return self._interpolate(a_xR, a_xr)

    def restrict(self, a_xr, a_xR=None):
        return self._restrict(a_xr, a_xR)

    def calculate_non_selfconsistent_exc(self, xc, density):
        nt_sr, _, _ = self._interpolate_density(density.nt_sR)
        if density.taut_sR is not None:
            taut_sr = self.interpolate(density.taut_sR)
        else:
            taut_sr = None
        e_xc, _, _ = xc.calculate(nt_sr, taut_sr)
        return e_xc

    def _interpolate_density(self, nt_sR):
        nt_sr = self.interpolate(nt_sR)
        if not nt_sR.desc.pbc_c.all():
            comm = nt_sR.desc.comm
            if comm is nt_sr.desc.comm and comm.size > 1:
                Nt1_loc = as_np(nt_sR.integrate(skip_sum=True))
                Nt2_loc = as_np(nt_sr.integrate(skip_sum=True))
                buf = np.empty((2, len(Nt1_loc)), dtype=float)
                buf[0] = Nt1_loc
                buf[1] = Nt2_loc
                comm.sum(buf)
                Nt1_s, Nt2_s = buf[0], buf[1]
            else:
                Nt1_s = nt_sR.integrate()
                Nt2_s = nt_sr.integrate()
            for Nt1, Nt2, nt_r in zips(Nt1_s, Nt2_s, nt_sr):
                if float(Nt2) > 1e-14:
                    nt_r.data *= float(Nt1) / float(Nt2)
        return nt_sr, None, None

    @trace
    def calculate_pseudo_potential(self, density, vHt_r):
        nt_sr, _, _ = self._interpolate_density(density.nt_sR)
        grid2 = nt_sr.desc

        if density.taut_sR is not None:
            taut_sr = self.interpolate(density.taut_sR)
        else:
            taut_sr = None

        e_xc, vxct_sr, dedtaut_sr = self.xc.calculate(nt_sr, taut_sr)

        charge_r = grid2.empty(xp=self.xp)
        charge_r.data[:] = nt_sr.data[:density.ndensities].sum(axis=0)
        nt_r = charge_r.copy() if self.extensions else None

        ccc_aL = density.calculate_compensation_charge_coefficients()

        # Normalize: (LCAO basis functions may extend outside box)
        comp_charge_loc = (4 * pi)**0.5 * sum(float(ccc_L[0])
                                              for ccc_L in ccc_aL.values())
        if (grid2.comm is ccc_aL.layout.atomdist.comm and
                grid2.comm.size > 1):
            e_zero_loc = float(
                as_np(self.vbar_r.integrate(charge_r, skip_sum=True)))
            pseudo_charge_loc = float(
                as_np(charge_r.integrate(skip_sum=True)))
            buf = np.array([e_zero_loc, comp_charge_loc, pseudo_charge_loc],
                           dtype=float)
            grid2.comm.sum(buf)
            e_zero = float(buf[0])
            comp_charge = float(buf[1])
            pseudo_charge = float(buf[2])
        else:
            e_zero = self.vbar_r.integrate(charge_r)
            comp_charge = ccc_aL.layout.atomdist.comm.sum_scalar(
                comp_charge_loc)
            pseudo_charge = charge_r.integrate()
        if abs(pseudo_charge) > 1e-10:
            pc = (-comp_charge
                  - density.charge
                  + sum(ext.charge for ext in self.extensions))
            charge_r.data *= pc / pseudo_charge

        for ext in self.extensions:
            ext.update1(charge_r)

        self.ghat_aLr.add_to(charge_r, ccc_aL)

        if vHt_r is None:
            vHt_r = grid2.zeros(xp=self.xp)
        self.poisson_solver.solve(vHt_r, charge_r)
        e_coulomb = 0.5 * vHt_r.integrate(charge_r)

        vt_sr = vxct_sr
        vt_sr.data[:density.ndensities] += vHt_r.data + self.vbar_r.data

        for ext in self.extensions:
            ext.update2(nt_r, vHt_r, vt_sr)

        vt_sR = self.restrict(vt_sr)

        V_aL = self.ghat_aLr.integrate(vHt_r)

        return ({'coulomb': e_coulomb,
                 'zero': e_zero,
                 'xc': e_xc},
                vt_sR,
                dedtaut_sr,
                vHt_r,
                V_aL,
                np.nan)

    def move(self, relpos_ac, atomdist, wf_atomdist):
        super().move(relpos_ac, atomdist, wf_atomdist)
        self.ghat_aLr.move(relpos_ac, atomdist)
        self.vbar_ar.move(relpos_ac, atomdist)
        self.vbar_ar.to_uniform_grid(out=self.vbar_r)

    def force_contributions(self, Q_aL, density, potential):
        nt_R = spinsum(density.nt_sR)
        vt_R = spinsum(potential.vt_sR, mean=True)
        if self.distribute_density:
            vt_R = vt_R.redist(nt_R.desc, self.kpt_band_comm, serial_comm)

        dedtaut_sR = potential.dedtaut_sR
        if dedtaut_sR is not None:
            dedtaut_R = spinsum(dedtaut_sR, mean=True)
            Ftauct_av = density.tauct_aX.derivative(dedtaut_R)
        else:
            Ftauct_av = None

        nt_r = self.interpolate(nt_R)
        if not nt_r.desc.pbc_c.all():
            Nt = nt_r.integrate()
            if Nt != 0.0:
                scale = nt_R.integrate() / Nt
                nt_r.data *= scale

        F_avL = self.ghat_aLr.derivative(potential.vHt_x)
        force_av = np.zeros((len(Q_aL), 3))
        for a, dF_vL in F_avL.items():
            force_av[a] += as_np(dF_vL @ Q_aL[a])

        ext_force_av = np.zeros((len(self.setups), 3))
        for ext in self.extensions:
            ext_force_av += as_np(
                ext.force_contribution(nt_r, potential.vHt_x))

        return (force_av,
                density.nct_aX.derivative(vt_R),
                Ftauct_av,
                self.vbar_ar.derivative(nt_r),
                ext_force_av)
