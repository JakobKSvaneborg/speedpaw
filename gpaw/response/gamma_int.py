from collections.abc import Sequence

import numpy as np
from ase.dft.kpoints import monkhorst_pack


class GammaIntegral(Sequence):
    def __init__(self, coulomb, qpd):
        self.coulomb = coulomb
        self.qpd = qpd
        self.integral_domain = GammaIntegralDomain(
            coulomb.truncation, coulomb.kd, qpd)
        self._cached_items = []
        for qweight, qf_v in self.integral_domain:
            sqrtV_G = self.coulomb.sqrtV(qpd=self.qpd, q_v=qf_v)

            def chi0_mapping(chi0_GG, chi0_vv, chi0_xvG, out_GG=None,
                             _qf_v=qf_v):
                if out_GG is None:
                    out_GG = chi0_GG.copy()
                else:
                    np.copyto(out_GG, chi0_GG)
                out_GG[0, :] = _qf_v @ chi0_xvG[0]
                out_GG[:, 0] = _qf_v @ chi0_xvG[1]
                out_GG[0, 0] = _qf_v @ chi0_vv @ _qf_v
                return out_GG

            self._cached_items.append(
                (qweight, sqrtV_G, chi0_mapping))
        self.qweights = np.array([item[0] for item in self._cached_items],
                                 dtype=float)
        self.qf_qv = self.integral_domain.qf_qv
        self.sqrtV_qG = (np.array([item[1] for item in self._cached_items])
                         if self._cached_items else np.empty((0, 0)))

    def __len__(self):
        return len(self.integral_domain)

    def __getitem__(self, q):
        return self._cached_items[q]


class GammaIntegralDomain(Sequence):
    def __init__(self, truncation, kd, qpd):
        N = 4
        N_c = np.array([N, N, N])
        if truncation is not None:
            # Only average periodic directions if trunction is used
            N_c[kd.N_c == 1] = 1
        qf_qc = monkhorst_pack(N_c) / kd.N_c
        qf_qc *= 1.0e-6
        # XXX previously symmetry was used in Gamma integrator.
        # This was not correct, as explained in #709.
        self.qweight = 1. / np.prod(N_c)
        self.qf_qv = 2 * np.pi * (qf_qc @ qpd.gd.icell_cv)

    def __len__(self):
        return len(self.qf_qv)

    def __getitem__(self, q):
        return self.qweight, self.qf_qv[q]
