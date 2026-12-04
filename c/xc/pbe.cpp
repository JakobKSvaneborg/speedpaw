/*  Copyright (C) 2003-2007  CAMP
 *  Please see the accompanying LICENSE file for further information. */

#include "pbe_inline.h"

double pbe_exchange(const xc_parameters* par,
		    double n, double rs, double a2,
		    double* dedrs, double* deda2)
{
  if (par->gga)
    return pbe_exchange_impl<true>(par->kappa, n, rs, a2, dedrs, deda2);
  return pbe_exchange_impl<false>(par->kappa, n, rs, a2, dedrs, deda2);
}

double G(double rtrs, double A, double alpha1,
         double beta1, double beta2, double beta3, double beta4,
         double* dGdrs)
{
  return pbe_G(rtrs, A, alpha1, beta1, beta2, beta3, beta4, dGdrs);
}

double pbe_correlation(double n, double rs, double zeta, double a2,
		       bool gga, bool spinpol,
		       double* dedrs, double* dedzeta, double* deda2)
{
  if (gga)
    {
      if (spinpol)
        return pbe_correlation_impl<true, true>(n, rs, zeta, a2,
                                                dedrs, dedzeta, deda2);
      return pbe_correlation_impl<true, false>(n, rs, zeta, a2,
                                               dedrs, dedzeta, deda2);
    }
  if (spinpol)
    return pbe_correlation_impl<false, true>(n, rs, zeta, a2,
                                             dedrs, dedzeta, deda2);
  return pbe_correlation_impl<false, false>(n, rs, zeta, a2,
                                            dedrs, dedzeta, deda2);
}
