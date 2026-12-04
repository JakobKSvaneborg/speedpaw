/*  Copyright (C) 2003-2007  CAMP
 *  Please see the accompanying LICENSE file for further information. */

#include "extensions.h"
#include "gpaw_utils.h"
#include "bmgs.h"

#ifdef K
void RST1D(const TGPAW* a, int n, int m, TGPAW* GPAW_RESTRICT b)
{
  a += K - 1;
  int len = (n - K * 2 + 3) / 2;

  for (int j = 0; j < m; j++)
    {
      const TGPAW* aa = a + j * n;
      TGPAW* GPAW_RESTRICT bb = b + j;

      for (int i = 0; i < len; i++)
        {
          if (K == 2)
            bb[0] = 0.5 * (aa[0] +
              0.5 * (aa[1] + aa[-1]));

          else if (K == 4)
            bb[0] = 0.5 * (aa[0] +
               0.5625 * (aa[1] + aa[-1]) +
              -0.0625 * (aa[3] + aa[-3]));

          else if (K == 6)
            bb[0] = 0.5 * (aa[0] +
               0.58593750 * (aa[1] + aa[-1]) +
              -0.09765625 * (aa[3] + aa[-3]) +
               0.01171875 * (aa[5] + aa[-5]));

          else
            bb[0] = 0.5 * (aa[0] +
               0.59814453125 * (aa[1] + aa[-1]) +
              -0.11962890625 * (aa[3] + aa[-3]) +
               0.02392578125 * (aa[5] + aa[-5]) +
              -0.00244140625 * (aa[7] + aa[-7]));
          aa += 2;
          bb += m;
        }
    }
}

#else
#  define K 2
#  define RST1D Z(bmgs_restrict1D2)
#  include "restrict.cpp"
#  undef RST1D
#  undef K
#  define K 4
#  define RST1D Z(bmgs_restrict1D4)
#  include "restrict.cpp"
#  undef RST1D
#  undef K
#  define K 6
#  define RST1D Z(bmgs_restrict1D6)
#  include "restrict.cpp"
#  undef RST1D
#  undef K
#  define K 8
#  define RST1D Z(bmgs_restrict1D8)
#  include "restrict.cpp"
#  undef RST1D
#  undef K

void Z(bmgs_restrict)(int k, TGPAW* a, const int n[3], TGPAW* b, TGPAW* w)
{
  void (*plg)(const TGPAW*, int, int, TGPAW*);

  if (k == 2)
    plg = Z(bmgs_restrict1D2);
  else if (k == 4)
    plg = Z(bmgs_restrict1D4);
  else if (k == 6)
    plg = Z(bmgs_restrict1D6);
  else
    plg = Z(bmgs_restrict1D8);

  int e = k * 2 - 3;
  int nb[3] = {(n[0] - e) / 2, (n[1] - e) / 2, (n[2] - e) / 2};

  plg(a, n[2], n[0] * n[1], w);
  plg(w, n[1], n[0] * nb[2], a);
  plg(a, n[0], nb[1] * nb[2], b);
}

#endif
