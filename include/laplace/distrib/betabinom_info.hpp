// The expected information of the beta-binomial in (mu, sigma) and its partial derivatives to
// order 4, by one walk over the support (laplace::distrib::detail_betabinom).
//
// With a = mu / sigma, b = (1 - mu) / sigma and the score form of generic_info.hpp,
//
//   d_C I_ab = sum_y p(y) S_C,ab(y),
//
// where S_C,ab is the complete-Bell combination of the derivatives of l = log p over (a, b) and C
// (detail_generic::info_integrands, the generic route's own), the information needs the
// derivatives of l to order K + 1 at every y. From betabinom.hpp, with J = p + q,
//
//   l_(mu^p sigma^q)(y) = (-1)^(J-1) (J-1)! G_pq(y),
//   G_pq(y) = A_Jq(y) + (-1)^p B_Jq(y) - [p = 0] C_J,
//   A_Jq(y) = sum_(i<y) i^q / (mu + i sigma)^J,   B_Jq(y) = sum_(i<n-y) i^q / (1 - mu + i sigma)^J,
//   C_J = sum_(i<n) (i / (1 + i sigma))^J.
//
// Taking every G_pq afresh at every y costs n terms each, n^2 in all, which is what the generic sum
// over the support does through logpmf_dk. Here the support is walked once instead: G is taken by
// direct sums at an anchor and changed by one term per step (y -> y + 1: A gains i = y, B loses
// i = n - y - 1; the reverse going down), and the masses by their exact ratio
//
//   p(y + 1) / p(y) = (n - y)(y + a) / ((y + 1)(n - y - 1 + b)).
//
// Each step costs O(1) for every order, so the walk costs O(n), and no array is kept.
//
// What the walk needs, each measured on 127 cells against mpmath (tools/reference/
// distrib_betabinom_info.py), every part costing one to four orders of magnitude when left out:
//
// - The masses in double-double. A double ratio carries one rounding per step into every mass
//   further out, and after 1e5 steps the weights are wrong by about 1e3 eps; the walked mass
//   (ratio and running product in ddm arithmetic) keeps them within the last bit.
// - The anchor at a largest mass, so that every walked mass is at most 1 and none overflows. When
//   the masses are U-shaped (a + b < 2 with the stationary point y* = (n (a - 1) + 1 - b) /
//   (a + b - 2) of the ratio inside the support), one anchor at each end, each walked towards the
//   valley up to y*; walked across the valley, the far side loses accuracy with the number of steps.
//   The anchors' masses are exp(logpmf(anchor) - logpmf(largest)); the result is divided by the
//   walked total, so the masses need no normalization.
// - The anchor sums G_0q (q = 1..K+1, the pure derivatives in sigma, the only ones holding C) in
//   double-double: A + B - C cancels by counting (y + (n - y) - n = 0 at the leading order), by
//   up to n sigma at large sigma and n mu (1 - mu) at small sigma. An error in the anchor's G is a
//   constant offset at every y, and since E[l_ab] = -I_ab is not zero, it enters d_C I at first
//   order from K = 2 on. The other G_pq hold no C and need nothing beyond compensation (measured
//   one G at a time).
// - The change of G_pq for even p in an exact form: with D_A = mu + y sigma,
//   D_B = 1 - mu + (n - y - 1) sigma, x = y / D_A, z = (n - y - 1) / D_B,
//   t_A - t_B = (x^q - z^q) / D_A^p + z^q (1 / D_A^p - 1 / D_B^p),
//     x - z = (y - (n - 1) mu) / (D_A D_B),   1 / D_A - 1 / D_B = ((1 - 2 mu) + (n - 1 - 2 y) sigma) / (D_A D_B),
//   each power difference as (u - v) sum_k u^k v^(J-1-k). The two numerators are taken through
//   one explicit fma each, so the host and the device round them alike.
// - Neumaier's compensated sum on every running sum (the G, the accumulated d_C I and the total
//   mass); its steps are additions only, so no contraction can fuse them.
//
// A direction stops at the end of its range, on a mass that underflows to 0, or by the generic
// route's test (detail_generic::discrete_sweep_vec): once more than 2 scale() + 2 from center() with
// a falling mass (ratio r < 1), when (|t_y| + |t_(y-1)|) <= 2^-60 (1 - r) sum |t| for every
// component t. A walk that would take more than 2 discrete_sweep_max_terms steps is not started and
// every component is NaN, as the generic sum does past its budget.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/math/detail/double_double.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_betabinom {

// Neumaier's compensated running sum: value s + c
struct info_running_sum {
  double s = 0.0, c = 0.0;
  LAPLACE_HD_FORCEINLINE void add(double x) {
    const double t = s + x;
    c += Kokkos::fabs(s) >= Kokkos::fabs(x) ? (s - t) + x : (x - t) + s;
    s = t;
  }
};

// G_pq (J = p + q = 1..N) at the anchor y0 by direct sums: G_0q in double-double, the others in
// compensated double
template <int N>
LAPLACE_HD void info_anchor_sums(double mu, double s, double n, double y0, info_running_sum (&G)[N + 1][N + 1]) {
  using math::detail::ddm::dd;
  info_running_sum Ar[N + 1][N + 1], Br[N + 1][N + 1];
  dd A0[N + 1], B0[N + 1], C0[N + 1];  // the q = J terms of A, B and C
  for (int J = 0; J <= N; ++J) A0[J] = B0[J] = C0[J] = dd(0.0);
  const dd ds(s), q1d = dd(1.0) - dd(mu);
  const double q1 = 1.0 - mu;
  for (double i = 0.0; i < n; i += 1.0) {
    {
      const dd v = dd(i) / (dd(1.0) + ds * i);
      dd vj(1.0);
      for (int J = 1; J <= N; ++J) {
        vj = vj * v;
        C0[J] = C0[J] + vj;
      }
    }
    for (int side = 0; side < 2; ++side) {
      if (side == 0 ? !(i < y0) : !(i < n - y0)) continue;
      // p >= 1 in double: i^q / (base + i s)^J, q < J
      const double u = 1.0 / ((side == 0 ? mu : q1) + i * s);
      double uj = 1.0;
      for (int J = 1; J <= N; ++J) {
        uj *= u;
        double iq = 1.0;
        for (int q = 0; q < J; ++q, iq *= i) (side == 0 ? Ar : Br)[J][q].add(iq * uj);
      }
      // p = 0 in double-double: (i / (base + i s))^J
      const dd x = dd(i) / ((side == 0 ? dd(mu) : q1d) + ds * i);
      dd xj(1.0);
      for (int J = 1; J <= N; ++J) {
        xj = xj * x;
        if (side == 0) A0[J] = A0[J] + xj;
        else B0[J] = B0[J] + xj;
      }
    }
  }
  for (int p = 0; p <= N; ++p)
    for (int q = 0; q <= N; ++q) G[p][q] = info_running_sum{};
  for (int J = 1; J <= N; ++J) {
    const dd g = A0[J] + B0[J] - C0[J];
    G[0][J] = info_running_sum{g.hi, g.lo};
    for (int q = 0; q < J; ++q) {
      const int p = J - q;
      const double sb = (p % 2 == 0) ? 1.0 : -1.0;
      G[p][q] = info_running_sum{Ar[J][q].s + sb * Br[J][q].s, Ar[J][q].c + sb * Br[J][q].c};
    }
  }
}

// the change of every G_pq (J = 1..N) when y -> y + 1 (see the file comment)
template <int N>
LAPLACE_HD_FORCEINLINE void info_step(double mu, double s, double n, double y, double (&dG)[N + 1][N + 1]) {
  const double m = n - y - 1.0, DA = mu + y * s, DB = (1.0 - mu) + m * s;
  const double a1 = 1.0 / DA, b1 = 1.0 / DB, x = y * a1, z = m * b1, ab = a1 * b1;
  double ap[N + 1], bp[N + 1], xp[N + 1], zp[N + 1];
  ap[0] = bp[0] = xp[0] = zp[0] = 1.0;
  for (int k = 1; k <= N; ++k) {
    ap[k] = ap[k - 1] * a1;
    bp[k] = bp[k - 1] * b1;
    xp[k] = xp[k - 1] * x;
    zp[k] = zp[k - 1] * z;
  }
  const double xmz = Kokkos::fma(-(n - 1.0), mu, y) * ab;        // x - z
  const double amb = Kokkos::fma(m - y, s, 1.0 - 2.0 * mu) * ab;  // 1 / D_A - 1 / D_B
  for (int J = 1; J <= N; ++J)
    for (int q = 0; q <= J; ++q) {
      const int p = J - q;
      if (p % 2 == 1) {
        dG[p][q] = xp[q] * ap[p] + zp[q] * bp[p];
      } else {
        double sx = 0.0, sa = 0.0;  // sum_k x^k z^(q-1-k), sum_k a^k b^(p-1-k)
        for (int k = 0; k < q; ++k) sx += xp[k] * zp[q - 1 - k];
        for (int k = 0; k < p; ++k) sa += ap[k] * bp[p - 1 - k];
        dG[p][q] = xmz * sx * ap[p] + zp[q] * amb * sa;
      }
    }
}

// The three blocks of d^K I / dmu^(K-b) dsigma^b, b = 0..K (out_mm, out_ms, out_ss), by the walk
// of the file comment; D is betabinom_distrib (logpmf, center, scale).
template <int K, class D>
LAPLACE_HD void info_walk_dk(const D& d, double* out_mm, double* out_ms, double* out_ss) {
  using math::detail::ddm::dd;
  constexpr int N = K + 1, NC = K == 0 ? 1 : K + 1, M = 3 * NC;
  const double mu = d.mu, s = d.sigma, n = d.size;
  double* outs[3] = {out_mm, out_ms, out_ss};
  if (!(n <= 2.0 * static_cast<double>(detail_generic::discrete_sweep_max_terms))) {
    for (int blk = 0; blk < 3; ++blk)
      for (int k = 0; k < NC; ++k) outs[blk][k] = math::detail::quiet_nan();
    return;
  }
  const double a = mu / s, b = (1.0 - mu) / s;
  const dd add_ = dd(mu) / dd(s), bdd_ = (dd(1.0) - dd(mu)) / dd(s);
  // the largest mass: the two ends and, when a + b > 2, the integers around y*
  const double l0 = d.logpmf(0.0), ln = d.logpmf(n);
  double ym = 0.0, lbest = l0, yst = -1.0;
  if (ln > lbest) {
    lbest = ln;
    ym = n;
  }
  if (a + b != 2.0) yst = (n * (a - 1.0) + 1.0 - b) / (a + b - 2.0);
  if (a + b > 2.0) {
    const double yc = yst < 0.0 ? 0.0 : (yst > n ? n : yst);
    const double c2[2] = {Kokkos::floor(yc), Kokkos::ceil(yc)};
    for (int k = 0; k < 2; ++k) {
      const double l = d.logpmf(c2[k]);
      if (l > lbest) {
        lbest = l;
        ym = c2[k];
      }
    }
  }
  const double cen = d.center(), scl = d.scale();
  info_running_sum acc[M], tot;
  double l1[M] = {}, tcur[M];
  // the integrand at G, weighted by the mass w
  const auto visit = [&](const info_running_sum (&G)[N + 1][N + 1], double w) {
    detail_generic::log_density_partials<2, N> L;
    double f = 1.0;  // (J - 1)!
    for (int J = 1; J <= N; ++J) {
      if (J > 2) f *= J - 1;
      const double sg = (J % 2 == 1) ? f : -f;
      for (int q = 0; q <= J; ++q) L.v[L.offset(J) + q] = sg * (G[J - q][q].s + G[J - q][q].c);
    }
    double v[M];
    if constexpr (K == 0) {
      const double lm = L.v[L.offset(1)], ls = L.v[L.offset(1) + 1];
      v[0] = lm * lm;
      v[1] = lm * ls;
      v[2] = ls * ls;
    } else {
      bool valid[M];
      for (int k = 0; k < M; ++k) valid[k] = true;
      int c[K] = {};
      for (int pos = 0; pos < NC; ++pos, detail_generic::next_multi_index<2, K>(c))
        detail_generic::info_integrands<K, 2>(L, c, info_form::score, valid + pos, v + pos, NC);
    }
    for (int k = 0; k < M; ++k) {
      tcur[k] = w * v[k];
      acc[k].add(tcur[k]);
      l1[k] += Kokkos::fabs(tcur[k]);
    }
    tot.add(w);
  };
  // the generic route's test after visiting y with mass w (previous mass pw, previous terms prev)
  const auto stop_here = [&](double y, double w, double pw, const double* prev) {
    if (!(Kokkos::fabs(y - cen) > 2.0 * scl + 2.0)) return false;
    const double r = w / pw;
    if (!(r < 1.0)) return false;
    for (int k = 0; k < M; ++k)
      if (!((Kokkos::fabs(tcur[k]) + Kokkos::fabs(prev[k])) <= 0x1p-60 * l1[k] * (1.0 - r))) return false;
    return true;
  };
  // the walk from the anchor y0 (mass w0) over [lo, hi]: up, then down
  const auto segment = [&](double y0, double w0, double lo, double hi) {
    info_running_sum G0[N + 1][N + 1], G[N + 1][N + 1];
    info_anchor_sums<N>(mu, s, n, y0, G0);
    double dG[N + 1][N + 1], prev[M], pw = 0.0;
    for (int dir = 0; dir < 2; ++dir) {
      for (int p = 0; p <= N; ++p)
        for (int q = 0; q <= N; ++q) G[p][q] = G0[p][q];
      dd wd(w0);
      double w = w0;
      bool first = true;
      if (dir == 0) {
        for (double y = y0;; y += 1.0) {
          visit(G, w);
          if (!first && stop_here(y, w, pw, prev)) break;
          for (int k = 0; k < M; ++k) prev[k] = tcur[k];
          pw = w;
          first = false;
          if (y >= hi) break;
          info_step<N>(mu, s, n, y, dG);
          for (int J = 1; J <= N; ++J)
            for (int q = 0; q <= J; ++q) G[J - q][q].add(dG[J - q][q]);
          wd = wd * ((dd(n - y) * (add_ + y)) / (dd(y + 1.0) * (bdd_ + (n - y - 1.0))));
          w = wd.hi + wd.lo;
          if (w == 0.0) break;
        }
      } else {
        for (double y = y0 - 1.0; y >= lo; y -= 1.0) {
          info_step<N>(mu, s, n, y, dG);
          for (int J = 1; J <= N; ++J)
            for (int q = 0; q <= J; ++q) G[J - q][q].add(-dG[J - q][q]);
          wd = wd * ((dd(y + 1.0) * (bdd_ + (n - y - 1.0))) / (dd(n - y) * (add_ + y)));
          w = wd.hi + wd.lo;
          if (w == 0.0) break;
          visit(G, w);
          if (!first && stop_here(y, w, pw, prev)) break;
          for (int k = 0; k < M; ++k) prev[k] = tcur[k];
          pw = w;
          first = false;
        }
      }
    }
  };
  if (a + b < 2.0 && yst > 0.0 && yst < n) {  // U-shaped: each end walked towards the valley
    const double cut = Kokkos::floor(yst);
    segment(0.0, Kokkos::exp(l0 - lbest), 0.0, cut);
    segment(n, Kokkos::exp(ln - lbest), cut + 1.0, n);
  } else {
    segment(ym, 1.0, 0.0, n);
  }
  const double T = tot.s + tot.c;
  for (int blk = 0; blk < 3; ++blk)
    for (int k = 0; k < NC; ++k) outs[blk][k] = (acc[blk * NC + k].s + acc[blk * NC + k].c) / T;
}

}  // namespace detail_betabinom

}  // namespace laplace::distrib
