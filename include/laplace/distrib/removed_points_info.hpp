// The expected information of a discrete law renormalized off a finite set of its support points, and
// its derivatives to order 4, in closed form from the law's own information
// (laplace::distrib::detail_removed_info). truncated_distrib (a lower truncation) and atom_mixture_distrib
// (every atom adjusted) read it for a parent that declares expected_info_support_free.
//
// The parent has mass p(y; theta), log mass l, and its own information I. Taking the points of E out and
// renormalizing gives q(y) = p(y) / R for y not in E, R = 1 - sum_(e in E) p_e. In the score form,
// with g = d l, the score of q is g - d log R = g + h / R, h = sum_E p_e g_e, and
//
//   I_T = [I - S - h h^T / R] / R,   S = sum_E p_e g_e g_e^T,
//
// from sum_(y not in E) p g g^T = I - S and sum_(y not in E) p g = -h. Every term of I_T is a finite sum
// over E, and nothing walks the support. The derivatives of order K in a multiset C of parameter indices
// follow term by term, over the sub-multisets of C given as masks of positions in C:
//
//   d_C I_T = sum_(U in C) d_U (I - S) d_(C - U) r - sum_(U1 + U2 + U3 = C) d_U1 h_a d_U2 h_b d_U3 (r^2),
//   d_M p_e = p_e B_M(l_e),   d_M h_x = sum_E p_e sum_(V in M) B_V(l_e) l_(x + M - V)(e),
//   d_M (g_a g_b) = sum_(X in M) l_(a + X) l_(b + M - X),
//   d_M r = r B_M(-log R),   d_M (r^2) = r^2 B_M(-2 log R),   r = 1 / R,
//
// with B_M the complete Bell polynomial over the sub-multiset M (B_empty = 1). The derivatives of log R
// come either from those of R, d_M R = -sum_E d_M p_e, solved for log R on each mask in turn from
// d_M R / R = B_M(log R), or from a caller that already holds them (a truncation's log Z). R itself is
// -expm1(l_e) for a single point and 1 - sum_E p_e otherwise, or the caller's.
//
// The form loses accuracy as R tr(I_T) falls against tr(I): the ratio A = tr(I) / (R tr(I_T)) bounds the
// cancellation in the bracket, and the wrappers take this route only where A <= info_cut and E has at
// most max_points points, the generic sum over the support otherwise (docs/numerics.md, "The closed
// expected information of a law renormalized off a finite set of its points").
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/atom_mixture_info.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib::detail_removed_info {

// Whether a law declares that its own expected information takes no sum over its support (the property
// expected_info_support_free, false when undeclared).
template <class D>
LAPLACE_HD constexpr bool declares_support_free_info() {
  if constexpr (requires { D::expected_info_support_free; }) return D::expected_info_support_free;
  else return false;
}

// A parent whose information the closed route reads: discrete, with its own information to order 4,
// declared free of a sum over the support (a named concept: nvcc misreads an inline requires-expression
// in a member's constraint).
template <class D>
concept support_free_parent = D::kind == distrib_kind::discrete &&
                              detail_atom_mixture::parent_has_expected_info<D> && declares_support_free_info<D>();

// The cut: the closed route where A = tr(I) / (R tr(I_T)) is at most this, and where the removed set has
// at most max_points points.
inline constexpr double info_cut = 10.0;
inline constexpr int max_points = 64;

// The derivatives of log R over the index lists of the masks of C, from a caller's flat tensors (orders
// 1 .. K laid out one after the other, as detail_atom_mixture::flat_tensors), or null to derive them from
// the points.
template <int Q>
LAPLACE_HD_FORCEINLINE double flat_at(const double* flat, const int* c, int k) {
  int o = 0;
  for (int j = 1; j < k; ++j) o += sym_tensor_size(Q, j);
  return flat[o + detail_atom_mixture::info_sym_position<Q>(c, k)];
}

// The closed I_T of order K, written through put(pair, pos, value) (pos 0 at K = 0): D the parent, pts[0 ..
// n-1] the removed points, R the renormalization when the caller has it (or NaN to form it from the
// points), logR_flat the caller's derivatives of log R to order K (or null). Returns R.
template <int K, class D, class Put>
LAPLACE_HD double removed_info_order(const D& d, const double* pts, int n, double R_given, const double* logR_flat,
                                     Put put) {
  constexpr int Q = D::n_params, NPR = sym_tensor<Q, 2>::size;
  constexpr int NC = K == 0 ? 1 : sym_tensor<Q, (K > 0 ? K : 1)>::size;
  constexpr int NM = 1 << K, full = NM - 1, NL = K + 1, KK = K > 0 ? K : 1;
  // the multi-indices of C, in packed order
  int cs[NC][KK];
  {
    int c[KK] = {};
    for (int pos = 0; pos < NC; ++pos, detail_generic::next_multi_index<Q, K>(c))
      for (int k = 0; k < KK; ++k) cs[pos][k] = c[k];
  }
  // sums over the points: d_M h_x, d_M S_ab and d_M R per multi-index of C
  double dh[Q][NC][NM], dS[NPR][NC][NM], dR[NC][NM];
  for (int x = 0; x < Q; ++x)
    for (int pos = 0; pos < NC; ++pos)
      for (int m = 0; m < NM; ++m) dh[x][pos][m] = 0.0;
  for (int pr = 0; pr < NPR; ++pr)
    for (int pos = 0; pos < NC; ++pos)
      for (int m = 0; m < NM; ++m) dS[pr][pos][m] = 0.0;
  for (int pos = 0; pos < NC; ++pos)
    for (int m = 0; m < NM; ++m) dR[pos][m] = 0.0;
  double psum = 0.0;
  for (int e = 0; e < n; ++e) {
    const double le = d.logpmf(pts[e]);
    const double pe = math::exp(le);
    // a point without mass adds nothing, and its log-mass derivatives may be infinite there
    if (!(pe > 0.0)) continue;
    psum += pe;
    detail_generic::log_density_partials<Q, NL> La;
    La.fill(d, pts[e]);
    for (int pos = 0; pos < NC; ++pos) {
      const int* c = cs[pos];
      double f[NM], B[NM];
      f[0] = 0.0;
      for (int m = 1; m <= full; ++m) f[m] = detail_generic::l_over(La, nullptr, 0, c, m);
      detail_atom_mixture::info_bell(f, full, B);
      for (int M = 0; M <= full; ++M) {
        if (M != 0) dR[pos][M] -= pe * B[M];
        for (int x = 0; x < Q; ++x) {
          double s = 0.0;
          for (int V = M;; V = (V - 1) & M) {
            s += B[V] * detail_generic::l_over(La, &x, 1, c, M ^ V);
            if (V == 0) break;
          }
          dh[x][pos][M] += pe * s;
        }
        int pr = 0;
        for (int a = 0; a < Q; ++a)
          for (int b = a; b < Q; ++b, ++pr) {
            double s = 0.0;
            for (int V = M;; V = (V - 1) & M) {
              const int W = M ^ V;
              double g = 0.0;
              for (int X = W;; X = (X - 1) & W) {
                g += detail_generic::l_over(La, &a, 1, c, X) * detail_generic::l_over(La, &b, 1, c, W ^ X);
                if (X == 0) break;
              }
              s += B[V] * g;
              if (V == 0) break;
            }
            dS[pr][pos][M] += pe * s;
          }
      }
    }
  }
  double R = R_given;
  if (!(R == R)) {
    if (n == 1) R = -Kokkos::expm1(d.logpmf(pts[0]));
    else R = 1.0 - psum;
  }
  const double r = 1.0 / R;
  detail_atom_mixture::parent_info_orders<Q, K> PI;
  detail_atom_mixture::fill_parent_info<K, 0>(d, PI);
  for (int pos = 0; pos < NC; ++pos) {
    const int* c = cs[pos];
    // log R over the masks of C, then the Bell polynomials of -log R and -2 log R
    double Lr[NM], f1[NM], f2[NM], B1[NM], B2[NM];
    Lr[0] = 0.0;
    if (logR_flat) {
      for (int m = 1; m <= full; ++m) {
        int s[KK], k = 0;
        for (int j = 0; j < K; ++j)
          if ((m >> j) & 1) s[k++] = c[j];
        Lr[m] = flat_at<Q>(logR_flat, s, k);
      }
    } else {
      double BL[NM];
      BL[0] = 1.0;
      for (int m = 1; m <= full; ++m) {
        const int low = m & -m, rest = m ^ low;
        double acc = 0.0;
        for (int sub = rest;; sub = (sub - 1) & rest) {
          const int U = sub | low;
          if (U != m) acc += Lr[U] * BL[m ^ U];
          if (sub == 0) break;
        }
        BL[m] = dR[pos][m] / R;
        Lr[m] = BL[m] - acc;
      }
    }
    f1[0] = f2[0] = 0.0;
    for (int m = 1; m <= full; ++m) f1[m] = -Lr[m], f2[m] = -2.0 * Lr[m];
    detail_atom_mixture::info_bell(f1, full, B1);
    detail_atom_mixture::info_bell(f2, full, B2);
    int pr = 0;
    for (int a = 0; a < Q; ++a)
      for (int b = a; b < Q; ++b, ++pr) {
        const int pab[2] = {a, b};
        const int ppos = detail_atom_mixture::info_sym_position<Q>(pab, 2);
        double v = 0.0;
        for (int U = full;; U = (U - 1) & full) {
          int s[KK], k = 0;
          for (int j = 0; j < K; ++j)
            if ((U >> j) & 1) s[k++] = c[j];
          const double dI = PI.v[k][ppos][k == 0 ? 0 : detail_atom_mixture::info_sym_position<Q>(s, k)];
          v += (dI - dS[pr][pos][U]) * r * B1[full ^ U];
          if (U == 0) break;
        }
        double w = 0.0;
        for (int U1 = full;; U1 = (U1 - 1) & full) {
          const int rest = full ^ U1;
          for (int U2 = rest;; U2 = (U2 - 1) & rest) {
            w += dh[a][pos][U1] * dh[b][pos][U2] * B2[rest ^ U2];
            if (U2 == 0) break;
          }
          if (U1 == 0) break;
        }
        put(pr, pos, v - w * r * r);
      }
  }
  return R;
}

// A = tr(I) / (R tr(I_T)) from the order-0 closed value t (packed sym_tensor<Q, 2>) and the parent's I.
template <int Q>
LAPLACE_HD double cancellation_ratio(const double* I, const double* T, double R) {
  double tI = 0.0, tT = 0.0;
  for (int a = 0; a < Q; ++a) {
    const int aa[2] = {a, a};
    const int p = detail_atom_mixture::info_sym_position<Q>(aa, 2);
    tI += I[p], tT += T[p];
  }
  return tI / (R * tT);
}

// The closed I_T of order K as the library's tensor types, with the ratio A: false when the closed route
// does not apply (A above the cut, not finite, or R not positive), and then out is not to be used.
template <int K, class D>
LAPLACE_HD bool removed_info(const D& d, const double* pts, int n, double R_given, const double* logR_flat,
                             expected_info_result<D::n_params, K>& out) {
  constexpr int Q = D::n_params;
  if (n > max_points) return false;
  sym_tensor<Q, 2> t0;
  const double R = removed_info_order<0>(d, pts, n, R_given, nullptr, [&](int pr, int, double x) { t0[pr] = x; });
  if (!(R > 0.0)) return false;
  const auto I = d.expected_info();
  const double A = cancellation_ratio<Q>(I.v, t0.v, R);
  // A >= 1 in exact arithmetic (R I_T = I - S - h h^T / R); A = 0 is a trace of I_T that overflowed where R
  // underflows, and must not pass
  if (!(A > 0.0 && A <= info_cut)) return false;
  if constexpr (K == 0) {
    out = t0;
  } else {
    removed_info_order<K>(d, pts, n, R, logR_flat, [&](int pr, int pos, double x) { out.pair[pr][pos] = x; });
  }
  return true;
}

}  // namespace laplace::distrib::detail_removed_info
