// The expected information of an atom_mixture whose atoms are all inflated over a discrete parent
// that has its own information member, and its derivatives to order 4, in closed form from the
// parent's information (laplace::distrib::detail_atom_mixture).
//
// The parameters are theta (the parent's P) and the alr coordinates u_0 .. u_(N-1) of the atoms'
// masses, the parent's cell being the reference: with lambda_k = log pi_k,
//   lambda_j = u_j - log(1 + sum_m e^(u_m)) (atom j),   lambda_N = -log(1 + sum_m e^(u_m)) (parent).
// Every atom is inflated, so nothing is renormalized, and the mass is
//   q(c_j) = pi_j + pi_N p(c_j)  at an atom point c_j,   q(y) = pi_N p(y)  elsewhere,
// with p the parent's mass. In the hessian form I = -E[d2 log q]. Away from the atoms log q =
// lambda_N(u) + l(y; theta) separates, so the theta-u block vanishes there, and summing over every y
// that is not an atom point,
//   theta-theta:  pi_N (I_parent + sum_j p_j H_j),        H_j = d2 l(c_j),
//   u-u:          pi_N (1 - sum_j p_j) (-d2 lambda_N),
// where sum_(y not atom) p (-l_ab) = I_parent + sum_j p_j l_ab(c_j) is the parent's own information
// with the atom points taken out. Each atom point adds q_j (-d2 log q_j). The derivatives of order K
// in a multiset C of parameter indices follow term by term:
//   d_C [pi_N(u) X(theta)] = d_(C_u) pi_N d_(C_theta) X              (the two blocks of C apart),
//   d_T (p_j l_ab(c_j)) = p_j sum_(S in T) l_(ab + T - S)(c_j) B_S(l),
//   d_C (q (-L_ab)) = -sum_(S in C) L_(ab + C - S) d_S q,   L = log q,
// with B_S the complete Bell polynomial over the sub-multiset S (B_empty = 1). The derivatives of
// the pi's come from those of the lambda's, d_S pi_k = pi_k B_S(lambda_k), with
//   d_m lambda_k = [k = m] - pi_m,   d_S lambda_k = -d_(S - first) pi_(first)  (|S| >= 2, every k),
// 1 - pi_m being formed as the sum of the other cells' masses (as a difference it carries eps absolute,
// eps / (1 - pi_m) relative when the cell holds nearly all the mass), and those of L = log q from
// d_S q / q = B_S(L), solved for L_S on each sub-multiset in turn. No sum over the support is taken;
// the cost is the parent's information of orders 0 .. K and its log-mass derivatives to order K + 2
// at the N atom points.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/math/elementary.hpp>

namespace laplace::distrib::detail_atom_mixture {

// A distribution with its own expected information and derivatives to order 4 (a named concept:
// an inline requires-expression in a member's constraint evaluates false under nvcc).
template <class D>
concept parent_has_expected_info = requires(const D d) {
  d.expected_info();
  d.template expected_info_dk<4>();
};

// the complete Bell polynomials B[mask] over the subsets of a list from first derivatives f[U] given
// on every nonempty subset U (B[0] = 1), for masks of up to 6 bits
LAPLACE_HD_FORCEINLINE void info_bell(const double* f, int full, double* B) {
  B[0] = 1.0;
  for (int mask = 1; mask <= full; ++mask) {
    const int low = mask & -mask, rest = mask ^ low;
    double acc = 0.0;
    for (int sub = rest;; sub = (sub - 1) & rest) {
      acc += f[sub | low] * B[mask ^ (sub | low)];
      if (sub == 0) break;
    }
    B[mask] = acc;
  }
}

LAPLACE_HD_FORCEINLINE int info_bits(int m) {
  int c = 0;
  for (; m; m &= m - 1) ++c;
  return c;
}

// The derivatives of the pi's over every subset of a list of u indices uix[0 .. n-1] (atom numbers):
// dpi[k * NM + mask], k = 0 .. Na (Na the parent's cell), given the pi's; NM the mask stride
template <int Na, int NM>
LAPLACE_HD void info_pi_derivatives(const double* pi, const int* uix, int n, double* dpi) {
  const int full = (1 << n) - 1;
  double dlam[NM];  // d_S lambda_k for the current k, S nonempty
  for (int k = 0; k <= Na; ++k) dpi[k * NM] = pi[k];
  // by increasing number of bits: d_S lambda needs d_(S') pi for |S'| < |S|
  for (int bits = 1; bits <= n; ++bits)
    for (int k = 0; k <= Na; ++k) {
      dlam[0] = 0.0;
      for (int mask = 1; mask <= full; ++mask) {
        if (info_bits(mask) > bits) continue;
        const int low = mask & -mask;
        int first = 0;
        while (!((low >> first) & 1)) ++first;
        const int m = uix[first];
        if (mask == low) {
          // 1 - pi_m as the sum of the other cells' masses
          double om = 0.0;
          for (int r = 0; r <= Na; ++r)
            if (r != m) om += pi[r];
          dlam[mask] = k == m ? om : -pi[m];
        } else {
          dlam[mask] = -dpi[m * NM + (mask ^ low)];
        }
      }
      // d_S pi_k = pi_k B_S(lambda_k) on the masks of this size; B over masks up to this size only
      double B[NM];
      B[0] = 1.0;
      for (int mask = 1; mask <= full; ++mask) {
        const int c = info_bits(mask);
        if (c > bits) {
          B[mask] = 0.0;
          continue;
        }
        const int low = mask & -mask, rest = mask ^ low;
        double acc = 0.0;
        for (int sub = rest;; sub = (sub - 1) & rest) {
          acc += dlam[sub | low] * B[mask ^ (sub | low)];
          if (sub == 0) break;
        }
        B[mask] = acc;
        if (c == bits) dpi[k * NM + mask] = pi[k] * acc;
      }
    }
}

// position of a sorted multi-index c[0 .. k-1] over P parameters in a sym_tensor<P, k>
template <int P>
LAPLACE_HD_FORCEINLINE int info_sym_position(const int* c, int k) {
  int pos = 0, prev = 0;
  for (int j = 0; j < k; ++j) {
    for (int w = prev; w < c[j]; ++w) pos += binomial_coef(P - w + k - j - 2, k - j - 1);
    prev = c[j];
  }
  return pos;
}

// The parent's information derivatives of every order 0 .. K: v[k][pair][pos]
template <int P, int K>
struct parent_info_orders {
  double v[K + 1][sym_tensor<P, 2>::size][sym_tensor<P, (K > 0 ? K : 1)>::size] = {};
};

template <int K, int J, class D>
LAPLACE_HD void fill_parent_info(const D& d, parent_info_orders<D::n_params, K>& o) {
  constexpr int P = D::n_params;
  if constexpr (J == 0) {
    const auto t = d.expected_info();
    for (int pr = 0; pr < sym_tensor<P, 2>::size; ++pr) o.v[0][pr][0] = t[pr];
  } else {
    const auto t = d.template expected_info_dk<J>();
    for (int pr = 0; pr < sym_tensor<P, 2>::size; ++pr)
      for (int pos = 0; pos < sym_tensor<P, J>::size; ++pos) o.v[J][pr][pos] = t.pair[pr][pos];
  }
  if constexpr (J < K) fill_parent_info<K, J + 1>(d, o);
}

// The closed information of order K, written through put(pair, pos, value): pair the packed index of
// (a, b), pos that of the multi-index C in lexicographic order (0 at K = 0). D the parent (discrete,
// with its own information), Na the number of atoms, every one inflated; pi the cells' masses (the
// atoms', then the parent's), point the atom points.
template <int K, int Na, class D, class Put>
LAPLACE_HD void inflated_info_dk(const D& d, const double* pi, const double* point, Put put) {
  constexpr int Pt = D::n_params, P = Pt + Na, NC = K == 0 ? 1 : sym_tensor<P, (K > 0 ? K : 1)>::size;
  constexpr int NL = K + 2;        // orders of l needed at the atoms
  constexpr int NM = 1 << (K + 2);  // masks over the list a, b, C
  // the parent at the atoms: mass and log-mass derivatives to order K + 2
  double pa[Na];
  detail_generic::log_density_partials<Pt, NL> La[Na];
  for (int j = 0; j < Na; ++j) {
    pa[j] = math::exp(d.logpmf(point[j]));
    // an atom point where the parent has no mass: its log-mass derivatives may be infinite or NaN
    // there, and every parent term of the atom carries the factor pa[j], so they are left at zero
    if (pa[j] != 0.0) La[j].fill(d, point[j]);
  }
  parent_info_orders<Pt, K> PI;
  fill_parent_info<K, 0>(d, PI);
  int c[K > 0 ? K : 1] = {};
  int pair = 0;
  for (int a = 0; a < P; ++a)
    for (int b = a; b < P; ++b, ++pair) {
      for (int k = 0; k < (K > 0 ? K : 1); ++k) c[k] = 0;
      for (int pos = 0; pos < NC; ++pos, detail_generic::next_multi_index<P, K>(c)) {
        // the index list: a, b, then C; theta indices < Pt, u indices >= Pt
        int idx[K + 2];
        idx[0] = a, idx[1] = b;
        for (int k = 0; k < K; ++k) idx[2 + k] = c[k];
        constexpr int L = K + 2, full = (1 << L) - 1;
        constexpr int cmask = full ^ 3;  // the positions of C
        int umask = 0;
        for (int k = 0; k < L; ++k)
          if (idx[k] >= Pt) umask |= 1 << k;
        // the u indices of the list as atom numbers, and the pi derivatives over subsets of them
        int uix[K + 2], upos[K + 2], nu = 0;
        for (int k = 0; k < L; ++k)
          if (idx[k] >= Pt) uix[nu] = idx[k] - Pt, upos[nu++] = k;
        double dpi[(Na + 1) * NM];
        info_pi_derivatives<Na, NM>(pi, uix, nu, dpi);
        // a list mask restricted to u positions, as a mask over uix
        const auto umask_of = [&](int mask) {
          int m = 0;
          for (int t = 0; t < nu; ++t)
            if ((mask >> upos[t]) & 1) m |= 1 << t;
          return m;
        };
        // d_S l at atom j over the theta positions of the list mask S
        const auto l_over = [&](int j, int mask) {
          int ix[K + 2], n = 0;
          for (int k = 0; k < L; ++k)
            if ((mask >> k) & 1) ix[n++] = idx[k];
          return La[j].at(ix, n);
        };
        double total = 0.0;
        const int cu = cmask & umask, ct = cmask & ~umask;
        const bool ab_theta = a < Pt && b < Pt, ab_u = a >= Pt && b >= Pt;
        if (ab_theta) {
          // d_C [pi_N (I_parent + sum_j p_j l_ab(c_j))]
          double X = 0.0;
          {  // the parent's information derivative over C_theta
            int ct_list[K > 0 ? K : 1], n = 0;
            for (int k = 2; k < L; ++k)
              if ((ct >> k) & 1) ct_list[n++] = idx[k];
            const int pab[2] = {a, b};
            X = PI.v[n][info_sym_position<Pt>(pab, 2)][n == 0 ? 0 : info_sym_position<Pt>(ct_list, n)];
          }
          for (int j = 0; j < Na; ++j) {  // + d_(C_theta) (p_j l_ab(c_j))
            double f[NM], B[NM];
            f[0] = 0.0;
            for (int m = 1; m <= full; ++m) f[m] = ((m & ~ct) == 0) ? l_over(j, m) : 0.0;
            info_bell(f, full, B);
            double s = 0.0;
            for (int S = ct;; S = (S - 1) & ct) {
              s += l_over(j, 3 | (ct ^ S)) * B[S];
              if (S == 0) break;
            }
            X += pa[j] * s;
          }
          total += dpi[Na * NM + umask_of(cu)] * X;
        } else if (ab_u) {
          // d_C [pi_N (1 - sum_j p_j) (-d_ab lambda_N)] = d_(C_u)[pi_N (-lambda_N,ab)] d_(C_theta)(1 - sum p_j)
          double Y = ct == 0 ? 1.0 : 0.0;
          for (int j = 0; j < Na; ++j) {
            double f[NM], B[NM];
            f[0] = 0.0;
            for (int m = 1; m <= full; ++m) f[m] = ((m & ~ct) == 0) ? l_over(j, m) : 0.0;
            info_bell(f, full, B);
            Y -= pa[j] * B[ct];
          }
          // d_(C_u) [pi_N (-lambda_N,ab)]: Leibniz over C_u; d_T lambda_N = -d_(T - first) pi_first,
          // T = {a, b} + the rest of C_u, whose first position is that of a
          double Z = 0.0;
          for (int S = cu;; S = (S - 1) & cu) {
            const int T = (cu ^ S) | 3;
            Z += dpi[Na * NM + umask_of(S)] * dpi[(idx[0] - Pt) * NM + umask_of(T ^ 1)];
            if (S == 0) break;
          }
          total += Z * Y;
        }
        // the atoms: d_C (q_j (-L_ab)) = -sum_(S in C) L_(ab + C - S) d_S q_j
        for (int j = 0; j < Na; ++j) {
          // d_M q_j over every list mask M: [no theta in M] d pi_j + d pi_N * d p_j
          double fl[NM], Bl[NM], dq[NM];
          fl[0] = 0.0;
          for (int m = 1; m <= full; ++m) fl[m] = ((m & umask) == 0) ? l_over(j, m) : 0.0;
          info_bell(fl, full, Bl);  // over theta-only masks: d p_j / p_j
          for (int m = 0; m <= full; ++m) {
            const int mt = m & ~umask, mu = m & umask;
            dq[m] = (mt == 0 ? dpi[j * NM + umask_of(mu)] : 0.0) + dpi[Na * NM + umask_of(mu)] * pa[j] * Bl[mt];
          }
          const double q = dq[0];
          // L = log q over every mask: B_M(L) = dq[M] / q, solved in increasing masks
          double Lq[NM], BL[NM];
          BL[0] = 1.0;
          Lq[0] = 0.0;
          for (int m = 1; m <= full; ++m) {
            const int low = m & -m, rest = m ^ low;
            double acc = 0.0;
            for (int sub = rest;; sub = (sub - 1) & rest) {
              const int U = sub | low;
              if (U != m) acc += Lq[U] * BL[m ^ U];
              if (sub == 0) break;
            }
            BL[m] = dq[m] / q;
            Lq[m] = BL[m] - acc;
          }
          double s = 0.0;
          for (int S = cmask;; S = (S - 1) & cmask) {
            s += Lq[3 | (cmask ^ S)] * dq[S];
            if (S == 0) break;
          }
          total -= s;
        }
        put(pair, pos, total);
      }
    }
}

}  // namespace laplace::distrib::detail_atom_mixture
