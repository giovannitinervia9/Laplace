// Derivatives, orders 1 to 5, of the log-density of a unit of a multivariate
// Gaussian (log-Cholesky, covariance or precision) some of whose components are
// known only to lie in an interval.
//
// With o the observed and c the censored components, k = |c|,
//   l = log f(y_o) + psi(m, V),  psi(m, V) = log Pr(a <= X <= b), X ~ N(m, V),
// m and V the mean and the covariance of Y_c given y_o.
//
// The table of psi. Its coordinates are the k means and then the entries
// V_ij, i >= j, packed by rows; an entry off the diagonal moves V_ij and V_ji
// together. F = exp(psi) satisfies the heat equation
//   dF/dV_ij = w_ij d^2 F / dm_i dm_j,  w_ij = 1 (i != j) or 1/2 (i = j),
// so a derivative of order q in V and a in m needs order a + 2 q in m.
//   Bulk: the derivatives of F over F are read from those in m
// (log_mvn_rect_derivs) and turned into those of log F by
//   k(x, R) = M(x, R) - sum_{A < R} k(x, A) M(R - A).
//   Tail: those of psi in m come from the cumulants of the truncated law
// (log_mvn_rect_log_derivs), and the equation on the log scale,
//   psi_{R + ij} = w_ij (psi_{R, i, j} + sum_{S <= R} psi_{S, i} psi_{R - S, j}),
// gives those in V, R any set of derivatives already taken.
//
// The conditional law, from the factor F of observed_unit.hpp, Phi_S its
// derivatives there, F_c. the rows of the censored components:
//   covariance, order (o, c):    V = F_cc F_cc',     m = mu_c + F_co z_o,
//   precision, order (m, c, o):  V = F_cc^-T F_cc^-1, m = mu_c - F_cc^-T F_oc' (y_o - mu_o),
// with derivatives along a set S of directions
//   covariance  F_S = F Phi_S,
//   precision   (F_cc^-1)_S = P_S F_cc^-1, P_S = -sum_{0 < A} Phi_A,cc P_{S-A}, P_0 = I.
// With u = (m, V), T^r the derivatives of order r of psi and i one direction of S,
//   T^r_S = sum_{A <= S-i} T^{r+1}_A . u_{S-A},   psi_S = sum_{A <= S-i} T^1_A . u_{S-A}.
// In psi_S only T^1 . u_S needs the full set. It is <X, C / 2 + s phi z_o'> plus
// terms in the entries of mu and L and products over proper subsets, X the
// matrix under low() in Phi_S, G the symmetric matrix of dpsi/dV, g = dpsi/dm:
//   covariance  s = 1,   phi = F_cc' g,    C = 2 F_cc' G F_cc,
//   precision   s = -1,  phi = F_cc^-1 g,  C = -2 F_cc^-1 G F_cc^-T.
//
// With Scaled = true, d parameters e_0, ..., e_{d-1} follow the matrix ones;
// for an interval component i, E_i = exp(-e_i) scales its conditional mean and
// covariance to m'_i = m_i E_i and V'_ij = V_ij E_i E_j (E_i = 1 otherwise),
// so psi(m', V') is read on the narrow-box rule when it applies, and the chain
// rule composes the raw derivatives (m_A, V_A) with those of E_i and E_i E_j.
//
// The functions marked LAPLACE_HD_NOINLINE here and in elliptical_copula_unit.hpp are the large ones that a kernel
// calls in many places. Copied into each place, the outer pass of a censored copula, which holds the plain and the
// scaled form of this law, needs more than 20 GB of nvcc; called, it needs about 2.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/observed_unit.hpp>
#include <laplace/math/mvn_narrow_rect.hpp>
#include <laplace/math/mvnormal.hpp>

namespace laplace::distrib::detail_mv_unit {

/// Largest number of censored components of a unit.
inline constexpr int max_censored = 3;

/// log Pr below which the derivatives come from the cumulants of the truncated law, for k censored components with
/// covariance V, packed by rows. The cumulants are accurate to rounding with one component, and with two close to a
/// singular V. Otherwise they lose digits when the correlations are strong. The recursion loses them far in the tail,
/// and sooner close to a singular V.
LAPLACE_HD double censored_tail_threshold(int k, const double* V) {
  if (k == 1) return -6.0;
  bool strong = V[1] * V[1] > 0.96 * (V[0] * V[2]);
  if (k == 2) return strong ? -6.0 : -30.0;
  strong = strong || V[3] * V[3] > 0.96 * (V[0] * V[5]) || V[4] * V[4] > 0.96 * (V[2] * V[5]);
  return strong ? -30.0 : -50.0;
}

/// Width of an interval, in conditional standard deviations, below which one or two components take the narrow-box rule: the
/// derivatives of bulk() lose digits with the product of the widths (3e-11 with two intervals of 0.01). Three components
/// take the rule wherever it applies, at every order: the value and the Hessian, asked most often, cost a fifth.
inline constexpr double narrow_box_width = 0.1;

struct rect_log_table {
  int k = 1;  // coordinates of the rectangle
  int n = 0;  // highest order

  LAPLACE_HD int coords() const { return k + k * (k + 1) / 2; }
  // the sorted tuples of coordinates of length 0..n, by length and then lexicographic
  LAPLACE_HD int size() const { return math::detail_mvnormal::tuples_upto(coords(), n); }

  LAPLACE_HD int scratch_size(bool narrow = false) const {
    namespace mn = math::detail_mvnormal;
    if (n == 0) {
      int s = math::mvn_rect_scratch(k);
      if (narrow) {
        const int nr = math::mvn_narrow_rect_scratch(k, 0);
        if (nr > s) s = nr;
      }
      return s;
    }
    const int N = 2 * n;
    const int bulk = mn::tuples_upto(k, N) + size() + math::mvn_rect_derivs_scratch(k, N);
    const int tail = heat_size(n + 1) + math::mvn_rect_log_derivs_scratch(k, N);
    int s = bulk > tail ? bulk : tail;
    if (narrow) {
      const int nr = heat_size(n + 1) + math::mvn_narrow_rect_scratch(k, N);
      if (nr > s) s = nr;
    }
    return s;
  }

  // log F of (lo, hi], limits relative to the mean, V packed; out[size()], out[0] = log F.
  // With F = 0 the derivatives are NaN.
  LAPLACE_HD_NOINLINE double fill(const double* lo, const double* hi, const double* V, double* out, double* w,
                         bool narrow = false) const {
    if (narrow) {
      const double width = math::mvn_narrow_rect_width(k, lo, hi, V);
      if (width > 0.0 && (k == 3 || width < narrow_box_width)) {
        if (n == 0) {
          double dummy[1];
          out[0] = math::log_mvn_narrow_rect_log_derivs(k, 0, lo, hi, V, dummy, w);
          return out[0];
        }
        out[0] = math::log_mvn_narrow_rect_log_derivs(k, 2 * n, lo, hi, V, w, w + heat_size(n + 1));
        if (!(out[0] > -HUGE_VAL)) {
          const int nt = size();
          for (int q = 1; q < nt; ++q) out[q] = math::detail::quiet_nan();
          return out[0];
        }
        heat(out, w);
        return out[0];
      }
    }
    out[0] = math::log_mvn_rect(k, lo, hi, V, w);
    if (n == 0) return out[0];
    if (!(out[0] > -HUGE_VAL)) {
      const int nt = size();
      for (int q = 1; q < nt; ++q) out[q] = math::detail::quiet_nan();
      return out[0];
    }
    if (out[0] < censored_tail_threshold(k, V)) tail(lo, hi, V, out, w);
    else bulk(lo, hi, V, out, w);
    return out[0];
  }

  LAPLACE_HD static void pair_of(int p, int& i, int& j) {
    i = 0;
    while (p > i) p -= ++i;
    j = p;
  }

  LAPLACE_HD static void sort(int len, int* t) {
    for (int a = 1; a < len; ++a) {
      const int x = t[a];
      int b = a;
      for (; b > 0 && t[b - 1] > x; --b) t[b] = t[b - 1];
      t[b] = x;
    }
  }

  LAPLACE_HD void bulk(const double* lo, const double* hi, const double* V, double* out, double* w) const {
    namespace mn = math::detail_mvnormal;
    const int m = coords(), N = 2 * n;
    double* const f = w;
    double* const M = f + mn::tuples_upto(k, N);
    math::log_mvn_rect_derivs(k, N, lo, hi, V, f, M + size());
    constexpr int max_order = 5;
    int t[max_order], s[2 * max_order], A[max_order], B[max_order];
    for (int r = 1; r <= n; ++r) {
      for (int q = 0; q < r; ++q) t[q] = 0;
      int pos = mn::tuples_upto(m, r - 1);
      // r <= max_order, the size of the arrays: written in the bound, where the compiler sees it
      const int n_splits = (1 << (r < max_order ? r - 1 : max_order - 1)) - 1;
      do {
        int len = 0;
        double c = 1.0;
        for (int q = 0; q < r; ++q) {
          if (t[q] < k) {
            s[len++] = t[q];
            c = -c;
          } else {
            int i, j;
            pair_of(t[q] - k, i, j);
            s[len++] = i;
            s[len++] = j;
            if (i == j) c *= 0.5;
          }
        }
        sort(len, s);
        M[pos] = c * f[mn::tuples_upto(k, len - 1) + mn::tuple_rank(k, len, s)];
        // the first index stays in the block of the cumulant
        double v = M[pos];
        for (int S = 0; S < n_splits; ++S) {
          int na = 1, nb = 0;
          A[0] = t[0];
          for (int q = 1; q < r; ++q) ((S >> (q - 1)) & 1 ? A[na++] : B[nb++]) = t[q];
          v -= out[mn::tuples_upto(m, na - 1) + mn::tuple_rank(m, na, A)] *
               M[mn::tuples_upto(m, nb - 1) + mn::tuple_rank(m, nb, B)];
        }
        out[pos++] = v;
      } while (mn::next_tuple(m, r, t));
    }
  }

  // The tail's table: for every sorted tuple of q entries of V, the derivatives in m up to order 2 (n - q).
  LAPLACE_HD int heat_size(int levels) const {
    namespace mn = math::detail_mvnormal;
    int s = 0;
    for (int q = 0; q < levels; ++q) s += mn::tuples(k * (k + 1) / 2, q) * mn::tuples_upto(k, 2 * (n - q));
    return s;
  }

  LAPLACE_HD int heat_at(int q, const int* R, int a, const int* t) const {
    namespace mn = math::detail_mvnormal;
    return heat_size(q) + mn::tuple_rank(k * (k + 1) / 2, q, R) * mn::tuples_upto(k, 2 * (n - q)) +
           mn::tuples_upto(k, a - 1) + mn::tuple_rank(k, a, t);
  }

  LAPLACE_HD void tail(const double* lo, const double* hi, const double* V, double* out, double* w) const {
    math::log_mvn_rect_log_derivs(k, 2 * n, lo, hi, V, w, w + heat_size(n + 1));
    heat(out, w);
  }

  LAPLACE_HD void heat(double* out, double* w) const {
    namespace mn = math::detail_mvnormal;
    const int m = coords(), np = k * (k + 1) / 2;
    double* const G = w;
    int R[5], t[10], u[12], R1[5], R2[5], t1[12], t2[12];
    for (int a = 1; a <= 2 * n; a += 2)  // d/dm = -d/dshift
      for (int q = mn::tuples_upto(k, a - 1); q < mn::tuples_upto(k, a); ++q) G[q] = -G[q];
    for (int q = 1; q <= n; ++q) {
      for (int c = 0; c < q; ++c) R[c] = 0;
      do {
        int i, j;
        pair_of(R[q - 1], i, j);
        const double wij = i == j ? 0.5 : 1.0;
        for (int a = 0; a <= 2 * (n - q); ++a) {
          for (int c = 0; c < a; ++c) t[c] = 0;
          do {
            for (int c = 0; c < a; ++c) u[c] = t[c];
            u[a] = i;
            u[a + 1] = j;
            sort(a + 2, u);
            double v = G[heat_at(q - 1, R, a + 2, u)];
            for (int S = 0; S < (1 << (q - 1)); ++S) {
              int q1 = 0, q2 = 0;
              for (int c = 0; c < q - 1; ++c) ((S >> c) & 1 ? R1[q1++] : R2[q2++]) = R[c];
              for (int T = 0; T < (1 << a); ++T) {
                int a1 = 0, a2 = 0;
                for (int c = 0; c < a; ++c) ((T >> c) & 1 ? t1[a1++] : t2[a2++]) = t[c];
                t1[a1++] = i;
                t2[a2++] = j;
                sort(a1, t1);
                sort(a2, t2);
                v += G[heat_at(q1, R1, a1, t1)] * G[heat_at(q2, R2, a2, t2)];
              }
            }
            G[heat_at(q, R, a, t)] = wij * v;
          } while (a > 0 && mn::next_tuple(k, a, t));
        }
      } while (mn::next_tuple(np, q, R));
    }
    for (int r = 1; r <= n; ++r) {
      for (int c = 0; c < r; ++c) t[c] = 0;
      int pos = mn::tuples_upto(m, r - 1);
      do {
        int a = 0;
        while (a < r && t[a] < k) ++a;
        for (int c = a; c < r; ++c) R[c - a] = t[c] - k;
        out[pos++] = G[heat_at(r - a, R, a, t)];
      } while (mn::next_tuple(m, r, t));
    }
  }
};

// Rank of a sorted tuple of length r in the order that compares its largest index first.
LAPLACE_HD int colex_rank(int r, const int* t) {
  int q = 0;
  for (int j = 0; j < r; ++j) q += math::detail_mvnormal::binom(t[j] + j, j + 1);
  return q;
}

// The rule (the interface of observed_elliptical) of a unit with censored components. The response is a record of 2 d
// numbers, the lower and then the upper ends. A component is observed when they are equal, missing when the lower one
// is NaN or -inf and the upper one is NaN or +inf, censored otherwise. A record that is not valid (a NaN lower end with
// a finite upper one, a NaN upper end with a finite lower one, a lower end above the upper, equal infinite ends, more
// than max_censored censored components) gives NaN.
template <bool Precision, bool Scaled = false>
struct censored_gaussian {
  using base_type = observed_elliptical<Precision, gaussian_radial>;
  base_type base;
  int d;

  struct unit_type : base_type::unit_type {
    bool valid = true;
    int k = 0;        // censored components
    int m = 0;        // coordinates of u = (m, V)
    int c0 = 0;       // first censored row
    double psi = 0.0;
    double* T = nullptr;   // derivatives of psi in u: block r at tuples_upto(m, r - 1), by colex_rank
    int* up = nullptr;     // rank of t + {c}: at m tuples_upto(m, r - 1) + rank(t) m + c, t of length r
    double* phi = nullptr;  // k
    double* C = nullptr;    // k x k
    double* W = nullptr;    // n x d: weights of the entries of B_S in T^1 . u_S
    double* wmu = nullptr;  // n: weights of mu_S
    double* q0 = nullptr;   // k: F_oc' (y_o - mu_o) (precision)
    int* is_interval = nullptr;  // d: 1 if component has two finite ends (Scaled)
    double* m0r = nullptr;       // k: raw conditional mean (Scaled)
    double* V0r = nullptr;       // k (k + 1) / 2: raw conditional covariance (Scaled)
    double* E0 = nullptr;        // k: exp(-e_i) for censored components (Scaled)
    double* gr = nullptr;        // m: raw gradient dpsi/du (Scaled)
  };

  LAPLACE_HD explicit censored_gaussian(int dim) : base(dim), d(dim) {}

  LAPLACE_HD int param_size() const { return base.param_size() + (Scaled ? d : 0); }
  LAPLACE_HD int dir_size() const { return 0; }

  LAPLACE_HD int k_max() const { return d < max_censored ? d : max_censored; }

  LAPLACE_HD int unit_size(int order) const {
    namespace mn = math::detail_mvnormal;
    const rect_log_table t{k_max(), order};
    const int m = t.coords(), k = k_max();
    const int extra = Scaled ? (d + 1) / 2 + 2 * k + k * (k + 1) / 2 + m : 0;
    return base.unit_size(order) + (d + 1) / 2 + t.size() + (m * mn::tuples_upto(m, order - 1) + 1) / 2 + 2 * k + k * k +
           d * d + d + 3 * k + k * (k + 1) / 2 + t.size() + extra + t.scratch_size(Scaled);
  }

  // the vectors of the observed part, then: u; K_c' phi and Phi_c.' phi (d each); and
  //   covariance  F_c. Phi_S (k d)
  //   precision   P (k k), h = (F_oc' r)_S, q = F_oc' r_S, Phi_cc phi, Phi_cc' q0, P phi (k each), Phi_oc phi (d)
  // and the derivatives of T^r, r = 1 .. order - 1 (and raw u_S of 9 numbers when Scaled)
  LAPLACE_HD int vec_size() const { return vec_size(5); }
  LAPLACE_HD int vec_size(int order) const { return off_raw(order) + (Scaled ? 9 : 0); }

  LAPLACE_HD bool active(const unit_type& u, int p) const {
    if (!u.valid) return true;  // the derivatives of a record that is not valid are NaN
    if constexpr (Scaled) {
      if (p >= base.param_size()) return u.is_interval[p - base.param_size()] != 0;
    }
    if (Precision && u.k > 0) return true;
    return base.active(u, p);
  }

  // 0 observed, 1 censored, 2 missing, -1 not valid
  LAPLACE_HD static int component_state(double lower, double upper) {
    const double inf = math::detail::pos_inf();
    if (lower != lower) return upper != upper || upper == inf ? 2 : -1;
    if (upper != upper || lower > upper) return -1;
    if (lower == upper) return lower == inf || lower == -inf ? -1 : 0;
    return lower == -inf && upper == inf ? 2 : 1;
  }

  LAPLACE_HD_NOINLINE unit_type prepare(const double* y, const double* par, const double* g, int order, double* w) const {
    namespace mn = math::detail_mvnormal;
    double* p = w + base.unit_size(order);
    auto take = [&p](int c) {
      double* const q = p;
      p += c;
      return q;
    };
    int* const state = reinterpret_cast<int*>(take((d + 1) / 2));
    int* is_int = nullptr;
    if constexpr (Scaled) is_int = reinterpret_cast<int*>(take((d + 1) / 2));
    const double* const upper = y + d;
    const double inf = math::detail::pos_inf();
    int k = 0;
    bool valid = true;
    for (int i = 0; i < d; ++i) {
      state[i] = component_state(y[i], upper[i]);
      if constexpr (Scaled) is_int[i] = (state[i] == 1 && y[i] > -inf && upper[i] < inf) ? 1 : 0;
      if (state[i] < 0) valid = false;
      if (state[i] == 1) ++k;
    }
    if (k > max_censored) valid = false;
    if (!valid)
      for (int i = 0; i < d; ++i) state[i] = 2;

    unit_type u{};
    static_cast<typename base_type::unit_type&>(u) = base.prepare(y, par, g, order, w, state);
    u.valid = valid;
    if constexpr (Scaled) u.is_interval = is_int;
    if (!valid || k == 0) return u;

    const int n = u.n, m0 = u.m0, m1 = u.m1;
    const rect_log_table table{k, order};
    const int m = table.coords();
    u.k = k;
    u.m = m;
    u.c0 = Precision ? m0 - k : m1;
    const int c0 = u.c0;
    u.T = take(table.size());
    u.up = reinterpret_cast<int*>(take((m * mn::tuples_upto(m, order - 1) + 1) / 2));
    u.phi = take(k);
    u.q0 = take(k);
    u.C = take(k * k);
    u.W = take(d * d);
    u.wmu = take(d);
    if constexpr (Scaled) {
      u.m0r = take(k);
      u.V0r = take(k * (k + 1) / 2);
      u.E0 = take(k);
      u.gr = take(m);
    }
    double* const lo = take(k);
    double* const hi = take(k);
    double* const mean = take(k);
    double* const V = take(k * (k + 1) / 2);
    double* const lex = take(table.size());

    // the conditional law
    for (int i = 0; i < k; ++i) {
      double s = 0.0;
      u.q0[i] = 0.0;
      if constexpr (!Precision) {
        for (int l = 0; l < m1; ++l) s += u.F[(c0 + i) * n + l] * u.z0[l];
      } else {
        for (int l = m0; l < n; ++l) u.q0[i] += u.F[l * n + c0 + i] * (y[u.perm[l]] - par[u.perm[l]]);
      }
      mean[i] = par[u.perm[c0 + i]] + s;
      for (int j = 0; j <= i; ++j) {
        s = 0.0;
        if constexpr (!Precision) {
          for (int l = 0; l <= j; ++l) s += u.F[(c0 + i) * n + c0 + l] * u.F[(c0 + j) * n + c0 + l];
        } else {
          for (int l = i; l < k; ++l) s += u.Fi[(c0 + l) * n + c0 + i] * u.Fi[(c0 + l) * n + c0 + j];
        }
        V[i * (i + 1) / 2 + j] = s;
      }
    }
    for (int i = 0; i < k; ++i) {
      if constexpr (Precision)
        for (int l = i; l < k; ++l) mean[i] -= u.Fi[(c0 + l) * n + c0 + i] * u.q0[l];
      if constexpr (!Scaled) {
        lo[i] = y[u.perm[c0 + i]] - mean[i];
        hi[i] = upper[u.perm[c0 + i]] - mean[i];
      }
    }
    if constexpr (Scaled) {
      const int pb = base.param_size();
      for (int i = 0; i < k; ++i) {
        const int comp = u.perm[c0 + i];
        u.m0r[i] = mean[i];
        u.E0[i] = u.is_interval[comp] ? math::exp(-par[pb + comp]) : 1.0;
        lo[i] = y[comp] - mean[i] * u.E0[i];
        hi[i] = upper[comp] - mean[i] * u.E0[i];
        for (int j = 0; j <= i; ++j) {
          const int ij = i * (i + 1) / 2 + j;
          u.V0r[ij] = V[ij];
          V[ij] *= u.E0[i] * u.E0[j];
        }
      }
    }

    u.psi = table.fill(lo, hi, V, lex, p, Scaled);
    if (order == 0) return u;
    int t[5], v[6];
    u.T[0] = u.psi;
    for (int r = 1; r <= order; ++r) {
      for (int q = 0; q < r; ++q) t[q] = 0;
      const int at = mn::tuples_upto(m, r - 1);
      int pos = at;
      do {
        u.T[at + colex_rank(r, t)] = lex[pos++];
      } while (mn::next_tuple(m, r, t));
    }
    for (int r = 1; r < order; ++r) {
      for (int q = 0; q < r; ++q) t[q] = 0;
      do {
        int* const row = u.up + m * (mn::tuples_upto(m, r - 1) + colex_rank(r, t));
        for (int c = 0; c < m; ++c) {
          int q = r;
          for (; q > 0 && t[q - 1] > c; --q) v[q] = t[q - 1];
          v[q] = c;
          while (--q >= 0) v[q] = t[q];
          row[c] = colex_rank(r + 1, v);
        }
      } while (mn::next_tuple(m, r, t));
    }

    // phi and C
    const double* gu = u.T + 1;
    if constexpr (Scaled) {
      const double* const T1 = u.T + 1;
      for (int i = 0; i < k; ++i) {
        u.gr[i] = T1[i] * u.E0[i];
        for (int j = 0; j <= i; ++j) {
          const int ij = i * (i + 1) / 2 + j;
          u.gr[k + ij] = T1[k + ij] * u.E0[i] * u.E0[j];
        }
      }
      gu = u.gr;
    }
    auto G = [&](int i, int j) {
      return i == j ? gu[k + i * (i + 1) / 2 + i] : 0.5 * gu[k + (i > j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i)];
    };
    // R = F_cc' or F_cc^-1
    auto R = [&](int i, int j) { return Precision ? u.Fi[(c0 + i) * n + c0 + j] : u.F[(c0 + j) * n + c0 + i]; };
    const double sc = Precision ? -2.0 : 2.0;
    for (int i = 0; i < k; ++i) {
      u.phi[i] = 0.0;
      for (int j = 0; j < k; ++j) {
        u.phi[i] += R(i, j) * gu[j];
        double s = 0.0;
        for (int a = 0; a < k; ++a)
          for (int b = 0; b < k; ++b) s += R(i, a) * G(a, b) * R(j, b);
        u.C[i * k + j] = sc * s;
      }
    }

    // the weights of K_S: C K0_c + s phi a0' on the censored rows, s z0 (K0_c' phi)' on the observed ones; W = F^-T of it
    const double sg = Precision ? -1.0 : 1.0;
    for (int j = 0; j < d; ++j) {
      double kphi = 0.0;
      for (int i = 0; i < k; ++i) kphi += u.K0[(c0 + i) * d + j] * u.phi[i];
      for (int l = 0; l < n; ++l) u.W[l * d + j] = 0.0;
      for (int l = 0; l < n; ++l) {
        double s = 0.0;
        if (l >= c0 && l < c0 + k) {
          for (int i = 0; i < k; ++i) s += u.C[(l - c0) * k + i] * u.K0[(c0 + i) * d + j];
          s += sg * u.phi[l - c0] * u.a0[j];
        } else if (l >= m0 && l < m1) {
          s = sg * u.z0[l] * kphi;
        } else {
          continue;
        }
        for (int q = 0; q <= l; ++q) u.W[q * d + j] += u.Fi[l * n + q] * s;
      }
    }
    // those of mu_S: g on the censored rows; -F_oo^-T F_co' g (covariance) or F_oc phi (precision) on the observed ones
    for (int l = 0; l < n; ++l) u.wmu[l] = 0.0;
    for (int i = 0; i < k; ++i) u.wmu[c0 + i] = gu[i];
    for (int l = m0; l < m1; ++l) {
      if constexpr (Precision) {
        for (int i = 0; i < k; ++i) u.wmu[l] += u.F[l * n + c0 + i] * u.phi[i];
      } else {
        double f = 0.0;
        for (int i = 0; i < k; ++i) f += u.F[(c0 + i) * n + l] * gu[i];
        for (int q = 0; q <= l; ++q) u.wmu[q] -= u.Fi[l * n + q] * f;
      }
    }
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    return u.valid ? base.value(u) + u.psi : math::detail::quiet_nan();
  }

  LAPLACE_HD void single(const unit_type& u, const double* x, double* dir, double* vec) const {
    (void)dir;
    const double* xs[5] = {x, nullptr, nullptr, nullptr, nullptr};
    const double* v[2] = {nullptr, nullptr};
    node(u, 1, xs, v, vec);
  }

  LAPLACE_HD void subset(const unit_type& u, int S, const double* const* x, const double* const* dir,
                         const double* const* v, double* vec) const {
    (void)dir;
    node(u, S, x, v, vec);
  }

  LAPLACE_HD_NOINLINE double derivative(const unit_type& u, int S, const double* const* x, const double* const* dir,
                               const double* const* v, double* tmp) const {
    if (!u.valid) return math::detail::quiet_nan();
    const double l = base.derivative(u, S, x, dir, v, tmp);
    if (u.k == 0) return l;
    const int c = popcount5(S), n = u.n, k = u.k, c0 = u.c0, m0 = u.m0, m1 = u.m1;
    const int P = param_size();

    // T^1 . u_S: the entries of mu and L
    double s = 0.0;
    for (int r = 0; r < n; ++r) {
      const int i = u.perm[r];
      const int row = d + i * (i + 1) / 2;
      const double* const Wr = u.W + r * d;
      double t = u.e[(c - 1) * d + i];
      for (int q = 0; q < c; ++q) t *= x[q][row + i];
      s += Wr[i] * t;
      if (c == 1 || !u.linear) {
        for (int j = 0; j < i; ++j) s += Wr[j] * theta_S(u.g, P, S, c, x, row + j);
        s += u.wmu[r] * theta_S(u.g, P, S, c, x, i);
      }
    }
    // the products over the proper subsets
    const int off_phi = base.off_phi(), off_z = base.off_z(), off_w = base.off_w(), off_a = base.off_a(),
              off_b = base.off_b();
    double chain = 0.0;
    for (int A = (S - 1) & S; A > 0; A = (A - 1) & S) {
      const double* const vA = v[A];
      const double* const vC = v[S ^ A];
      const double* const PhA = vA + off_phi;
      const double* const PhC = vC + off_phi;
      const double sg = Precision ? -1.0 : 1.0;
      s += sg * (dot(d, vA + off_kf(), vC + off_a) - dot(m1, vA + off_pf(), vC + off_b));
      if constexpr (!Precision) {
        s += dot(m1, vA + off_pf(), vC + off_z);
      } else {
        for (int i = 0; i < k; ++i) {
          s += vA[off_h0() + i] * vC[off_pp() + i] - vA[off_pp() + i] * vC[off_h() + i] - vA[off_cf() + i] * vC[off_q() + i];
          for (int j = 0; j < k; ++j) {
            double t = 0.0;
            for (int q = 0; q <= i; ++q) t += PhA[(c0 + i) * n + c0 + q] * vC[off_p() + q * k + j];
            s += u.C[i * k + j] * t;
          }
        }
        for (int l2 = m0; l2 < n; ++l2) s -= vA[off_of() + l2] * vC[off_w + l2];
      }
      if (A & 1) {
        // <C, .> of products symmetric in A and S - A, each pair once
        for (int i = 0; i < k; ++i)
          for (int j = 0; j < k; ++j) {
            double t = dot(d, vA + (c0 + i) * d, vC + (c0 + j) * d);
            if constexpr (Precision) {
              t -= dot((i < j ? i : j) + c0 + 1, PhA + (c0 + i) * n, PhC + (c0 + j) * n);
              for (int q = 0; q < k; ++q) t -= vA[off_p() + q * k + i] * vC[off_p() + q * k + j];
            } else {
              t -= dot(m1, PhA + (c0 + i) * n, PhC + (c0 + j) * n);
            }
            s += u.C[i * k + j] * t;
          }
      } else {
        chain += dot(u.m, vA + off_t(), vC + off_u());
      }
    }
    if constexpr (Scaled) {
      const double* const T1 = u.T + 1;
      for (int A = (S - 1) & S;; A = (A - 1) & S) {
        const int B = S ^ A;
        const double* const rA = A == 0 ? nullptr : v[A] + off_raw(u.order);
        for (int i = 0; i < k; ++i) {
          const double r = rA ? rA[i] : u.m0r[i];
          s += T1[i] * r * scale_term(u, x, B, i, i, 0);
          for (int j = 0; j <= i; ++j) {
            const int ij = i * (i + 1) / 2 + j;
            const double rv = rA ? rA[k + ij] : u.V0r[ij];
            s += T1[k + ij] * rv * scale_term(u, x, B, k + ij, i, j);
          }
        }
        if (A == 0) break;
      }
    }
    return l + s + chain;
  }

 private:
  LAPLACE_HD int off_u() const { return base.vec_size(); }
  LAPLACE_HD int off_kf() const { return off_u() + 9; }
  LAPLACE_HD int off_pf() const { return off_kf() + d; }
  LAPLACE_HD int off_p() const { return off_pf() + d; }  // or F_c. Phi_S
  LAPLACE_HD int off_h() const { return off_p() + 9; }
  LAPLACE_HD int off_q() const { return off_h() + 3; }
  LAPLACE_HD int off_cf() const { return off_q() + 3; }
  LAPLACE_HD int off_h0() const { return off_cf() + 3; }
  LAPLACE_HD int off_pp() const { return off_h0() + 3; }
  LAPLACE_HD int off_of() const { return off_pp() + 3; }
  LAPLACE_HD int off_t() const { return Precision ? off_of() + d : off_p() + 3 * d; }
  LAPLACE_HD int off_raw(int order) const {
    return off_t() +
           (order > 1 ? math::detail_mvnormal::tuples_upto(rect_log_table{k_max(), 0}.coords(), order - 1) - 1 : 0);
  }

  LAPLACE_HD double scale_term(const unit_type& u, const double* const* x, int B, int c, int i, int j) const {
    const int pb = base.param_size();
    const int ci = u.perm[u.c0 + i];
    const bool ai = u.is_interval[ci] != 0;
    if (c < u.k) {
      double s = u.E0[i];
      for (int mask = B; mask > 0; mask &= mask - 1) {
        const int q = base_type::first_bit(mask);
        s *= ai ? -x[q][pb + ci] : 0.0;
      }
      return s;
    }
    const int cj = u.perm[u.c0 + j];
    const bool aj = u.is_interval[cj] != 0;
    double s = u.E0[i] * u.E0[j];
    for (int mask = B; mask > 0; mask &= mask - 1) {
      const int q = base_type::first_bit(mask);
      const double xi = ai ? x[q][pb + ci] : 0.0;
      const double xj = aj ? x[q][pb + cj] : 0.0;
      s *= -(xi + xj);
    }
    return s;
  }

  LAPLACE_HD_NOINLINE void node(const unit_type& u, int S, const double* const* x, const double* const* v, double* vec) const {
    if (!u.valid) return;
    if (S & (S - 1)) base.subset(u, S, x, nullptr, v, vec);
    else base.single(u, x[base_type::first_bit(S)], nullptr, vec);
    if (u.k == 0) return;
    namespace mn = math::detail_mvnormal;
    const int c = popcount5(S), n = u.n, k = u.k, c0 = u.c0, m0 = u.m0, m1 = u.m1, m = u.m;
    const int P = param_size();
    const double* const K = vec;
    const double* const Phi = vec + base.off_phi();
    double* const du = vec + off_u();
    double* const kf = vec + off_kf();
    double* const pf = vec + off_pf();
    for (int j = 0; j < d; ++j) kf[j] = pf[j] = 0.0;
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < d; ++j) kf[j] += u.phi[i] * K[(c0 + i) * d + j];
      for (int j = 0; j <= c0 + i; ++j) pf[j] += u.phi[i] * Phi[(c0 + i) * n + j];
      du[i] = theta_S(u.g, P, S, c, x, u.perm[c0 + i]);
    }
    for (int q = k; q < m; ++q) du[q] = 0.0;

    if constexpr (!Precision) {
      double* const Fc = vec + off_p();  // k x n
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j) {
          double s = 0.0;
          for (int l = j; l <= c0 + i; ++l) s += u.F[(c0 + i) * n + l] * Phi[l * n + j];
          Fc[i * n + j] = s;
        }
      for (int A = S;; A = (A - 1) & S) {
        const double* const FA = A == S ? Fc : A == 0 ? u.F + c0 * n : v[A] + off_p();
        const double* const FC = A == 0 ? Fc : A == S ? u.F + c0 * n : v[S ^ A] + off_p();
        const double* const zC = A == 0 ? vec + base.off_z() : A == S ? u.z0 : v[S ^ A] + base.off_z();
        for (int i = 0; i < k; ++i) {
          du[i] += dot(m1, FA + i * n, zC);
          for (int j = 0; j <= i; ++j) du[k + i * (i + 1) / 2 + j] += dot(k, FA + i * n + m1, FC + j * n + m1);
        }
        if (A == 0) break;
      }
    } else {
      double* const Pr = vec + off_p();
      double* const h = vec + off_h();
      double* const q = vec + off_q();
      double* const cf = vec + off_cf();
      double* const hp = vec + off_h0();
      double* const pp = vec + off_pp();
      double* const of = vec + off_of();
      for (int i = 0; i < k * k; ++i) Pr[i] = 0.0;
      for (int A = S; A > 0; A = (A - 1) & S) {
        const double* const PA = A == S ? Phi : v[A] + base.off_phi();
        for (int i = 0; i < k; ++i)
          for (int j = 0; j < k; ++j) {
            if (A == S) {
              if (j <= i) Pr[i * k + j] -= PA[(c0 + i) * n + c0 + j];
              continue;
            }
            const double* const PC = v[S ^ A] + off_p();
            for (int l = 0; l <= i; ++l) Pr[i * k + j] -= PA[(c0 + i) * n + c0 + l] * PC[l * k + j];
          }
      }
      for (int i = 0; i < k; ++i) q[i] = 0.0;
      if (c == 1 || !u.linear)
        for (int l = m0; l < n; ++l) {
          const double t = theta_S(u.g, P, S, c, x, u.perm[l]);
          for (int i = 0; i < k; ++i) q[i] -= u.F[l * n + c0 + i] * t;
        }
      for (int i = 0; i < k; ++i) {
        h[i] = q[i];
        for (int A = S; A > 0; A = (A - 1) & S) {
          const double* const PA = A == S ? Phi : v[A] + base.off_phi();
          const double* const qC = A == S ? u.q0 : v[S ^ A] + off_q();
          const double* const wC = A == S ? u.z0 : v[S ^ A] + base.off_w();
          for (int l = i; l < k; ++l) h[i] += PA[(c0 + l) * n + c0 + i] * qC[l];
          for (int l = m0; l < n; ++l) h[i] += PA[l * n + c0 + i] * wC[l];
        }
        cf[i] = hp[i] = pp[i] = 0.0;
        for (int l = 0; l < k; ++l) {
          if (l <= i) cf[i] += Phi[(c0 + i) * n + c0 + l] * u.phi[l];
          if (l >= i) hp[i] += Phi[(c0 + l) * n + c0 + i] * u.q0[l];
          pp[i] += Pr[i * k + l] * u.phi[l];
        }
      }
      for (int l = 0; l < n; ++l) {
        of[l] = 0.0;
        if (l >= m0)
          for (int i = 0; i < k; ++i) of[l] += Phi[l * n + c0 + i] * u.phi[i];
      }
      // m_S = mu_S - sum J_A' h_{S-A}, V_S = sum J_A' J_{S-A}, J_A = P_A F_cc^-1
      double J[2][9];
      auto fill_J = [&](int A, double* out) {
        const double* const PA = A == 0 ? nullptr : A == S ? Pr : v[A] + off_p();
        for (int i = 0; i < k; ++i)
          for (int j = 0; j < k; ++j) {
            double s = 0.0;
            if (PA == nullptr) s = u.Fi[(c0 + i) * n + c0 + j];
            else
              for (int l = j; l < k; ++l) s += PA[i * k + l] * u.Fi[(c0 + l) * n + c0 + j];
            out[i * k + j] = s;
          }
      };
      for (int A = S;; A = (A - 1) & S) {
        const double* const hC = A == 0 ? h : A == S ? u.q0 : v[S ^ A] + off_h();
        fill_J(A, J[0]);
        fill_J(S ^ A, J[1]);
        for (int i = 0; i < k; ++i) {
          for (int l = 0; l < k; ++l) du[i] -= J[0][l * k + i] * hC[l];
          for (int j = 0; j <= i; ++j)
            for (int l = 0; l < k; ++l) du[k + i * (i + 1) / 2 + j] += J[0][l * k + i] * J[1][l * k + j];
        }
        if (A == 0) break;
      }
    }

    if constexpr (Scaled) {
      double* const raw = vec + off_raw(u.order);
      for (int q = 0; q < m; ++q) {
        raw[q] = du[q];
        du[q] = 0.0;
      }
      for (int A = S;; A = (A - 1) & S) {
        const int B = S ^ A;
        const double* const rA = A == S ? raw : A == 0 ? nullptr : v[A] + off_raw(u.order);
        for (int i = 0; i < k; ++i) {
          const double r = rA ? rA[i] : u.m0r[i];
          du[i] += r * scale_term(u, x, B, i, i, 0);
          for (int j = 0; j <= i; ++j) {
            const int ij = i * (i + 1) / 2 + j;
            const double rv = rA ? rA[k + ij] : u.V0r[ij];
            du[k + ij] += rv * scale_term(u, x, B, k + ij, i, j);
          }
        }
        if (A == 0) break;
      }
    }

    // T^r_S
    const int lb = S & -S;
    const int rest = S ^ lb;
    for (int r = 1; r <= u.order - c; ++r) {
      const int at = mn::tuples_upto(m, r - 1), nt = mn::tuples(m, r), next = mn::tuples_upto(m, r);
      const int* const up = u.up + m * at;
      double* const out = vec + off_t() + at - 1;
      for (int q = 0; q < nt; ++q) out[q] = 0.0;
      for (int A = rest;; A = (A - 1) & rest) {
        const double* const hi = A == 0 ? u.T + next : v[A] + off_t() + next - 1;
        const double* const uC = A == 0 ? du : v[S ^ A] + off_u();
        for (int q = 0; q < nt; ++q)
          for (int a = 0; a < m; ++a) out[q] += hi[up[q * m + a]] * uC[a];
        if (A == 0) break;
      }
    }
  }
};

}  // namespace laplace::distrib::detail_mv_unit
