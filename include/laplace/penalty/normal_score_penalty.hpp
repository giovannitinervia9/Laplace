// normal_score_penalty<M, D...>: penalty on the normal scores of a vector b of d
// random-effect coordinates whose margins have univariate continuous laws D_0, ..., D_{d-1}.
//
// Coordinate k has the univariate law F_k(.; theta_k) with density f_k, and
//   z_k(b_k; theta_k) = Phi^-1(F_k(b_k; theta_k))
// is its normal score (distrib/generic_normal_score.hpp). The score vector z has a proper
// Gaussian or Student t coupling M. With a Gaussian coupling M = N(0, S(eta)) (precision
// A = S^-1), the penalty is
//   P(b; theta_1..theta_d, eta) = -log N(z(b); 0, S(eta))
//                               = z' A z / 2 + log det S / 2 + d log(2 pi) / 2,
// and with a Student t coupling (student_score_coupling<E>, hyperparameters eta followed
// by nu), the penalty is minus the copula-induced log-density l(z(b); eta, nu). The
// criterion term is
//   C(b; theta) = -sum_k w_k,  w_k = log(dz_k / db_k) = log f_k(b_k) + z_k^2 / 2 + log(2 pi) / 2.
// Then P + C is minus the log density of b. The Laplace approximation of the integral
// over z, written with b as the unknown, minimizes minus the log-likelihood plus P alone
// and adds C at the minimum.
//
// Derivatives of P: for a sorted tuple c of J coordinates of b and a sorted tuple idx of K
// hyperparameters (J <= 5, K <= 2, J + K <= 6), each idx[r] is either a parameter q of
// margin m_r or a parameter e of eta. Let E be the eta indices of idx, A^E = d^E A (A itself
// when E is empty), F_i the positions r with m_r = i, n_i the multiplicity of i in c, and T
// the set of coordinates i with n_i > 0 or F_i nonempty. Writing z_i^(n, R) for the
// derivative of z_i of order n in b_i and once in each parameter of R:
//   - |T| = 0 (J = 0, every index in eta): d^E P at fixed z, i.e. -M::logpdf_dk<K> at z;
//   - |T| = 1, T = {i}: z_i^(n_i, F_i) sum_j A^E_ij z_j
//                       + (1/2) A^E_ii sum_{(a, R)} binom(n_i, a) z_i^(a, R) z_i^(n_i - a, F_i \ R),
//     summed over 0 <= a <= n_i and R subset of F_i excluding (0, empty) and (n_i, F_i);
//   - |T| = 2, T = {i, j}: A^E_ij z_i^(n_i, F_i) z_j^(n_j, F_j);
//   - |T| >= 3: 0.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/pdmat/core.hpp>
#include <laplace/penalty/core.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace laplace::penalty {

/**
 * \ingroup penalty_normal_score
 * \brief Trait indicating whether `M` is an admissible Gaussian or Student t coupling for `normal_score_penalty`.
 *
 * True for `distrib::mvgaussian1_distrib<S>`, `distrib::mvgaussian2_distrib<S>`, and
 * `student_score_coupling<E>`, false otherwise. Admitted specializations also define
 * `static constexpr bool quadratic`: true when minus the log-density of the scores is a
 * quadratic form in them.
 *
 * \tparam M Candidate coupling type.
 */
template <class M>
struct normal_score_coupling : std::false_type {};

/**
 * \ingroup penalty_normal_score
 * \brief Specialization admitting `distrib::mvgaussian1_distrib<S>` as a normal-score coupling.
 * \tparam S Matrix structure.
 */
template <class S>
struct normal_score_coupling<distrib::mvgaussian1_distrib<S>> : std::true_type {
  /// Minus the log-density of the scores is a quadratic form in them.
  static constexpr bool quadratic = true;
};

/**
 * \ingroup penalty_normal_score
 * \brief Specialization admitting `distrib::mvgaussian2_distrib<S>` as a normal-score coupling.
 * \tparam S Matrix structure.
 */
template <class S>
struct normal_score_coupling<distrib::mvgaussian2_distrib<S>> : std::true_type {
  /// Minus the log-density of the scores is a quadratic form in them.
  static constexpr bool quadratic = true;
};

/**
 * \ingroup penalty_normal_score
 * \brief Specialization admitting `student_score_coupling<E>` as a normal-score coupling.
 * \tparam E Multivariate Student t law.
 */
template <class E>
struct normal_score_coupling<student_score_coupling<E>> : std::true_type {
  /// Minus the log-density of the scores is not a quadratic form in them.
  static constexpr bool quadratic = false;
};

namespace detail_normal_score_penalty {

// Doubles of normal_score_orders<P>, which the cache keeps for a margin of P parameters.
LAPLACE_HD constexpr int orders_doubles(int P) { return 13 + 11 * P + 9 * (P * (P + 1) / 2); }

// The numbers of a normal_score_orders<P> in the cache, read with P as a value: what reads them needs no law.
struct orders_view {
  const double* c;
  int P;
  LAPLACE_HD int P2() const { return P * (P + 1) / 2; }
  LAPLACE_HD double z0(int n) const { return c[n]; }
  LAPLACE_HD double z1(int n, int p) const { return c[7 + n * P + p]; }
  LAPLACE_HD double z2(int n, int pq) const { return c[7 + 6 * P + n * P2() + pq]; }
  LAPLACE_HD double w0(int n) const { return c[7 + 6 * P + 5 * P2() + n]; }
  LAPLACE_HD double w1(int n, int p) const { return c[13 + 6 * P + 5 * P2() + n * P + p]; }
  LAPLACE_HD double w2(int n, int pq) const { return c[13 + 11 * P + 5 * P2() + n * P2() + pq]; }
};

template <int P>
LAPLACE_HD distrib::normal_score_orders<P>& orders_at(double* c) {
  using orders = distrib::normal_score_orders<P>;
  static_assert(sizeof(orders) == static_cast<std::size_t>(orders_doubles(P)) * sizeof(double) &&
                    offsetof(orders, z1) == 7 * sizeof(double) &&
                    offsetof(orders, z2) == (7 + 6 * P) * sizeof(double) &&
                    offsetof(orders, w0) == (7 + 6 * P + 5 * (P * (P + 1) / 2)) * sizeof(double) &&
                    offsetof(orders, w1) == (13 + 6 * P + 5 * (P * (P + 1) / 2)) * sizeof(double) &&
                    offsetof(orders, w2) == (13 + 11 * P + 5 * (P * (P + 1) / 2)) * sizeof(double),
                "orders_view reads the members of normal_score_orders at these places");
  return *reinterpret_cast<orders*>(c);
}

// Coordinate k has the k-th type of D.... each_count() calls f(k, parameters, offset in theta, offset in the cached
// orders), each_law() calls f(prototype, k, offset in theta, offset in the cached orders).
template <class... D>
struct typed_margins {
  static constexpr int max_dim = 0;
  static constexpr int theta_doubles = 0;
  static constexpr int cache_doubles = 0;
  LAPLACE_HD int dim() const { return 0; }
  template <int K = 0, int T = 0, int O = 0, class F>
  LAPLACE_HD void each_count(const F&) const {}
  template <int K = 0, int T = 0, int O = 0, class F>
  LAPLACE_HD void each_law(const F&) const {}
};

template <class D, class... R>
struct typed_margins<D, R...> {
  D head{};
  typed_margins<R...> tail{};

  static constexpr int max_dim = 1 + static_cast<int>(sizeof...(R));
  static constexpr int theta_doubles = D::n_params + typed_margins<R...>::theta_doubles;
  static constexpr int cache_doubles = orders_doubles(D::n_params) + typed_margins<R...>::cache_doubles;

  typed_margins() = default;
  LAPLACE_HD explicit typed_margins(const D& h, const R&... r) : head(h), tail(r...) {}

  LAPLACE_HD int dim() const { return max_dim; }
  LAPLACE_HD int theta_size() const { return theta_doubles; }
  LAPLACE_HD int orders_size() const { return cache_doubles; }
  template <int K = 0, int T = 0, int O = 0, class F>
  LAPLACE_HD void each_count(const F& f) const {
    f(K, D::n_params, T, O);
    tail.template each_count<K + 1, T + D::n_params, O + orders_doubles(D::n_params)>(f);
  }
  template <int K = 0, int T = 0, int O = 0, class F>
  LAPLACE_HD void each_law(const F& f) const {
    f(head, K, T, O);
    tail.template each_law<K + 1, T + D::n_params, O + orders_doubles(D::n_params)>(f);
  }
};

// Pack upper-triangle pair (a, b) with a <= b into sym_tensor<P, 2> order.
LAPLACE_HD int sym_pair_index(int P, int a, int b) {
  return a * P - a * (a - 1) / 2 + (b - a);
}

// Fill z0[O] and (when O >= 1) w0[O - 1] for missing orders cur + 1 .. L.
template <int O, int L, class Dk>
LAPLACE_HD void fill_b_orders(const Dk& law, double y, int cur, distrib::normal_score_orders<Dk::n_params>& ord) {
  if (O > cur) {
    if constexpr (O >= 1) {
      ord.w0[O - 1] = distrib::distrib_normal_score_log_slope_dy_dk<O - 1, 0>(law, y, ord)[0];
    }
    ord.z0[O] = distrib::distrib_normal_score_dy_dk<O, 0>(law, y, ord)[0];
  }
  if constexpr (O < L) {
    fill_b_orders<O + 1, L>(law, y, cur, ord);
  }
}

// Coordinate k has the type number code[k] of the set D.... The same two functions as typed_margins.
template <class... D>
struct law_set {
  template <class F>
  LAPLACE_HD void visit(int, const F&) const {}
};

template <class D, class... R>
struct law_set<D, R...> {
  D head{};
  law_set<R...> tail{};

  law_set() = default;
  LAPLACE_HD explicit law_set(const D& h, const R&... r) : head(h), tail(r...) {}

  template <class F>
  LAPLACE_HD void visit(int code, const F& f) const {
    if (code == 0) f(head);
    else tail.visit(code - 1, f);
  }
};

template <class... D>
struct coded_margins {
  static constexpr int max_dim = 16;

  law_set<D...> laws{};
  int n = 0;                         // coordinates
  int code[max_dim] = {};            // the law of each
  int count[max_dim] = {};           // its parameters
  int theta_at[max_dim + 1] = {};    // the first of them in theta, then their number
  int orders_start[max_dim + 1] = {};  // its place in the cached orders, then their size

  coded_margins() = default;
  // the codes are in the set and d is at most max_dim
  coded_margins(const law_set<D...>& set, const int* codes, int d) : laws(set), n(d) {
    for (int k = 0; k < d; ++k) {
      code[k] = codes[k];
      laws.visit(code[k], [&]<class Dk>(const Dk&) { count[k] = Dk::n_params; });
      theta_at[k + 1] = theta_at[k] + count[k];
      orders_start[k + 1] = orders_start[k] + orders_doubles(count[k]);
    }
  }

  LAPLACE_HD int dim() const { return n; }
  LAPLACE_HD int theta_size() const { return theta_at[n]; }
  LAPLACE_HD int orders_size() const { return orders_start[n]; }
  template <class F>
  LAPLACE_HD void each_count(const F& f) const {
    for (int k = 0; k < n; ++k) f(k, count[k], theta_at[k], orders_start[k]);
  }
  template <class F>
  LAPLACE_HD void each_law(const F& f) const {
    for (int k = 0; k < n; ++k)
      laws.visit(code[k], [&](const auto& prototype) { f(prototype, k, theta_at[k], orders_start[k]); });
  }
};

// The four functions below are all that the penalty asks of a law. They depend on the law alone, so that a unit with
// several couplings compiles them once.

// Scores and log-slopes of order cur + 1 to L in b.
template <int L, class Dk>
LAPLACE_HD void margin_b_orders(const Dk& prototype, const double* theta, double b, int cur, double* orders) {
  fill_b_orders<0, L>(distrib::distrib_with_params(prototype, theta), b, cur, orders_at<Dk::n_params>(orders));
}

// First derivatives in the parameters of the score and of the log-slope, order 0 in b.
template <class Dk>
LAPLACE_HD void margin_first_orders(const Dk& prototype, const double* theta, double b, double* orders) {
  const Dk law = distrib::distrib_with_params(prototype, theta);
  auto& ord = orders_at<Dk::n_params>(orders);
  const auto z1 = distrib::distrib_normal_score_dy_dk<0, 1>(law, b, ord);
  for (int p = 0; p < Dk::n_params; ++p) ord.z1[0][p] = z1[p];
  const auto w1 = distrib::distrib_normal_score_log_slope_dy_dk<0, 1>(law, b, ord);
  for (int p = 0; p < Dk::n_params; ++p) ord.w1[0][p] = w1[p];
}

// Every derivative of total order up to L.
template <int L, class Dk>
LAPLACE_HD void margin_all_orders(const Dk& prototype, const double* theta, double b, double* orders) {
  orders_at<Dk::n_params>(orders) =
      distrib::distrib_normal_score_orders<L>(distrib::distrib_with_params(prototype, theta), b);
}

template <class Dk>
LAPLACE_HD double margin_median(const Dk& prototype, const double* theta) {
  return distrib::distrib_quantile(distrib::distrib_with_params(prototype, theta), 0.5);
}

template <class D>
constexpr void check_margin() {
  static_assert(D::kind == distrib::distrib_kind::continuous,
                "normal_score_penalty: every margin must be a continuous distribution");
  static_assert(D::y_regularity == distrib::infinitely_smooth,
                "normal_score_penalty: every margin must be infinitely smooth in y");
  static_assert(std::is_trivially_copyable_v<D>,
                "normal_score_penalty: every margin must be trivially copyable");
  static_assert(sizeof(D) >= static_cast<std::size_t>(D::n_params) * sizeof(double),
                "normal_score_penalty: every margin must store its parameters as its first doubles");
}

}  // namespace detail_normal_score_penalty

/**
 * \ingroup penalty_normal_score
 * \brief What the penalties on normal scores have in common: values, derivatives and state, whatever says which law a coordinate has.
 *
 * Each coordinate \f$b_k\f$ has a univariate continuous law \f$F_k(\cdot; \theta_k)\f$ with normal score
 * \f$z_k(b_k; \theta_k) = \Phi^{-1}(F_k(b_k; \theta_k))\f$, coupled through a proper Gaussian or Student t
 * coupling `M`. With a Gaussian coupling \f$\mathcal{N}(0, S(\eta))\f$, the penalty is
 * \f[
 *   P(b; \theta_1, \dots, \theta_d, \eta) = -\log \mathcal{N}(z(b); 0, S(\eta));
 * \f]
 * with a Student t coupling (`student_score_coupling<E>`), it is minus the copula-induced log-density
 * \f$\ell(z(b); \eta, \nu)\f$. The companion marginal criterion term is
 * \f[
 *   C(b; \theta) = -\sum_{k=0}^{d-1} \log\frac{\partial z_k}{\partial b_k}.
 * \f]
 * Together \f$P + C\f$ is minus the log-density of \f$b\f$. Hyperparameters \f$\theta\f$ are ordered as the
 * natural parameters of margin 0, margin 1, ..., margin \f$d - 1\f$ (in each law's field order), followed by
 * the coupling parameters: \f$\eta\f$ for a Gaussian coupling, or \f$\eta\f$ followed by \f$\nu\f$ (the last
 * hyperparameter) for a Student t coupling.
 *
 * Not built directly: \ref normal_score_penalty and \ref coded_normal_score_penalty derive from it.
 *
 * \tparam M Proper Gaussian or Student t coupling (`mvgaussian1_distrib<S>`, `mvgaussian2_distrib<S>`, or `student_score_coupling<E>`).
 * \tparam Margins The laws of the coordinates.
 */
template <class M, class Margins>
struct normal_score_penalty_body {
  static_assert(
      normal_score_coupling<M>::value,
      "normal_score_penalty: coupling M must be mvgaussian1_distrib<S>, mvgaussian2_distrib<S>, or student_score_coupling<E>");
  static_assert(M::normalization == distrib::distrib_normalization::proper,
                "normal_score_penalty: coupling M must be proper");

 private:
  static constexpr bool quadratic = normal_score_coupling<M>::quadratic;

 public:
  /// The Gaussian or Student t coupling on the normal scores.
  M coupling{};
  /// The laws of the coordinates.
  Margins margins{};

  /// Normalization class: proper.
  static constexpr penalty_normalization normalization = penalty_normalization::proper;
  /// Regularity in \f$\beta\f$: \f$C^\infty\f$.
  static constexpr int beta_regularity = distrib::infinitely_smooth;
  /// Regularity in \f$\theta\f$: \f$C^\infty\f$.
  static constexpr int theta_regularity = distrib::infinitely_smooth;
  /// Kinks: none.
  static constexpr penalty_kink_geometry kinks = penalty_kink_geometry::none;
  /// Kink slope kind: none.
  static constexpr penalty_kink_slope_kind kink_slope_kind = penalty_kink_slope_kind::none;
  /// Proximal operator: none.
  static constexpr penalty_prox_kind prox = penalty_prox_kind::none;
  /// Coupling structure: coupled through the Gaussian or Student t coupling.
  static constexpr penalty_structure structure = penalty_structure::coupled;
  /// Precision is not a weighted sum in \f$\theta\f$.
  static constexpr bool q_linear_in_theta = false;
  /// Scale-mixture representation: none.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
  /// Largest total order J + K of value_dbeta_dk(): 6, or 4 with a coupling that is not quadratic.
  static constexpr int max_total_order = quadratic ? 6 : 4;

  /**
   * \brief Precomputed state at fixed \f$\theta\f$, pointing into caller workspace `w` for the coupling state and per-point score cache.
   */
  struct state_type {
    /// Hyperparameter vector \f$\theta\f$ (margin parameters followed by coupling parameters).
    const double* theta;
    /// Precomputed state of the coupling at its hyperparameters.
    typename M::state_type coupling;
    /// Pointer to the cache region in `w` storing `level_b`, `level_full`, last `b`, per-margin `normal_score_orders`, and (when not quadratic) the coupling score cache.
    double* cache;
  };

  /// Default constructor.
  normal_score_penalty_body() = default;
  /**
   * \brief Joins a coupling and the laws of the coordinates, without checking that they have the same dimension.
   * \param m Gaussian or Student t coupling.
   * \param laws The laws of the coordinates.
   */
  normal_score_penalty_body(const M& m, const Margins& laws) : coupling(m), margins(laws) {}

  /// \return Weak-convexity constant (`distrib::distrib_infinity`, not bounded below in general).
  LAPLACE_HD double weak_convexity(const double*) const { return distrib::distrib_infinity; }
  /// \return The dimension \f$d\f$ of \f$\beta\f$.
  LAPLACE_HD int dim() const { return margins.dim(); }
  /// \return Total number of hyperparameters: the parameters of the margins plus `coupling.theta_size()`.
  LAPLACE_HD int theta_size() const { return margins.theta_size() + coupling.theta_size(); }
  /// \return Doubles of the state written by `theta_state()`: coupling state plus the score cache.
  LAPLACE_HD int state_size() const { return coupling.state_size() + point_cache_size(); }
  /// \return Doubles of the score cache that `state_type::cache` points to. A cache whose first two doubles are -1 is empty.
  LAPLACE_HD int point_cache_size() const {
    int n = 2 + dim() + margins.orders_size();
    if constexpr (!quadratic) {
      n += 1 + coupling.score_size();
    }
    return n;
  }
  /// \return Doubles of scratch `w` required after the state.
  LAPLACE_HD int scratch_size() const {
    const int d = dim();
    if constexpr (quadratic) {
      return coupling.scratch_size() + 3 * d + 2 * pdmat::packed_size(d) + d * d + 24 * d;
    } else {
      return coupling.scratch_size() + d + 5 * 4 * d + detail_student_score_coupling::tensors_size(d);
    }
  }

  /**
   * \brief Compute the coupling state at its hyperparameters and initialize the score cache as empty.
   * \param theta Hyperparameters, length `theta_size()`.
   * \param w Caller workspace of at least `state_size() + scratch_size()` doubles.
   * \return State pointing into `theta` and `w`.
   */
  LAPLACE_HD state_type theta_state(const double* theta, double* w) const {
    const typename M::state_type cs = coupling.theta_state(theta + margins.theta_size(), w);
    double* cache = w + coupling.state_size();
    cache[0] = -1.0;
    cache[1] = -1.0;
    const state_type st{theta, cs, cache};
    if constexpr (!quadratic) {
      coupling_cache(st)[0] = -1.0;
    }
    return st;
  }

  /**
   * \brief Evaluate the penalty \f$P(b; \theta)\f$.
   *
   * Returns \f$+\infty\f$ when any normal score \f$z_k\f$ is infinite (or, for a Student t coupling,
   * when any Student score exceeds its finite range); NaN propagates as NaN.
   *
   * \param st State from `theta_state()`.
   * \param beta Coefficients \f$b\f$, length `dim()`.
   * \param w Scratch of `scratch_size()` doubles.
   * \return Penalty value.
   */
  LAPLACE_HD double value(const state_type& st, const double* beta, double* w) const {
    need_b<0>(st, beta);
    const int d = dim();
    if constexpr (quadratic) {
      double* zeros = w + coupling.scratch_size();
      double* z = zeros + d;
      margins.each_count([&](int k, int P, int, int at) {
        z[k] = cached(st, P, at).z0(0);
        zeros[k] = 0.0;
      });
      bool has_inf = false;
      for (int i = 0; i < d; ++i) {
        if (z[i] != z[i]) return z[i];
        if (z[i] == distrib::distrib_infinity || z[i] == -distrib::distrib_infinity) has_inf = true;
      }
      if (has_inf) return distrib::distrib_infinity;
      return -coupling.logpdf(st.coupling, z, zeros);
    } else {
      double* x = w + coupling.scratch_size();
      margins.each_count([&](int k, int P, int, int at) { x[k] = cached(st, P, at).z0(0); });
      bool has_inf = false;
      for (int i = 0; i < d; ++i) {
        if (x[i] != x[i]) return x[i];
        if (x[i] == distrib::distrib_infinity || x[i] == -distrib::distrib_infinity) has_inf = true;
      }
      if (has_inf) return distrib::distrib_infinity;
      need_scores<0>(st, x);
      const double* s = coupling_cache(st) + 1;
      if (!coupling.in_range(s)) return distrib::distrib_infinity;
      return -coupling.logpdf(st.coupling, x, s, w);
    }
  }

  /**
   * \brief Derivatives of the penalty \f$P\f$: order `J` in \f$\beta\f$ and order `K` in \f$\theta\f$ along the sorted tuple `idx`.
   *
   * Output is one dense block over `dim()`, with sorted \f$J\f$-tuples in the order of
   * `distrib::detail_mv::next_block_tuple(dim(), J, t)` starting from all zeros (`J = 0`: one scalar;
   * `J = 1`: `dim()` entries; `J = 2`: packed lower triangle by rows; `J >= 3`: lexicographic).
   *
   * \tparam J Derivative order in \f$\beta\f$ (\f$0 \le J \le 5\f$).
   * \tparam K Derivative order in \f$\theta\f$ (\f$0 \le K \le 2\f$, \f$J + K \le \text{max total order}\f$).
   * \param st State from `theta_state()`.
   * \param beta Coefficients \f$b\f$, length `dim()`.
   * \param idx Sorted tuple of `K` hyperparameter indices (unused when `K == 0`).
   * \param out Output buffer of `distrib::sym_tensor_size(dim(), J)` doubles.
   * \param w Scratch of `scratch_size()` doubles.
   * \return `true` if written; `false` (leaving `out` untouched) if structurally zero.
   */
  template <int J, int K>
  LAPLACE_HD bool value_dbeta_dk(const state_type& st, const double* beta, const int* idx, double* out,
                                 double* w) const {
    static_assert(J >= 0 && J <= 5 && K >= 0 && K <= 2 && J + K <= 6 && J + K <= max_total_order,
                  "normal_score_penalty::value_dbeta_dk requires 0 <= J <= 5, 0 <= K <= 2, J + K <= max_total_order");
    if constexpr (K == 0) {
      need_b<J>(st, beta);
    } else if constexpr (J == 0 && K == 1) {
      need_first(st, beta);
    } else {
      need_full<(J + K <= 4) ? 4 : 6>(st, beta);
    }

    if constexpr (quadratic) {
      return quadratic_dbeta_dk<J, K>(st, idx, out, w);
    } else if constexpr (J == 0 && K == 0) {
      out[0] = value(st, beta, w);
      return true;
    } else {
      return composed_dbeta_dk<J, K>(st, idx, out, w);
    }
  }

 private:
  // value_dbeta_dk() with a Gaussian coupling: minus the log-density of the scores is a quadratic form in them.
  template <int J, int K>
  LAPLACE_HD bool quadratic_dbeta_dk(const state_type& st, const int* idx, double* out, double* w) const {
    int idx_margin[K > 0 ? K : 1] = {};
    int idx_param[K > 0 ? K : 1] = {};
    int eta_idx[K > 0 ? K : 1] = {};
    int ke = 0;
    if constexpr (K > 0) {
      for (int r = 0; r < K; ++r) {
        decode_theta_index(idx[r], idx_margin[r], idx_param[r]);
        if (idx_margin[r] < 0) eta_idx[ke++] = idx_param[r];
      }
    }

    const int d = dim();
    double* w_coup = w;
    double* zeros = w_coup + coupling.scratch_size();
    double* z = zeros + d;
    double* Az = z + d;
    double* A_packed = Az + d;
    double* A_full = A_packed + pdmat::packed_size(d);
    double* zt = A_full + d * d;

    margins.each_count([&](int k, int P, int, int at) {
      z[k] = cached(st, P, at).z0(0);
      zeros[k] = 0.0;
    });

    // |T| = 0: J = 0 and every hyperparameter index belongs to eta.
    if constexpr (J == 0) {
      if (ke == K) {
        if (!coupling.template logpdf_dk<K>(st.coupling, z, zeros, eta_idx, out, w_coup)) return false;
        out[0] = -out[0];
        return true;
      }
    }

    // Evaluate A^E = -d^E (d^2/dz^2 logpdf_M) at (z, 0).
    bool has_AE = false;
    if constexpr (K == 0) {
      has_AE = coupling.template logpdf_dy_dk<2, 0>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
    } else if constexpr (K == 1) {
      if (ke == 0) has_AE = coupling.template logpdf_dy_dk<2, 0>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
      else has_AE = coupling.template logpdf_dy_dk<2, 1>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
    } else {
      if (ke == 0) has_AE = coupling.template logpdf_dy_dk<2, 0>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
      else if (ke == 1) has_AE = coupling.template logpdf_dy_dk<2, 1>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
      else has_AE = coupling.template logpdf_dy_dk<2, 2>(st.coupling, z, zeros, eta_idx, A_packed, w_coup);
    }
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j <= i; ++j) {
        const double v = has_AE ? -A_packed[pdmat::packed_index(i, j)] : 0.0;
        A_full[i * d + j] = v;
        A_full[j * d + i] = v;
      }
    }
    for (int i = 0; i < d; ++i) {
      double s = 0.0;
      for (int j = 0; j < d; ++j) s += A_full[i * d + j] * z[j];
      Az[i] = s;
    }

    // Populate type-erased table zt[i][n][mask] for n = 0..J, mask = 0..(1<<K)-1.
    constexpr int n_masks = 1 << K;
    auto zt_at = [&](int i, int n, int mask) -> double& { return zt[(i * (J + 1) + n) * n_masks + mask]; };
    margins.each_count([&](int k, int P, int, int at) {
      const auto ord = cached(st, P, at);
      for (int n = 0; n <= J; ++n) {
        zt_at(k, n, 0) = ord.z0(n);
        if constexpr (K >= 1) {
          zt_at(k, n, 1) = (idx_margin[0] == k) ? ord.z1(n, idx_param[0]) : 0.0;
        }
        if constexpr (K == 2) {
          zt_at(k, n, 2) = (idx_margin[1] == k) ? ord.z1(n, idx_param[1]) : 0.0;
          if (idx_margin[0] == k && idx_margin[1] == k) {
            const int p0 = idx_param[0];
            const int p1 = idx_param[1];
            const int pq = detail_normal_score_penalty::sym_pair_index(P, p0 <= p1 ? p0 : p1, p0 <= p1 ? p1 : p0);
            zt_at(k, n, 3) = ord.z2(n, pq);
          } else {
            zt_at(k, n, 3) = 0.0;
          }
        }
      }
    });

    int F_mask[Margins::max_dim];
    for (int i = 0; i < d; ++i) F_mask[i] = 0;
    if constexpr (K > 0) {
      for (int r = 0; r < K; ++r) {
        if (idx_margin[r] >= 0) F_mask[idx_margin[r]] |= (1 << r);
      }
    }

    auto eval_tuple = [&](const int* ni) -> double {
      int t_count = 0;
      int t0 = -1, t1 = -1;
      for (int i = 0; i < d; ++i) {
        if (ni[i] > 0 || F_mask[i] != 0) {
          if (t_count == 0) t0 = i;
          else if (t_count == 1) t1 = i;
          ++t_count;
        }
      }
      if (t_count == 1) {
        const int i = t0;
        const int n = ni[i];
        const int F = F_mask[i];
        double s2 = 0.0;
        for (int R = 0; R <= F; ++R) {
          if ((R & F) != R) continue;
          for (int a = 0; a <= n; ++a) {
            if ((a == 0 && R == 0) || (a == n && R == F)) continue;
            s2 += distrib::binomial_coef(n, a) * zt_at(i, a, R) * zt_at(i, n - a, F ^ R);
          }
        }
        return zt_at(i, n, F) * Az[i] + 0.5 * A_full[i * d + i] * s2;
      }
      if (t_count == 2) {
        return A_full[t0 * d + t1] * zt_at(t0, ni[t0], F_mask[t0]) * zt_at(t1, ni[t1], F_mask[t1]);
      }
      return 0.0;
    };

    if constexpr (J == 0) {
      int ni[Margins::max_dim];
      for (int i = 0; i < d; ++i) ni[i] = 0;
      out[0] = eval_tuple(ni);
    } else {
      int t[J];
      for (int r = 0; r < J; ++r) t[r] = 0;
      int q = 0;
      do {
        int ni[Margins::max_dim];
        for (int i = 0; i < d; ++i) ni[i] = 0;
        for (int r = 0; r < J; ++r) ++ni[t[r]];
        out[q++] = eval_tuple(ni);
      } while (distrib::detail_mv::next_block_tuple(d, J, t));
    }
    return true;
  }

 public:
  /**
   * \brief Evaluate the marginal criterion term \f$C(b; \theta) = -\sum_{k=0}^{d-1} w_k\f$.
   * \param st State from `theta_state()`.
   * \param beta Coefficients \f$b\f$, length `dim()`.
   * \param w Scratch of `scratch_size()` doubles (unused).
   * \return Criterion term \f$C(b; \theta)\f$.
   */
  LAPLACE_HD double criterion_term(const state_type& st, const double* beta, double* w) const {
    (void)w;
    need_b<1>(st, beta);
    double s = 0.0;
    margins.each_count([&](int, int P, int, int at) { s -= cached(st, P, at).w0(0); });
    return s;
  }

  /**
   * \brief Derivatives of the criterion term \f$C\f$: order `J` in \f$\beta\f$ and order `K` in \f$\theta\f$ along `idx` (\f$1 \le J + K \le 4\f$, \f$K \le 2\f$).
   *
   * Because \f$C\f$ is a sum over coordinates, mixed \f$\beta\f$-derivatives vanish: `J = 0` writes one scalar,
   * and `J >= 1` writes `dim()` values (the diagonal \f$\partial^J C / \partial b_k^J\f$ for \f$k = 0 \dots d - 1\f$).
   *
   * \tparam J Derivative order in \f$\beta\f$.
   * \tparam K Derivative order in \f$\theta\f$.
   * \param st State from `theta_state()`.
   * \param beta Coefficients \f$b\f$, length `dim()`.
   * \param idx Sorted tuple of `K` hyperparameter indices (unused when `K == 0`).
   * \param out Output buffer of length `1` (`J == 0`) or `dim()` (`J >= 1`).
   * \param w Scratch of `scratch_size()` doubles (unused).
   * \return `true` if written; `false` (leaving `out` untouched) when structurally zero (an \f$\eta\f$ index or two different margins).
   */
  template <int J, int K>
  LAPLACE_HD bool criterion_term_dbeta_dk(const state_type& st, const double* beta, const int* idx, double* out,
                                          double* w) const {
    static_assert(J >= 0 && K >= 0 && J + K >= 1 && J + K <= 4 && J <= 4 && K <= 2,
                  "normal_score_penalty::criterion_term_dbeta_dk requires 1 <= J + K <= 4 and K <= 2");
    (void)w;
    if constexpr (K == 0) {
      need_b<J + 1>(st, beta);
      margins.each_count([&](int k, int P, int, int at) { out[k] = -cached(st, P, at).w0(J); });
      return true;
    } else {
      int m0 = -1, p0 = -1;
      decode_theta_index(idx[0], m0, p0);
      if (m0 < 0) return false;
      int m1 = m0, p1 = p0;
      if constexpr (K == 2) {
        decode_theta_index(idx[1], m1, p1);
        if (m1 != m0) return false;
      }
      if constexpr (J == 0 && K == 1) need_first(st, beta);
      else need_full<(J + K <= 3) ? 4 : 6>(st, beta);
      if constexpr (J >= 1) {
        for (int i = 0; i < dim(); ++i) out[i] = 0.0;
      }
      margins.each_count([&](int k, int P, int, int at) {
        if (k != m0) return;
        const auto ord = cached(st, P, at);
        if constexpr (K == 1) {
          out[J == 0 ? 0 : k] = -ord.w1(J, p0);
        } else {
          const int pq = detail_normal_score_penalty::sym_pair_index(P, p0 <= p1 ? p0 : p1, p0 <= p1 ? p1 : p0);
          out[J == 0 ? 0 : k] = -ord.w2(J, pq);
        }
      });
      return true;
    }
  }

  /**
   * \brief Starting value for \f$\beta\f$ at `theta`: the median of each margin (`distrib_quantile(law, 0.5)`).
   * \param theta Hyperparameters, length `theta_size()`.
   * \param beta Output vector, length `dim()`.
   */
  LAPLACE_HD void start_value(const double* theta, double* beta) const {
    margins.each_law([&](const auto& prototype, int k, int first, int) {
      beta[k] = detail_normal_score_penalty::margin_median(prototype, theta + first);
    });
  }

 private:
  // the numbers of a margin of P parameters, `at` doubles after the point
  LAPLACE_HD detail_normal_score_penalty::orders_view cached(const state_type& st, int P, int at) const {
    return {st.cache + 2 + dim() + at, P};
  }

  // Coupling score cache region (level followed by coupling.score_size() doubles), used when !quadratic.
  LAPLACE_HD double* coupling_cache(const state_type& st) const {
    return st.cache + 2 + dim() + margins.orders_size();
  }

  template <int L>
  LAPLACE_HD void need_scores(const state_type& st, const double* x) const {
    static_assert(!quadratic && (L == 0 || L == 2 || L == 4),
                  "normal_score_penalty::need_scores requires !quadratic and L in {0, 2, 4}");
    double* cc = coupling_cache(st);
    if (static_cast<int>(cc[0]) >= L) return;
    coupling.template fill_scores<L>(st.coupling, x, cc + 1);
    cc[0] = static_cast<double>(L);
  }

  template <int M_ord, int N, int KE>
  LAPLACE_HD void fill_l_tensors(const state_type& st, const double* x, const double* s, const int* eta_idx,
                                 double* tensors, double* w_coup) const {
    coupling.template logpdf_dy_dk<M_ord, KE>(
        st.coupling, x, s, eta_idx, tensors + detail_student_score_coupling::tensor_at(dim(), M_ord), w_coup);
    if constexpr (M_ord < N) {
      fill_l_tensors<M_ord + 1, N, KE>(st, x, s, eta_idx, tensors, w_coup);
    }
  }

  template <int J, int K, int KE>
  LAPLACE_HD void composed_with_ke(const state_type& st, const double* x, const double* s, const int* eta_idx,
                                   const int* param_margin, const int* param_bit, const double* zt, double* tensors,
                                   double* out, double* w_coup) const {
    constexpr int N = J + K - KE;
    const int d = dim();
    if constexpr (N == 0) {
      coupling.template logpdf_dy_dk<0, K>(st.coupling, x, s, eta_idx, out, w_coup);
      out[0] = -out[0];
    } else {
      fill_l_tensors<1, N, KE>(st, x, s, eta_idx, tensors, w_coup);
      constexpr int n_masks = 1 << K;
      auto zt_at = [&](int i, int n, int mask) -> double { return zt[(i * (J + 1) + n) * n_masks + mask]; };

      auto eval_chain = [&](const int* t_coords) -> double {
        double acc = 0.0;
        detail_student_score_coupling::each_partition<N>([&](const int* a, int m) {
          int kb[4] = {-1, -1, -1, -1};
          int jb[4] = {0, 0, 0, 0};
          int mb[4] = {0, 0, 0, 0};
          for (int p = 0; p < N; ++p) {
            const int b = a[p];
            if constexpr (J > 0) {
              if (p < J) {
                const int coord = t_coords[p];
                if (kb[b] < 0) {
                  kb[b] = coord;
                } else if (kb[b] != coord) {
                  return;
                }
                ++jb[b];
                continue;
              }
            }
            if constexpr (K > KE) {
              const int coord = param_margin[p - J];
              if (kb[b] < 0) {
                kb[b] = coord;
              } else if (kb[b] != coord) {
                return;
              }
              mb[b] |= param_bit[p - J];
            }
          }
          double prod = detail_student_score_coupling::entry(tensors, d, m, kb);
          for (int b = 0; b < m; ++b) {
            prod *= zt_at(kb[b], jb[b], mb[b]);
          }
          acc += prod;
        });
        return -acc;
      };

      if constexpr (J == 0) {
        out[0] = eval_chain(nullptr);
      } else {
        int t[J];
        for (int r = 0; r < J; ++r) t[r] = 0;
        int q = 0;
        do {
          out[q++] = eval_chain(t);
        } while (distrib::detail_mv::next_block_tuple(d, J, t));
      }
    }
  }

  template <int J, int K>
  LAPLACE_HD bool composed_dbeta_dk(const state_type& st, const int* idx, double* out, double* w) const {
    int idx_margin[K > 0 ? K : 1] = {};
    int idx_param[K > 0 ? K : 1] = {};
    int eta_idx[K > 0 ? K : 1] = {};
    int param_margin[K > 0 ? K : 1] = {};
    int param_bit[K > 0 ? K : 1] = {};
    int ke = 0;
    int km = 0;
    if constexpr (K > 0) {
      for (int r = 0; r < K; ++r) {
        decode_theta_index(idx[r], idx_margin[r], idx_param[r]);
        if (idx_margin[r] < 0) {
          eta_idx[ke++] = idx_param[r];
        } else {
          param_margin[km] = idx_margin[r];
          param_bit[km] = 1 << r;
          ++km;
        }
      }
    }

    const int d = dim();
    double* w_coup = w;
    double* x = w_coup + coupling.scratch_size();
    double* zt = x + d;
    double* tensors = zt + 5 * 4 * d;

    margins.each_count([&](int k, int P, int, int at) { x[k] = cached(st, P, at).z0(0); });
    need_scores<(J + K <= 2) ? 2 : 4>(st, x);
    const double* s = coupling_cache(st) + 1;
    // where value() is +infinity because a score is beyond the range, a search reads a point without slope
    if (!coupling.in_range(s)) {
      for (int i = 0; i < distrib::sym_tensor_size(d, J); ++i) out[i] = 0.0;
      return true;
    }

    constexpr int n_masks = 1 << K;
    auto zt_at = [&](int i, int n, int mask) -> double& { return zt[(i * (J + 1) + n) * n_masks + mask]; };
    margins.each_count([&](int k, int P, int, int at) {
      const auto ord = cached(st, P, at);
      for (int n = 0; n <= J; ++n) {
        zt_at(k, n, 0) = ord.z0(n);
        if constexpr (K >= 1) {
          zt_at(k, n, 1) = (idx_margin[0] == k) ? ord.z1(n, idx_param[0]) : 0.0;
        }
        if constexpr (K == 2) {
          zt_at(k, n, 2) = (idx_margin[1] == k) ? ord.z1(n, idx_param[1]) : 0.0;
          if (idx_margin[0] == k && idx_margin[1] == k) {
            const int p0 = idx_param[0];
            const int p1 = idx_param[1];
            const int pq = detail_normal_score_penalty::sym_pair_index(P, p0 <= p1 ? p0 : p1, p0 <= p1 ? p1 : p0);
            zt_at(k, n, 3) = ord.z2(n, pq);
          } else {
            zt_at(k, n, 3) = 0.0;
          }
        }
      }
    });

    if (ke == 0) {
      composed_with_ke<J, K, 0>(st, x, s, eta_idx, param_margin, param_bit, zt, tensors, out, w_coup);
    } else if constexpr (K >= 1) {
      if (ke == 1) {
        composed_with_ke<J, K, 1>(st, x, s, eta_idx, param_margin, param_bit, zt, tensors, out, w_coup);
      } else if constexpr (K >= 2) {
        composed_with_ke<J, K, 2>(st, x, s, eta_idx, param_margin, param_bit, zt, tensors, out, w_coup);
      }
    }
    return true;
  }

  LAPLACE_HD void decode_theta_index(int gidx, int& margin_out, int& local_out) const {
    margin_out = -1;
    local_out = -1;
    if (gidx >= margins.theta_size()) {
      local_out = gidx - margins.theta_size();
      return;
    }
    margins.each_count([&](int k, int P, int first, int) {
      if (gidx >= first && gidx < first + P) {
        margin_out = k;
        local_out = gidx - first;
      }
    });
  }

  LAPLACE_HD void check_cache_key(const state_type& st, const double* beta) const {
    const int d = dim();
    double* c = st.cache;
    bool same = (c[0] >= 0.0);
    if (same) {
      for (int i = 0; i < d; ++i) {
        if (!(c[2 + i] == beta[i])) {
          same = false;
          break;
        }
      }
    }
    if (!same) {
      c[0] = -1.0;
      c[1] = -1.0;
      if constexpr (!quadratic) {
        coupling_cache(st)[0] = -1.0;
      }
      for (int i = 0; i < d; ++i) c[2 + i] = beta[i];
    }
  }

  template <int L>
  LAPLACE_HD void need_b(const state_type& st, const double* beta) const {
    check_cache_key(st, beta);
    const int cur = static_cast<int>(st.cache[0]);
    if (cur >= L) return;
    double* orders = st.cache + 2 + dim();
    margins.each_law([&](const auto& prototype, int k, int first, int at) {
      detail_normal_score_penalty::margin_b_orders<L>(prototype, st.theta + first, beta[k], cur, orders + at);
    });
    st.cache[0] = static_cast<double>(L);
  }

  // First derivatives in the margins' parameters of the scores and of the log-slopes, order 0 in b: all that the
  // gradient in theta reads. The same functions as distrib_normal_score_orders(), so the same numbers.
  LAPLACE_HD void need_first(const state_type& st, const double* beta) const {
    need_b<0>(st, beta);
    if (st.cache[1] >= 1.0) return;
    double* orders = st.cache + 2 + dim();
    margins.each_law([&](const auto& prototype, int k, int first, int at) {
      detail_normal_score_penalty::margin_first_orders(prototype, st.theta + first, beta[k], orders + at);
    });
    st.cache[1] = 1.0;
  }

  template <int L>
  LAPLACE_HD void need_full(const state_type& st, const double* beta) const {
    static_assert(L == 4 || L == 6, "normal_score_penalty::need_full requires L == 4 or L == 6");
    check_cache_key(st, beta);
    const int cur = static_cast<int>(st.cache[1]);
    if (cur >= L) return;
    double* orders = st.cache + 2 + dim();
    margins.each_law([&](const auto& prototype, int k, int first, int at) {
      detail_normal_score_penalty::margin_all_orders<L>(prototype, st.theta + first, beta[k], orders + at);
    });
    st.cache[1] = static_cast<double>(L);
    st.cache[0] = static_cast<double>(L);
  }
};

/**
 * \ingroup penalty_normal_score
 * \brief Penalty on the normal scores of a vector \f$b \in \mathbb{R}^d\f$ with heterogeneous univariate margins and a Gaussian or Student t coupling.
 *
 * The law of each coordinate is a type, and so is the dimension. Hyperparameters are the margin
 * parameters in coordinate order followed by the coupling parameters (\f$\eta\f$ for a Gaussian
 * coupling, or \f$\eta\f$ followed by \f$\nu\f$, the last, for a Student t coupling). Values,
 * derivatives and state are those of \ref normal_score_penalty_body.
 *
 * \tparam M Proper Gaussian or Student t coupling (`mvgaussian1_distrib<S>`, `mvgaussian2_distrib<S>`, or `student_score_coupling<E>`).
 * \tparam D Univariate continuous infinitely smooth margin distribution types (one per coordinate).
 */
template <class M, class... D>
struct normal_score_penalty
    : normal_score_penalty_body<M, detail_normal_score_penalty::typed_margins<D...>> {
  static_assert(sizeof...(D) >= 1, "normal_score_penalty: at least one margin is required");
  static_assert((true && ... && (detail_normal_score_penalty::check_margin<D>(), true)));

  /// Default constructor.
  normal_score_penalty() = default;
  /**
   * \brief Construct from a Gaussian or Student t coupling and one margin prototype per coordinate.
   *
   * Parameters of each prototype are overwritten at each evaluation; non-parameter fields (such as bounds) are preserved.
   *
   * \param m Proper Gaussian or Student t coupling of dimension `sizeof...(D)`.
   * \param prototypes Margin prototypes, in coordinate order.
   * \throws std::invalid_argument when `m.dim() != sizeof...(D)`.
   */
  explicit normal_score_penalty(const M& m, const D&... prototypes)
      : normal_score_penalty_body<M, detail_normal_score_penalty::typed_margins<D...>>(
            m, detail_normal_score_penalty::typed_margins<D...>(prototypes...)) {
    if (m.dim() != this->dim()) {
      throw std::invalid_argument("normal_score_penalty: coupling dimension does not match the number of margins");
    }
  }
};

/**
 * \ingroup penalty_normal_score
 * \brief Penalty on the normal scores of a vector whose coordinates have laws chosen at run time from a compiled set.
 *
 * The penalty of \ref normal_score_penalty, with the same numbers: `D` is a set of laws, in any order, and coordinate
 * \f$k\f$ has the law of position `margin_code(k)` in it, counted from 0. A law may serve several coordinates or none.
 * The dimension is that of the coupling, at most `max_dim`. Hyperparameters are the margin parameters in coordinate
 * order followed by the coupling parameters (\f$\eta\f$ for a Gaussian coupling, or \f$\eta\f$ followed by \f$\nu\f$,
 * the last, for a Student t coupling). Values, derivatives and state are those of \ref normal_score_penalty_body.
 *
 * \tparam M Proper Gaussian or Student t coupling (`mvgaussian1_distrib<S>`, `mvgaussian2_distrib<S>`, or `student_score_coupling<E>`).
 * \tparam D The set: univariate continuous infinitely smooth distribution types.
 */
template <class M, class... D>
struct coded_normal_score_penalty
    : normal_score_penalty_body<M, detail_normal_score_penalty::coded_margins<D...>> {
  static_assert(sizeof...(D) >= 1, "coded_normal_score_penalty: the set needs at least one law");
  static_assert((true && ... && (detail_normal_score_penalty::check_margin<D>(), true)));

  /// The largest number of coordinates.
  static constexpr int max_dim = detail_normal_score_penalty::coded_margins<D...>::max_dim;

  /// Default constructor: no coordinate.
  coded_normal_score_penalty() = default;
  /**
   * \brief Construct from a Gaussian or Student t coupling, the code of each coordinate and one prototype per law of the set.
   *
   * Parameters of each prototype are overwritten at each evaluation; non-parameter fields (such as bounds) are preserved.
   *
   * \param m Proper Gaussian or Student t coupling of dimension `d`.
   * \param codes The position in the set of the law of each coordinate, `d` numbers.
   * \param d Number of coordinates, from 1 to `max_dim`.
   * \param prototypes One law per type of the set, in the order of the set.
   * \throws std::invalid_argument when `d` is out of its range or is not `m.dim()`, or a code is not in the set.
   */
  explicit coded_normal_score_penalty(const M& m, const int* codes, int d, const D&... prototypes)
      : body(m, laws(detail_normal_score_penalty::law_set<D...>(prototypes...), codes, checked(m, codes, d))) {}
  /**
   * \brief Construct from a Gaussian or Student t coupling and the code of each coordinate, with default prototypes.
   * \param m Proper Gaussian or Student t coupling of dimension `codes.size()`.
   * \param codes The position in the set of the law of each coordinate.
   * \throws std::invalid_argument as the constructor above.
   */
  explicit coded_normal_score_penalty(const M& m, std::initializer_list<int> codes)
      : body(m, laws({}, codes.begin(), checked(m, codes.begin(), static_cast<int>(codes.size())))) {}

  /**
   * \brief The law of a coordinate.
   * \param k Coordinate, from 0.
   * \return Its position in the set, from 0.
   */
  LAPLACE_HD int margin_code(int k) const { return this->margins.code[k]; }
  /**
   * \brief The number of parameters of the law of a coordinate.
   * \param k Coordinate, from 0.
   * \return Its `n_params`.
   */
  LAPLACE_HD int margin_param_count(int k) const { return this->margins.count[k]; }
  /**
   * \brief The place in \f$\theta\f$ of the parameters of a coordinate.
   * \param k Coordinate, from 0; `dim()` gives the place of the coupling's parameters.
   * \return Index of the first of them.
   */
  LAPLACE_HD int margin_param_offset(int k) const { return this->margins.theta_at[k]; }

 private:
  using laws = detail_normal_score_penalty::coded_margins<D...>;
  using body = normal_score_penalty_body<M, laws>;

  static int checked(const M& m, const int* codes, int d) {
    const auto refuse = [](const std::string& why) {
      throw std::invalid_argument("coded_normal_score_penalty: " + why);
    };
    constexpr int n_laws = static_cast<int>(sizeof...(D));
    if (d < 1 || d > max_dim)
      refuse("the number of coordinates is " + std::to_string(d) + "; it must be from 1 to " + std::to_string(max_dim));
    if (m.dim() != d)
      refuse("the coupling has dimension " + std::to_string(m.dim()) + " and the number of margin codes is " +
             std::to_string(d));
    for (int k = 0; k < d; ++k)
      if (codes[k] < 0 || codes[k] >= n_laws)
        refuse("the margin code of coordinate " + std::to_string(k) + " is " + std::to_string(codes[k]) +
               "; the set has " + std::to_string(n_laws) + " laws, with codes from 0 to " + std::to_string(n_laws - 1));
    return d;
  }
};

}  // namespace laplace::penalty
