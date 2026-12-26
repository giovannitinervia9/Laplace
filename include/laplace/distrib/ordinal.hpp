// ordinal_distrib (laplace::distrib): the ordinal categorical distribution of N
// trials over K >= 2 ordered categories, parameterized by K - 1 linear
// predictors eta under the cumulative, adjacent, or sequential comparison and
// one of the five scalar links (logit, probit, cauchit, cloglog, loglog), with
// optional reversal of the link inverse.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/multinomial_common.hpp>
#include <laplace/distrib/detail/ordinal_core.hpp>
#include <laplace/distrib/detail/simplex_common.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/math/elementary.hpp>

#include <cstdint>
#include <vector>

namespace laplace::distrib {

/**
 * \ingroup distrib_ordinal
 * \brief Empty state of `ordinal_distrib`.
 *
 * The law has no indexed parameter, so `theta_state()` returns this type with no members.
 *
 * \see ordinal_distrib, distrib_ordinal
 */
struct ordinal_state {};

/**
 * \ingroup distrib_ordinal
 * \brief Ordinal categorical distribution of \f$N\f$ trials over \f$K\f$ ordered categories.
 *
 * Models counts \f$Y = (Y_1, \dots, Y_K)\f$ with \f$\sum_{j=1}^K Y_j = N\f$ from \f$K - 1\f$
 * linear predictors \f$\eta_1, \dots, \eta_{K-1}\f$ via a `comparison` (`cumulative`,
 * `adjacent`, or `sequential`), a scalar `link` (`logit`, `probit`, `cauchit`, `cloglog`, or
 * `loglog`), and a `reverse` flag. Satisfies `multivariate_distrib`.
 *
 * \see ordinal_state, ordinal_comparison, distrib_ordinal, distrib_multivariate
 */
struct ordinal_distrib {
  /// \ingroup distrib_ordinal
  /// \brief Number of ordered categories \f$K \ge 2\f$.
  int categories = 2;
  /// \ingroup distrib_ordinal
  /// \brief Comparison type (`cumulative`, `adjacent`, or `sequential`).
  ordinal_comparison comparison = ordinal_comparison::cumulative;
  /// \ingroup distrib_ordinal
  /// \brief Scalar link map (`logit`, `probit`, `cauchit`, `cloglog`, or `loglog`).
  bijector::scalar_bijector_map link = bijector::scalar_bijector_map::logit;
  /// \ingroup distrib_ordinal
  /// \brief Whether to swap \f$F\f$ and \f$1 - F\f$ in the comparison definition.
  bool reverse = false;
  /// \ingroup distrib_ordinal
  /// \brief Number of trials \f$N \ge 1\f$, or \f$0\f$ for the sum of each unit's counts.
  double size = 0.0;

  /// \ingroup distrib_ordinal
  /// \brief Normalization regime (`distrib_normalization::proper`).
  static constexpr distrib_normalization normalization = distrib_normalization::proper;
  /// \ingroup distrib_ordinal
  /// \brief Distribution kind (`distrib_kind::discrete`).
  static constexpr distrib_kind kind = distrib_kind::discrete;
  /// \ingroup distrib_ordinal
  /// \brief Number of declared parameters: \f$\eta\f$ (`vector`) only.
  static constexpr int n_params = 1;
  /// \ingroup distrib_ordinal
  /// \brief Descriptor of `eta` (dense, \f$K - 1\f$ coordinates, `infinitely_smooth`).
  static constexpr distrib_mv_param_info params[n_params] = {
      {"eta", distrib_mv_param_kind::vector, -distrib_infinity, distrib_infinity, infinitely_smooth}};
  /// \ingroup distrib_ordinal
  /// \brief Precomputed state type returned by `theta_state()`, here `ordinal_state`.
  using state_type = ordinal_state;

  /**
   * \ingroup distrib_ordinal
   * \brief Default constructor (\f$K = 2\f$, cumulative logit, `reverse = false`, `size = 0`).
   */
  LAPLACE_HD ordinal_distrib() = default;

  /**
   * \ingroup distrib_ordinal
   * \brief Construct an ordinal distribution.
   * \param categories Number of categories \f$K \ge 2\f$.
   * \param comparison Comparison type.
   * \param link Scalar link map.
   * \param reverse Whether to exchange \f$F\f$ and \f$1 - F\f$.
   * \param size Number of trials, or \f$0\f$ for the sum of the unit's counts.
   */
  LAPLACE_HD ordinal_distrib(int categories, ordinal_comparison comparison, bijector::scalar_bijector_map link,
                             bool reverse = false, double size = 0.0)
      : categories(categories), comparison(comparison), link(link), reverse(reverse), size(size) {}

  /**
   * \ingroup distrib_ordinal
   * \brief Return the core evaluator carrying the law's configuration.
   */
  LAPLACE_HD detail_ordinal::ordinal_core core() const { return {categories, comparison, link, reverse}; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the observation dimension \f$K\f$ (`categories`).
   */
  LAPLACE_HD int dim() const { return categories; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the number of observation coordinates (`categories`).
   */
  LAPLACE_HD int y_coord_size() const { return categories; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the number of coordinates of `eta` (\f$K - 1\f$).
   */
  LAPLACE_HD int param_size(int) const { return categories - 1; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the starting index of `eta` in `x` (`0`).
   */
  LAPLACE_HD int param_offset(int) const { return 0; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the length of the indexed parameter array (`0`).
   */
  LAPLACE_HD int theta_size() const { return 0; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the number of state doubles (`0`).
   */
  LAPLACE_HD int state_size() const { return 0; }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the per-unit working scratch size in `double` elements.
   */
  LAPLACE_HD int scratch_size() const {
    const int s = core().prepared_size() + 2 * (categories - 1);
    return s > categories ? s : categories;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Return the empty state of the law.
   */
  LAPLACE_HD state_type theta_state(const double*, double*) const { return {}; }

  /**
   * \ingroup distrib_ordinal
   * \brief Number of trials \f$N\f$ of the unit with counts \f$y\f$: `size`, or the sum of the counts when `size` is \f$0\f$.
   */
  LAPLACE_HD double trials(const double* y) const {
    if (size != 0.0) return size;
    double s = 0.0;
    for (int j = 0; j < categories; ++j) s += y[j];
    return s;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Check whether \f$y\f$ is a point of the support.
   */
  LAPLACE_HD bool in_support(const double* y) const {
    double s = 0.0;
    for (int j = 0; j < categories; ++j) {
      if (!(y[j] >= 0.0) || y[j] != Kokkos::floor(y[j])) return false;
      s += y[j];
    }
    return size != 0.0 ? s == size : s < distrib_infinity;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Evaluate the ordinal log-mass \f$\ell(\eta; y)\f$.
   */
  LAPLACE_HD double logpmf(const state_type&, const double* y, const double* x) const {
    if (!in_support(y)) return -distrib_infinity;
    const auto c = core();
    if (!c.in_domain(x)) return -distrib_infinity;
    const double n = trials(y);
    if (n == 0.0) return 0.0;
    if (n == 1.0) {
      for (int j = 0; j < categories; ++j) {
        if (y[j] > 0.0) return c.log_probability(x, j);
      }
      return -distrib_infinity;
    }
    struct logp_eval {
      detail_ordinal::ordinal_core c;
      const double* x;
      const double* y;
      bool* bad;
      LAPLACE_HD double operator()(int j) const {
        const double lp = c.log_probability(x, j);
        if (y[j] > 0.0 && lp == -distrib_infinity) *bad = true;
        return lp;
      }
    };
    bool bad = false;
    const double v = detail_simplex::multinomial_log_mass(y, categories, n, logp_eval{c, x, y, &bad});
    return bad ? -distrib_infinity : v;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Evaluate derivatives of the log-mass of order `K` in \f$\theta\f$ and `A` (\f$\le 2\f$) in \f$\eta\f$.
   */
  template <int K, int... A>
  LAPLACE_HD bool logpmf_dk(const state_type& st, const double* y, const double* x, const int*, double* out,
                            double* w) const {
    static_assert(sizeof...(A) <= 1, "ordinal_distrib has one dense parameter");
    constexpr int An = (0 + ... + A);
    static_assert(An <= 2, "ordinal_distrib: the kernels of the unit give the higher orders");
    if constexpr (K > 0) {
      return false;
    } else if constexpr (An == 0) {
      out[0] = logpmf(st, y, x);
      return true;
    } else {
      const int P = categories - 1;
      const int n_out = sym_tensor_size(P, An);
      const auto c = core();
      if (!c.prepare(y, x, An, w)) {
        for (int i = 0; i < n_out; ++i) out[i] = 0.0;
        return true;
      }
      double* e0 = w + c.prepared_size();
      for (int p = 0; p < P; ++p) e0[p] = 0.0;
      if constexpr (An == 1) {
        for (int p = 0; p < P; ++p) {
          e0[p] = 1.0;
          const double* dirs[1] = {e0};
          out[p] = c.derivative(y, w, 1, dirs);
          e0[p] = 0.0;
        }
      } else {
        double* e1 = e0 + P;
        for (int p = 0; p < P; ++p) e1[p] = 0.0;
        detail_simplex::tuple_walk tw(2, P);
        tw.first();
        int pos = 0;
        do {
          e0[tw.t[0]] = 1.0;
          e1[tw.t[1]] = 1.0;
          const double* dirs[2] = {e0, e1};
          out[pos++] = c.derivative(y, w, 2, dirs);
          e0[tw.t[0]] = 0.0;
          e1[tw.t[1]] = 0.0;
        } while (tw.next());
      }
      return true;
    }
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Evaluate the expected Fisher information in \f$\eta\f$ (packed lower triangle, order zero only).
   */
  template <int K, int... A>
  LAPLACE_HD bool expected_info_dk(const state_type&, int slot_a, int slot_b, const int*, const double* x, const int*,
                                   double* out, double* w) const {
    static_assert(sizeof...(A) <= 1, "ordinal_distrib has one dense parameter");
    constexpr int An = (0 + ... + A);
    static_assert(An == 0, "ordinal_distrib: expected_info_dk supports order zero only");
    if constexpr (K > 0) {
      return false;
    } else {
      if (slot_a != 0 || slot_b != 0) return false;
      const int P = categories - 1;
      const int n_out = P * (P + 1) / 2;
      const double n_trials = known_trials();
      if (size == 0.0) {
        for (int i = 0; i < n_out; ++i) out[i] = n_trials;
        return true;
      }
      const auto c = core();
      for (int i = 0; i < n_out; ++i) out[i] = 0.0;
      if (!c.in_domain(x)) return true;

      if (comparison == ordinal_comparison::sequential) {
        double log_surv = 0.0;
        for (int k = 0; k < P; ++k) {
          double G[2], H[2];
          detail_ordinal::terms<1>(link, reverse, x[k], G, H);
          out[k * (k + 1) / 2 + k] = n_trials * math::exp(log_surv) * (-(G[1] * H[1]));
          log_surv += H[0];
        }
      } else if (comparison == ordinal_comparison::adjacent) {
        double* p = w;
        double* dpsi = w + categories;
        probabilities(x, p);
        for (int k = 0; k < P; ++k) {
          double ps[2];
          detail_ordinal::psi<1>(link, x[k], ps);
          dpsi[k] = ps[1];
        }
        for (int a = 0; a < P; ++a) {
          double upper = 0.0;
          for (int j = a + 1; j < categories; ++j) upper += p[j];
          double lower = 0.0;
          for (int b = 0; b <= a; ++b) {
            lower += p[b];
            out[a * (a + 1) / 2 + b] = n_trials * dpsi[a] * dpsi[b] * lower * upper;
          }
        }
      } else {
        // cumulative
        double G0[2], H0[2];
        detail_ordinal::terms<1>(link, reverse, x[0], G0, H0);
        out[0] += n_trials * math::exp(G0[0]) * G0[1] * G0[1];

        double GP[2], HP[2];
        detail_ordinal::terms<1>(link, reverse, x[P - 1], GP, HP);
        out[(P - 1) * P / 2 + (P - 1)] += n_trials * math::exp(HP[0]) * HP[1] * HP[1];

        for (int k = 1; k < P; ++k) {
          const int hi = reverse ? (k - 1) : k;
          const int lo = reverse ? k : (k - 1);
          double h[3];
          detail_ordinal::cell_partials<1>(link, x[hi], x[hi] - x[lo], h);
          const double pk = math::exp(h[0]);
          const double hc = h[detail_ordinal::cell_index(1, 0)];
          const double hw = h[detail_ordinal::cell_index(1, 1)];
          const double ghi = hc + hw;
          const double glo = -hw;
          const int a = hi > lo ? hi : lo;
          const int b = hi > lo ? lo : hi;
          out[hi * (hi + 1) / 2 + hi] += n_trials * pk * ghi * ghi;
          out[lo * (lo + 1) / 2 + lo] += n_trials * pk * glo * glo;
          out[a * (a + 1) / 2 + b] += n_trials * pk * ghi * glo;
        }
      }
      return true;
    }
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Compute the category probabilities \f$p_1, \dots, p_K\f$ from \f$\eta\f$.
   */
  LAPLACE_HD void probabilities(const double* x, double* p) const {
    const auto c = core();
    for (int j = 0; j < categories; ++j) p[j] = math::exp(c.log_probability(x, j));
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Compute \f$P(Y \le k)\f$ and \f$P(Y > k)\f$ for \f$k \in \{1, \dots, K - 1\}\f$.
   */
  LAPLACE_HD void cumulative_probabilities(const double* x, int k, double& lower, double& upper) const {
    const auto c = core();
    if (!c.in_domain(x) || k < 1 || k >= categories) {
      lower = upper = math::detail::quiet_nan();
      return;
    }
    if (comparison == ordinal_comparison::cumulative) {
      double g = 0.0, h = 0.0;
      detail_ordinal::terms<0>(link, reverse, x[k - 1], &g, &h);
      lower = math::exp(g);
      upper = math::exp(h);
      return;
    }
    double lo = 0.0, up = 0.0;
    for (int j = 0; j < k; ++j) lo += math::exp(c.log_probability(x, j));
    for (int j = k; j < categories; ++j) up += math::exp(c.log_probability(x, j));
    lower = lo;
    upper = up;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Draw one count vector \f$y\f$ of `size` trials (all NaN when `size == 0` or outside the domain).
   */
  LAPLACE_HD void rng(const state_type& st, const double* x, std::uint64_t seed, std::uint64_t unit, double* y) const {
    if (size == 0.0) {
      const double qnan = known_trials();
      for (int j = 0; j < categories; ++j) y[j] = qnan;
      return;
    }
    rng(st, x, seed, unit, size, y);
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Draw one count vector \f$y\f$ of `n` trials (all NaN outside the domain).
   */
  LAPLACE_HD void rng(const state_type&, const double* x, std::uint64_t seed, std::uint64_t unit, double n,
                      double* y) const {
    if (!core().in_domain(x)) {
      const double qnan = math::detail::quiet_nan();
      for (int j = 0; j < categories; ++j) y[j] = qnan;
      return;
    }
    probabilities(x, y);
    detail_simplex::draw_multinomial_counts(y, categories, n, seed, unit);
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Write the mean \f$\mathbb{E}[Y] = N p\f$ into `out` (NaN when `size == 0`).
   */
  LAPLACE_HD void mean(const double*, const double* x, double* out) const {
    const double n = known_trials();
    probabilities(x, out);
    for (int j = 0; j < categories; ++j) out[j] *= n;
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Write the packed lower-triangular covariance \f$N(\operatorname{diag} p - p p^\top)\f$ (NaN when `size == 0`).
   */
  LAPLACE_HD void covariance(const double*, const double* x, double* out, double* w) const {
    const double n = known_trials();
    probabilities(x, w);
    for (int i = 0; i < categories; ++i) {
      for (int j = 0; j <= i; ++j) out[i * (i + 1) / 2 + j] = n * ((i == j ? w[i] : 0.0) - w[i] * w[j]);
    }
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Compute starting values of \f$\eta\f$ on the host from pooled sample counts.
   */
  void start_value(const distrib_mv_sample_summary& s, double*, double* x) const {
    const int K = categories;
    const int P = K - 1;
    std::vector<double> n(static_cast<std::size_t>(K));
    bool any_zero = false;
    for (int j = 0; j < K; ++j) {
      n[static_cast<std::size_t>(j)] = s.mean[static_cast<std::size_t>(j)] * static_cast<double>(s.count);
      if (n[static_cast<std::size_t>(j)] <= 0.0) any_zero = true;
    }
    if (any_zero) {
      for (int j = 0; j < K; ++j) n[static_cast<std::size_t>(j)] += 0.5;
    }
    const auto mir = mirrored_link(link);
    for (int k = 0; k < P; ++k) {
      double a = 0.0;
      double b = 0.0;
      if (comparison == ordinal_comparison::cumulative) {
        for (int j = 0; j <= k; ++j) a += n[static_cast<std::size_t>(j)];
        for (int j = k + 1; j < K; ++j) b += n[static_cast<std::size_t>(j)];
      } else if (comparison == ordinal_comparison::adjacent) {
        a = n[static_cast<std::size_t>(k)];
        b = n[static_cast<std::size_t>(k + 1)];
      } else {
        a = n[static_cast<std::size_t>(k)];
        for (int j = k + 1; j < K; ++j) b += n[static_cast<std::size_t>(j)];
      }
      const double den = a + b;
      double t = a / den;
      double tc = b / den;
      if (reverse) {
        const double tmp = t;
        t = tc;
        tc = tmp;
      }
      if (t <= 0.5) {
        x[k] = bijector::scalar_bijector{link}.forward(t);
      } else {
        x[k] = -bijector::scalar_bijector{mir}.forward(tc);
      }
    }
  }

  /**
   * \ingroup distrib_ordinal
   * \brief Return `size`, or NaN when `size == 0`.
   */
  LAPLACE_HD double known_trials() const { return size != 0.0 ? size : Kokkos::Experimental::quiet_NaN_v<double>; }

 private:
  static bijector::scalar_bijector_map mirrored_link(bijector::scalar_bijector_map l) {
    using bmap = bijector::scalar_bijector_map;
    if (l == bmap::cloglog) return bmap::loglog;
    if (l == bmap::loglog) return bmap::cloglog;
    return l;
  }
};

}  // namespace laplace::distrib

// Included here so that every use of the law sees its unit kernels.
#include <laplace/distrib/detail/ordinal_unit.hpp>
