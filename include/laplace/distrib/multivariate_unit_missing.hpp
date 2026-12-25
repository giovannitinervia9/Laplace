// Unit-level derivatives of a multivariate distribution when some components of
// the response are missing: the unit contributes the log-density of the observed
// ones. A missing component is a NaN in the response.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/observed_unit.hpp>
#include <laplace/distrib/detail/lambda_table.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>

namespace laplace::distrib {

/**
 * \ingroup distrib_mv_unit
 * \brief Whether a law admits missing components, and the kernels of its observed components.
 *
 * The primary template marks a distribution as unavailable. The multivariate Gaussian and Student \f$t\f$, by
 * covariance and by precision, over `unstructured_pdmat<log_cholesky_bijector>` set `available = true`, `kernel` (the
 * interface of mv_unit_kernel) and `rule` (the interface of mv_unit_triples_rule). A law whose own kernel reads the
 * missing components sets `available = true` and specializes mv_unit_incomplete_kernel.
 *
 * \tparam D Multivariate distribution type.
 */
template <class D>
struct mv_unit_missing_rule {
  static constexpr bool available = false;
};

namespace detail_mv_unit {
template <class D, bool Precision, class Radial>
struct elliptical_missing_rule {
  static constexpr bool available = true;
  using kernel = observed_unit_kernel<Precision, Radial>;
  struct rule : observed_elliptical<Precision, Radial> {
    LAPLACE_HD explicit rule(const D& law) : observed_elliptical<Precision, Radial>(law.dim()) {}
  };
  // the law of o components
  LAPLACE_HD static D observed_law(int o) { return D(log_chol(o)); }
};
}  // namespace detail_mv_unit

template <>
struct mv_unit_missing_rule<mvgaussian1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_missing_rule<mvgaussian1_distrib<detail_mv_unit::log_chol>, false,
                                              detail_mv_unit::gaussian_radial> {};
template <>
struct mv_unit_missing_rule<mvgaussian2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_missing_rule<mvgaussian2_distrib<detail_mv_unit::log_chol>, true,
                                              detail_mv_unit::gaussian_radial> {};
template <>
struct mv_unit_missing_rule<mvstudent_t1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_missing_rule<mvstudent_t1_distrib<detail_mv_unit::log_chol>, false,
                                              detail_mv_unit::student_radial> {};
template <>
struct mv_unit_missing_rule<mvstudent_t2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_missing_rule<mvstudent_t2_distrib<detail_mv_unit::log_chol>, true,
                                              detail_mv_unit::student_radial> {};

/**
 * \ingroup distrib_mv_unit
 * \brief Concept satisfied by multivariate distributions whose units may have missing components.
 *
 * \tparam D Multivariate distribution type to check.
 */
template <class D>
concept mv_unit_admits_missing = mv_unit_missing_rule<D>::available;

/**
 * \ingroup distrib_mv_unit
 * \brief Whether a response has a missing component (a NaN).
 *
 * \param y Response of length `d`.
 * \param d Number of components.
 * \return `true` when at least one component is a NaN.
 */
LAPLACE_HD bool mv_unit_is_incomplete(const double* y, int d) {
  for (int j = 0; j < d; ++j)
    if (y[j] != y[j]) return true;
  return false;
}

namespace detail_mv_unit {

struct no_observed_kernel {
  struct unit_type {};
};

template <class D>
struct observed_kernel_of {
  using type = no_observed_kernel;
};
template <class D>
  requires requires { typename mv_unit_missing_rule<D>::kernel; }
struct observed_kernel_of<D> {
  using type = typename mv_unit_missing_rule<D>::kernel;
};

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_unit
 * \brief Unit-derivative kernel that reads a NaN in the response as a missing component.
 *
 * Has the interface of mv_unit_kernel and the same outputs, in the parameters of the complete law. A complete response
 * goes to `mv_unit_kernel<D>` unchanged. A response with missing components gives the derivatives of the log-density of
 * the observed ones; they are 0 in the parameters on which it does not depend, and all 0, with the value, when every
 * component is missing. For a law that does not satisfy mv_unit_admits_missing, or when `missing` is `false`, the
 * response is not inspected.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib`.
 * \tparam Complete Kernel of a complete response, constructed from a `D`.
 * \tparam Observed Kernel of the observed components, constructed from the dimension.
 */
template <multivariate_distrib D, class Complete = mv_unit_kernel<D>,
          class Observed = typename detail_mv_unit::observed_kernel_of<D>::type>
struct mv_unit_incomplete_kernel {
  /// Whether this law admits missing components.
  static constexpr bool admits = mv_unit_admits_missing<D>;
  using observed_type = Observed;

  /// Whether the kernel of a complete response can keep the derivatives of its matrix between units.
  static constexpr bool keeps_table = detail_mv_unit::keeps_lambda_table<Complete>;
  static_assert(!(admits && keeps_table),
                "the kernel of an incomplete response writes over the workspace that would hold the kept table");

  /// Kernel of a complete response.
  Complete complete;
  /// Number of components.
  int d;
  /// Whether a response may hold a NaN.
  bool missing;

  /// Per-unit prepared state: that of one of the two kernels.
  struct unit_type {
    /// State of a complete response.
    typename Complete::unit_type full{};
    /// State of a response with missing components.
    typename observed_type::unit_type part{};
    /// Which of the two is prepared.
    bool incomplete = false;
  };

  /**
   * \brief Construct the kernel from a distribution instance.
   * \param law Distribution instance.
   * \param may_miss Whether a response may hold a NaN.
   */
  LAPLACE_HD mv_unit_incomplete_kernel(const D& law, bool may_miss)
      : complete(law), d(law.dim()), missing(admits && may_miss) {}

  /// \brief Number of scalar parameters \f$P\f$ of the complete law.
  LAPLACE_HD int param_size() const { return complete.param_size(); }

  /**
   * \brief Workspace `double`s required by `prepare()`.
   * \param order Highest derivative order to be evaluated.
   * \param A Number of directions.
   * \return The larger of the two kernels' workspaces when a response may hold a NaN.
   */
  LAPLACE_HD int scratch_size(int order, int A) const {
    const int a = complete.scratch_size(order, A);
    if constexpr (admits) {
      if (missing) {
        const int b = observed_type(d).scratch_size(order, A);
        return a > b ? a : b;
      }
    }
    return a;
  }

  /**
   * \brief Prepare per-unit state in caller workspace `w`; see `mv_unit_block_kernel::prepare()`.
   * \param y Response of length `d`, a NaN where a component is missing.
   * \param par Parameter vector of length `param_size()`.
   * \param order Highest derivative order to be evaluated.
   * \param A Number of directions.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \param reuse With `keeps_table`, whether `w` still holds the workspace of an earlier call with the same `order`
   * and `A`, or has 0 as its first number: the derivatives of the matrix are then computed again only when its
   * parameters changed. Without effect for the other laws.
   * \return Prepared state.
   */
  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w,
                               bool reuse = false) const {
    unit_type u;
    if constexpr (admits) {
      if (missing && mv_unit_is_incomplete(y, d)) {
        u.incomplete = true;
        u.part = observed_type(d).prepare(y, par, order, A, w);
        return u;
      }
    }
    if constexpr (keeps_table) {
      u.full = complete.prepare(y, par, order, A, w, reuse);
    } else {
      (void)reuse;
      u.full = complete.prepare(y, par, order, A, w);
    }
    return u;
  }

  /// \brief Log-density of the observed components; see `mv_unit_block_kernel::value()`.
  LAPLACE_HD double value(const unit_type& u) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).value(u.part);
    }
    return complete.value(u.full);
  }

  /// \brief Gradient; see `mv_unit_block_kernel::d1()`.
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).d1(u.part, g);
    }
    complete.d1(u.full, g);
  }

  /// \brief Hessian; see `mv_unit_block_kernel::d2()`.
  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).d2(u.part, H);
    }
    complete.d2(u.full, H);
  }

  /// \brief Attach the directions; see `mv_unit_block_kernel::set_directions()`.
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).set_directions(u.part, xi);
    }
    complete.set_directions(u.full, xi);
  }

  /// \brief Contracted third derivatives; see `mv_unit_block_kernel::d3_contracted()`.
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).d3_contracted(u.part, M, c3, C);
    }
    complete.d3_contracted(u.full, M, c3, C);
  }

  /// \brief Contracted fourth derivatives; see `mv_unit_block_kernel::d4_contracted()`.
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if constexpr (admits) {
      if (u.incomplete) return observed_type(d).d4_contracted(u.part, M, n);
    }
    complete.d4_contracted(u.full, M, n);
  }
};

namespace detail_mv_unit {

struct no_observed_triples {
  struct unit_type {};
  template <class D>
  LAPLACE_HD explicit no_observed_triples(const D&) {}
};

template <class D>
struct observed_triples_of {
  using type = no_observed_triples;
};
template <mv_unit_admits_missing D>
struct observed_triples_of<D> {
  using type = mv_unit_triples<D, typename mv_unit_missing_rule<D>::rule>;
};

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_unit
 * \brief The evaluator of mv_unit_triples that reads a NaN in the response as a missing component.
 *
 * Has the interface and the outputs of mv_unit_triples. A complete response goes to it unchanged; otherwise the
 * derivatives are those of the log-density of the observed components, as in mv_unit_incomplete_kernel.
 *
 * \tparam D Multivariate distribution satisfying `mv_unit_has_triples`.
 */
template <class D>
  requires mv_unit_has_triples<D>
struct mv_unit_incomplete_triples {
  /// Whether this law admits missing components.
  static constexpr bool admits = mv_unit_admits_missing<D>;
  using observed_type = typename detail_mv_unit::observed_triples_of<D>::type;

  /// Evaluator of a complete response.
  mv_unit_triples<D> complete;
  /// Evaluator of the observed components.
  observed_type part;
  /// Number of components.
  int d;
  /// Whether a response may hold a NaN.
  bool missing;

  /// Per-unit prepared state: that of one of the two evaluators.
  struct unit_type {
    /// State of a complete response.
    typename mv_unit_triples<D>::unit_type full{};
    /// State of a response with missing components.
    typename observed_type::unit_type part{};
    /// Which of the two is prepared.
    bool incomplete = false;
  };

  /**
   * \brief Construct the evaluator from a distribution instance.
   * \param law Distribution instance.
   * \param may_miss Whether a response may hold a NaN.
   */
  LAPLACE_HD mv_unit_incomplete_triples(const D& law, bool may_miss)
      : complete(law), part(law), d(law.dim()), missing(admits && may_miss) {}

  /// \brief Number of scalar parameters \f$P\f$ of the complete law.
  LAPLACE_HD int param_size() const { return complete.param_size(); }

  /// \brief Workspace `double`s required by `prepare()`; see `mv_unit_triples::scratch_size()`.
  LAPLACE_HD int scratch_size(int order, int A) const {
    const int a = complete.scratch_size(order, A);
    if constexpr (admits) {
      if (missing) {
        const int b = part.scratch_size(order, A);
        return a > b ? a : b;
      }
    }
    return a;
  }

  /// \brief Prepare per-unit state in caller workspace `w`; see `mv_unit_triples::prepare()`.
  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, int A, double* w) const {
    unit_type u;
    if constexpr (admits) {
      if (missing && mv_unit_is_incomplete(y, d)) {
        u.incomplete = true;
        u.part = part.prepare(y, par, g, order, A, w);
        return u;
      }
    }
    u.full = complete.prepare(y, par, g, order, A, w);
    return u;
  }

  /// \brief Attach the directions; see `mv_unit_triples::set_directions()`.
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if constexpr (admits) {
      if (u.incomplete) return part.set_directions(u.part, xi);
    }
    complete.set_directions(u.full, xi);
  }

  /// \brief Fourth derivatives along triples; see `mv_unit_triples::d4_triples()`.
  LAPLACE_HD void d4_triples(const unit_type& u, int T, const double* c, const double* U, const double* V,
                             const double* W, double* d4) const {
    if constexpr (admits) {
      if (u.incomplete) return part.d4_triples(u.part, T, c, U, V, W, d4);
    }
    complete.d4_triples(u.full, T, c, U, V, W, d4);
  }

  /// \brief Fifth derivatives along triples; see `mv_unit_triples::d5_triples()`.
  LAPLACE_HD void d5_triples(const unit_type& u, int T, const double* c, const double* U, const double* V,
                             const double* W, double* d5) const {
    if constexpr (admits) {
      if (u.incomplete) return part.d5_triples(u.part, T, c, U, V, W, d5);
    }
    complete.d5_triples(u.full, T, c, U, V, W, d5);
  }
};

/**
 * \ingroup distrib_mv_unit
 * \brief Workspace `double`s required by `mv_unit_incomplete_expected_info()`.
 *
 * \tparam D Multivariate distribution satisfying `mv_unit_admits_missing` and `mv_unit_has_expected_info`.
 * \param law Distribution instance.
 * \return Number of `double` elements.
 */
template <multivariate_distrib D>
  requires(mv_unit_admits_missing<D> && mv_unit_has_expected_info<D>)
LAPLACE_HD int mv_unit_incomplete_expected_info_scratch_size(const D& law) {
  const int d = law.dim();
  const typename mv_unit_missing_rule<D>::rule r(law);
  const int P = r.param_size();
  return r.unit_size(1) + r.vec_size() + P + P + 2 * P * P + P + mv_unit_expected_info_scratch_size(law) + d;
}

/**
 * \ingroup distrib_mv_unit
 * \brief Expected information of the observed components of a unit, in the parameters of the complete law.
 *
 * \f$I = J^\top I_o J\f$, with \f$I_o\f$ the expected information of the law of the \f$o\f$ observed components in its
 * own parameters and \f$J\f$ the derivatives of those in the parameters of the complete law.
 *
 * \tparam D Multivariate distribution satisfying `mv_unit_admits_missing` and `mv_unit_has_expected_info`.
 * \param law Distribution instance.
 * \param y Response, a NaN where a component is missing; only which components are missing matters.
 * \param par Parameter vector of length \f$P\f$.
 * \param I Output array of length \f$P^2\f$ (full symmetric, row-major).
 * \param w Caller workspace of at least `mv_unit_incomplete_expected_info_scratch_size(law)` doubles.
 */
template <multivariate_distrib D>
  requires(mv_unit_admits_missing<D> && mv_unit_has_expected_info<D>)
LAPLACE_HD void mv_unit_incomplete_expected_info(const D& law, const double* y, const double* par, double* I,
                                                 double* w) {
  const typename mv_unit_missing_rule<D>::rule r(law);
  const int d = law.dim();
  const int P = r.param_size();
  const int n_shape = P - d - d * (d + 1) / 2;
  for (int k = 0; k < P * P; ++k) I[k] = 0.0;
  const auto u = r.prepare(y, par, nullptr, 1, w);
  const int o = u.o;
  if (o == 0) return;
  double* const vec = w + r.unit_size(1);
  double* const x = vec + r.vec_size();
  double* const po = x + P;
  double* const J = po + P;        // P rows of Po
  double* const Io = J + P * P;
  double* const t = Io + P * P;
  double* const ws = t + P;
  const int Pb = o + o * (o + 1) / 2;
  const int Po = Pb + n_shape;

  for (int k = 0; k < o; ++k) {
    po[k] = par[u.perm[u.m0 + k]];
    for (int j = 0; j <= k; ++j) {
      const double f = u.F[(u.m0 + k) * u.n + u.m0 + j];
      po[o + k * (k + 1) / 2 + j] = j == k ? math::log(f) : f;
    }
  }
  if (n_shape > 0) po[Pb] = par[P - 1];
  mv_unit_expected_info(mv_unit_missing_rule<D>::observed_law(o), po, Io, ws);

  for (int p = 0; p < P; ++p) x[p] = 0.0;
  for (int p = 0; p < P; ++p) {
    x[p] = 1.0;
    r.single(u, x, nullptr, vec);
    r.inner_direction(u, x, vec, J + p * Po);
    if (n_shape > 0) J[p * Po + Pb] = x[P - 1];
    x[p] = 0.0;
  }
  for (int p = 0; p < P; ++p) {
    for (int b = 0; b < Po; ++b) {
      t[b] = 0.0;
      for (int a = 0; a < Po; ++a) t[b] += J[p * Po + a] * Io[a * Po + b];
    }
    for (int q = 0; q <= p; ++q) {
      double s = 0.0;
      for (int b = 0; b < Po; ++b) s += t[b] * J[q * Po + b];
      I[p * P + q] = I[q * P + p] = s;
    }
  }
}

}  // namespace laplace::distrib
