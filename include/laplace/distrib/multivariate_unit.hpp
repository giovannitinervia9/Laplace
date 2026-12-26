// Unit-level derivatives of a multivariate distribution with one predictor per
// scalar parameter: value, gradient, Hessian, contracted third and fourth order
// derivatives along a symmetric matrix M and A directions xi, and the expected
// Fisher information matrix.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <concepts>
#include <cstddef>
#include <utility>

namespace laplace::distrib {

namespace detail_mv_unit {

template <class D, std::size_t... J>
constexpr int count_dense_params(std::index_sequence<J...>) {
  return (0 + ... + (mv_param_dense(D::params[J].kind) ? 1 : 0));
}

template <class D, std::size_t... J>
LAPLACE_HD int sum_dense_param_size(const D& law, std::index_sequence<J...>) {
  return (0 + ... + (mv_param_dense(D::params[J].kind) ? law.param_size(static_cast<int>(J)) : 0));
}

template <int A, int K, class Fn>
LAPLACE_HD void scatter_blk(int dx, const int* idx, int k, const double* blk, Fn&& f) {
  int full[K];
  for (int m = 0; m < k; ++m) full[A + m] = dx + idx[m];
  if constexpr (A == 0) {
    f(full, blk[0]);
  } else if constexpr (A == 1) {
    for (int a0 = 0; a0 < dx; ++a0) {
      full[0] = a0;
      f(full, blk[a0]);
    }
  } else if constexpr (A == 2) {
    for (int i = 0; i < dx; ++i) {
      for (int j = 0; j <= i; ++j) {
        full[0] = j;
        full[1] = i;
        f(full, blk[i * (i + 1) / 2 + j]);
      }
    }
  } else if constexpr (A == 3) {
    int p = 0;
    for (int a0 = 0; a0 < dx; ++a0) {
      for (int a1 = a0; a1 < dx; ++a1) {
        for (int a2 = a1; a2 < dx; ++a2, ++p) {
          full[0] = a0;
          full[1] = a1;
          full[2] = a2;
          f(full, blk[p]);
        }
      }
    }
  } else if constexpr (A == 4) {
    int p = 0;
    for (int a0 = 0; a0 < dx; ++a0) {
      for (int a1 = a0; a1 < dx; ++a1) {
        for (int a2 = a1; a2 < dx; ++a2) {
          for (int a3 = a2; a3 < dx; ++a3, ++p) {
            full[0] = a0;
            full[1] = a1;
            full[2] = a2;
            full[3] = a3;
            f(full, blk[p]);
          }
        }
      }
    }
  }
}

template <int k, int A, class D>
LAPLACE_HD bool eval_dk(const D& law, const typename D::state_type& st, const double* y, const double* x,
                        const int* idx, double* blk, double* ws) {
  if constexpr (D::kind == distrib_kind::continuous) {
    return law.template logpdf_dk<k, A>(st, y, x, idx, blk, ws);
  } else {
    return law.template logpmf_dk<k, A>(st, y, x, idx, blk, ws);
  }
}

template <int k, int A, int K, class D, class Fn>
LAPLACE_HD void library_block(const D& law, const typename D::state_type& st, const double* y, const double* x, int dx,
                              double* blk, double* ws, Fn&& f) {
  const int q = law.theta_size();
  if constexpr (k == 0) {
    if (eval_dk<0, A>(law, st, y, x, nullptr, blk, ws)) scatter_blk<A, K>(dx, nullptr, 0, blk, f);
  } else if constexpr (k == 1) {
    for (int i0 = 0; i0 < q; ++i0) {
      const int idx[1] = {i0};
      if (eval_dk<1, A>(law, st, y, x, idx, blk, ws)) scatter_blk<A, K>(dx, idx, 1, blk, f);
    }
  } else if constexpr (k == 2) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1) {
        const int idx[2] = {i0, i1};
        if (eval_dk<2, A>(law, st, y, x, idx, blk, ws)) scatter_blk<A, K>(dx, idx, 2, blk, f);
      }
    }
  } else if constexpr (k == 3) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1) {
        for (int i2 = i1; i2 < q; ++i2) {
          const int idx[3] = {i0, i1, i2};
          if (eval_dk<3, A>(law, st, y, x, idx, blk, ws)) scatter_blk<A, K>(dx, idx, 3, blk, f);
        }
      }
    }
  } else if constexpr (k == 4) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1) {
        for (int i2 = i1; i2 < q; ++i2) {
          for (int i3 = i2; i3 < q; ++i3) {
            const int idx[4] = {i0, i1, i2, i3};
            if (eval_dk<4, A>(law, st, y, x, idx, blk, ws)) scatter_blk<A, K>(dx, idx, 4, blk, f);
          }
        }
      }
    }
  }
}

template <class D>
concept has_info_scratch_size = requires(const D d) {
  { d.info_scratch_size() } -> std::convertible_to<int>;
};

template <class D>
LAPLACE_HD int info_workspace(const D& law) {
  if constexpr (has_info_scratch_size<D>) {
    const int a = law.scratch_size();
    const int b = law.info_scratch_size();
    return a > b ? a : b;
  } else {
    return law.scratch_size();
  }
}

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_unit
 * \brief Concept for a multivariate distribution exposing expected Fisher information blocks.
 *
 * Requires `expected_info_dk<0>()` returning `bool`.
 *
 * \tparam D Multivariate distribution type to check.
 */
template <class D>
concept mv_unit_has_expected_info =
    requires(const D d, const typename D::state_type& st, const double* p, const int* i, double* w) {
      { d.template expected_info_dk<0>(st, 0, 0, i, p, i, w, w) } -> std::same_as<bool>;
    };

/**
 * \ingroup distrib_mv_unit
 * \brief General unit-derivative kernel built from a multivariate distribution's derivative blocks.
 *
 * Evaluates the log-density (or log-mass), gradient, full symmetric Hessian,
 * and contracted third and fourth order derivatives for a single observation
 * \f$y\f$ with parameter vector \f$\mathrm{par} = (x, \theta)\f$ of length
 * \f$P = d_x + q\f$, reading every derivative entry from `logpdf_dk` or
 * `logpmf_dk`.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib` with
 *           a single dense parameter at index 0.
 */
template <multivariate_distrib D>
struct mv_unit_block_kernel {
  static_assert(detail_mv_unit::count_dense_params<D>(std::make_index_sequence<D::n_params>{}) == 1,
                "mv_unit_block_kernel requires exactly one dense parameter");
  static_assert(mv_param_dense(D::params[0].kind),
                "mv_unit_block_kernel requires parameter 0 to be the dense parameter");

  /// Underlying multivariate distribution instance.
  D law;

  /// Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type {
    /// Observation vector of length `law.dim()`.
    const double* y;
    /// Parameter vector \f$(x, \theta)\f$ of length `param_size()`.
    const double* par;
    /// Direction matrix \f$\xi\f$ of shape `A x P` (row-major), set by `set_directions()`.
    const double* xi;
    /// Number of directions \f$A \ge 0\f$.
    int A;
    /// Precomputed distribution state returned by `law.theta_state()`.
    typename D::state_type st;
    /// Workspace buffer for a single derivative block.
    double* blk;
    /// Workspace buffer passed as scratch to `law`.
    double* ws;
  };

  /**
   * \brief Return the total number of scalar parameters \f$P = d_x + q\f$.
   * \return Dense parameter size plus `law.theta_size()`.
   */
  LAPLACE_HD int param_size() const { return dense_size() + law.theta_size(); }

  /**
   * \brief Return the number of workspace `double`s required by `prepare()`.
   * \param order Highest derivative order to be evaluated (\f$0 \le \mathrm{order} \le 4\f$).
   * \param A Number of directions (unused by the block route).
   * \return Number of `double` elements required in `w`.
   */
  LAPLACE_HD int scratch_size(int order, int A) const {
    (void)A;
    return law.state_size() + law.scratch_size() + blk_size(order);
  }

  /**
   * \brief Prepare per-unit state in caller workspace `w`.
   * \param y Observation vector of length `law.dim()`.
   * \param par Parameter vector \f$(x, \theta)\f$ of length `param_size()`.
   * \param order Highest derivative order to be evaluated.
   * \param A Number of directions \f$A \ge 0\f$.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \return Prepared `unit_type` valid while `y`, `par`, and `w` remain alive.
   */
  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    (void)order;
    const int dx = dense_size();
    const int ss = law.state_size();
    const int sc = law.scratch_size();
    return unit_type{y, par, nullptr, A, law.theta_state(par + dx, w), w + ss + sc, w + ss};
  }

  /**
   * \brief Evaluate the log-density (continuous) or log-mass (discrete) \f$\ell(y; \mathrm{par})\f$.
   * \param u Prepared unit state from `prepare()`.
   * \return Log-density or log-mass value.
   */
  LAPLACE_HD double value(const unit_type& u) const {
    if constexpr (D::kind == distrib_kind::continuous) {
      return law.logpdf(u.st, u.y, u.par);
    } else {
      return law.logpmf(u.st, u.y, u.par);
    }
  }

  /**
   * \brief Evaluate the first derivative vector \f$g_p = \partial_p \ell\f$ of length \f$P\f$.
   * \param u Prepared unit state from `prepare()`.
   * \param g Output array of length `param_size()`.
   */
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    const int dx = dense_size();
    const int P = dx + law.theta_size();
    for (int p = 0; p < P; ++p) g[p] = 0.0;
    d1_visitor visit{g};
    detail_mv_unit::library_block<0, 1, 1>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<1, 0, 1>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
  }

  /**
   * \brief Evaluate the full symmetric Hessian \f$H_{pq} = \partial_{pq} \ell\f$ (\f$P \times P\f$, row-major).
   * \param u Prepared unit state from `prepare()`.
   * \param H Output array of length `param_size() * param_size()`.
   */
  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int dx = dense_size();
    const int P = dx + law.theta_size();
    for (int i = 0; i < P * P; ++i) H[i] = 0.0;
    d2_visitor visit{H, P};
    detail_mv_unit::library_block<0, 2, 2>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<1, 1, 2>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<2, 0, 2>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
  }

  /**
   * \brief Attach the \f$A\f$ contraction directions \f$\xi_0, \dots, \xi_{A-1}\f$ to `u`.
   * \param u Prepared unit state from `prepare()`.
   * \param xi Pointer to \f$A \times P\f$ direction values (row-major; may be `nullptr` when `u.A == 0`).
   */
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const { u.xi = xi; }

  /**
   * \brief Evaluate the contracted third derivatives \f$c_{3,t} = \sum_{pq} M_{pq}\ell_{pqt}\f$ and \f$C_{a,pq} = \sum_t \ell_{pqt}\xi_{a,t}\f$.
   * \param u Prepared unit state with directions set via `set_directions()`.
   * \param M Symmetric \f$P \times P\f$ matrix (row-major, any sign).
   * \param c3 Output vector of length \f$P\f$.
   * \param C Output array of length \f$A P^2\f$ holding \f$A\f$ full symmetric \f$P \times P\f$ matrices.
   */
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int dx = dense_size();
    const int P = dx + law.theta_size();
    for (int t = 0; t < P; ++t) c3[t] = 0.0;
    for (int i = 0; i < u.A * P * P; ++i) C[i] = 0.0;

    d3_visitor visit{M, u.xi, c3, C, P, u.A};
    detail_mv_unit::library_block<0, 3, 3>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<1, 2, 3>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<2, 1, 3>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<3, 0, 3>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
  }

  /**
   * \brief Evaluate the contracted fourth derivatives \f$n_{ab} = \sum_{pqrs} M_{pq}\ell_{pqrs}\xi_{a,r}\xi_{b,s}\f$ for \f$a \le b\f$.
   * \param u Prepared unit state with directions set via `set_directions()`.
   * \param M Symmetric \f$P \times P\f$ matrix (row-major, any sign).
   * \param n Output array of length \f$A(A+1)/2\f$ for pairs \f$(0,0), (0,1), \dots, (A-1, A-1)\f$.
   */
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int nAB = u.A * (u.A + 1) / 2;
    for (int ab = 0; ab < nAB; ++ab) n[ab] = 0.0;
    if (u.A <= 0) return;

    const int dx = dense_size();
    const int P = dx + law.theta_size();

    d4_visitor visit{M, u.xi, n, P, u.A};
    detail_mv_unit::library_block<0, 4, 4>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<1, 3, 4>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<2, 2, 4>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<3, 1, 4>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
    detail_mv_unit::library_block<4, 0, 4>(law, u.st, u.y, u.par, dx, u.blk, u.ws, visit);
  }

 private:
  struct d1_visitor {
    double* g;
    LAPLACE_HD void operator()(const int* t, double v) const { g[t[0]] = v; }
  };

  struct d2_visitor {
    double* H;
    int P;
    LAPLACE_HD void operator()(const int* t, double v) const { H[t[0] * P + t[1]] = H[t[1] * P + t[0]] = v; }
  };

  struct d3_visitor {
    const double* M;
    const double* xi;
    double* c3;
    double* C;
    int P;
    int A;
    LAPLACE_HD void operator()(const int* t, double v) const {
      double scale = 1.0;
      if (t[0] == t[2]) {
        scale = 1.0 / 6.0;
      } else if (t[0] == t[1] || t[1] == t[2]) {
        scale = 0.5;
      }
      const double w = v * scale;
      const int perm[6][3] = {
          {t[0], t[1], t[2]}, {t[0], t[2], t[1]}, {t[1], t[0], t[2]},
          {t[1], t[2], t[0]}, {t[2], t[0], t[1]}, {t[2], t[1], t[0]},
      };
      for (int s = 0; s < 6; ++s) {
        const int p = perm[s][0], q = perm[s][1], r = perm[s][2];
        c3[r] += w * M[p * P + q];
        for (int a = 0; a < A; ++a) {
          C[a * P * P + p * P + q] += w * xi[a * P + r];
        }
      }
    }
  };

  struct d4_visitor {
    const double* M;
    const double* xi;
    double* n;
    int P;
    int A;
    LAPLACE_HD void operator()(const int* t, double v) const {
      double denom = 1.0;
      int run = 1;
      for (int idx = 1; idx < 4; ++idx) {
        if (t[idx] == t[idx - 1]) {
          ++run;
          denom *= run;
        } else {
          run = 1;
        }
      }
      const double w = 2.0 * v / denom;
      const int pairs[6][4] = {
          {t[0], t[1], t[2], t[3]}, {t[0], t[2], t[1], t[3]}, {t[0], t[3], t[1], t[2]},
          {t[1], t[2], t[0], t[3]}, {t[1], t[3], t[0], t[2]}, {t[2], t[3], t[0], t[1]},
      };
      for (int s = 0; s < 6; ++s) {
        const int p = pairs[s][0], q = pairs[s][1], r = pairs[s][2], s2 = pairs[s][3];
        const double wm = w * M[p * P + q];
        int ab = 0;
        for (int a = 0; a < A; ++a) {
          const double* xia = xi + a * P;
          for (int b = a; b < A; ++b, ++ab) {
            const double* xib = xi + b * P;
            n[ab] += wm * (xia[r] * xib[s2] + xia[s2] * xib[r]);
          }
        }
      }
    }
  };
  LAPLACE_HD int dense_size() const {
    return detail_mv_unit::sum_dense_param_size(law, std::make_index_sequence<D::n_params>{});
  }

  LAPLACE_HD int blk_size(int order) const {
    const int dx = dense_size();
    const int cap = order < 4 ? (order < 0 ? 0 : order) : 4;
    int mx = 1;
    for (int a = 1; a <= cap; ++a) {
      const int sz = sym_tensor_size(dx, a);
      if (sz > mx) mx = sz;
    }
    return mx;
  }
};

/**
 * \ingroup distrib_mv_unit
 * \brief Unit-derivative kernel for multivariate distribution `D`.
 *
 * Defaults to `mv_unit_block_kernel<D>` and is specialized for `multinomial_distrib`,
 * `dirichlet_distrib` and the Gaussian and Student t laws, in covariance and precision form.
 * Over `unstructured_pdmat<log_cholesky_bijector>` these evaluate the derivatives directly;
 * over `unit_diagonal_scaled_pdmat<R>`, and for the Student t also over the matrix logarithm,
 * `factor_analytic_pdmat` and `diagonal_pdmat` (dimension at most 32), they apply the chain
 * rule to that kernel, through `pdmat::log_cholesky_map`.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib`.
 */
template <multivariate_distrib D>
struct mv_unit_kernel : mv_unit_block_kernel<D> {
  /**
   * \brief Construct the kernel from a distribution instance.
   * \param law Distribution instance.
   */
  LAPLACE_HD explicit mv_unit_kernel(const D& law) : mv_unit_block_kernel<D>{law} {}
};

/**
 * \ingroup distrib_mv_unit
 * \brief Workspace size in `double`s required by `mv_unit_expected_info()`.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib` and `mv_unit_has_expected_info`.
 * \param law Distribution instance.
 * \return `law.state_size() + ws + max(1, dx * (dx + 1) / 2)`, where `ws` is `max(law.scratch_size(), law.info_scratch_size())` when `info_scratch_size()` is declared and `law.scratch_size()` otherwise.
 */
template <multivariate_distrib D>
  requires mv_unit_has_expected_info<D>
LAPLACE_HD int mv_unit_expected_info_scratch_size(const D& law) {
  static_assert(detail_mv_unit::count_dense_params<D>(std::make_index_sequence<D::n_params>{}) == 1,
                "mv_unit_expected_info requires exactly one dense parameter");
  static_assert(mv_param_dense(D::params[0].kind),
                "mv_unit_expected_info requires parameter 0 to be the dense parameter");
  const int dx = detail_mv_unit::sum_dense_param_size(law, std::make_index_sequence<D::n_params>{});
  const int sc = detail_mv_unit::info_workspace(law);
  const int blk = dx * (dx + 1) / 2;
  return law.state_size() + sc + (blk > 1 ? blk : 1);
}

/**
 * \ingroup distrib_mv_unit
 * \brief Assemble the full symmetric \f$P \times P\f$ expected Fisher information matrix for one unit.
 *
 * Reads the \f$(0, 0)\f$ packed lower-triangular dense block, the
 * \f$(0, \mathrm{theta\_slot})\f$ cross-blocks, and the
 * \f$(\mathrm{theta\_slot}, \mathrm{theta\_slot})\f$ entries from
 * `expected_info_dk<0>()`. Any block returning `false` is left at zero.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib` and `mv_unit_has_expected_info`.
 * \param law Distribution instance.
 * \param par Parameter vector \f$(x, \theta)\f$ of length \f$P\f$.
 * \param I Output array of length \f$P^2\f$ (full symmetric, row-major).
 * \param w Caller workspace of at least `mv_unit_expected_info_scratch_size(law)` doubles.
 */
template <multivariate_distrib D>
  requires mv_unit_has_expected_info<D>
LAPLACE_HD void mv_unit_expected_info(const D& law, const double* par, double* I, double* w) {
  static_assert(detail_mv_unit::count_dense_params<D>(std::make_index_sequence<D::n_params>{}) == 1,
                "mv_unit_expected_info requires exactly one dense parameter");
  static_assert(mv_param_dense(D::params[0].kind),
                "mv_unit_expected_info requires parameter 0 to be the dense parameter");
  const int dx = detail_mv_unit::sum_dense_param_size(law, std::make_index_sequence<D::n_params>{});
  const int q = law.theta_size();
  const int P = dx + q;
  for (int k = 0; k < P * P; ++k) I[k] = 0.0;

  const auto st = law.theta_state(par + dx, w);
  const int sc = detail_mv_unit::info_workspace(law);
  double* ws = w + law.state_size();
  double* blk = ws + sc;

  const int ab0[2] = {0, 0};
  if (law.template expected_info_dk<0>(st, 0, 0, ab0, par, nullptr, blk, ws)) {
    for (int i = 0; i < dx; ++i) {
      for (int j = 0; j <= i; ++j) {
        const double v = blk[i * (i + 1) / 2 + j];
        I[i * P + j] = I[j * P + i] = v;
      }
    }
  }

  for (int b = 0; b < q; ++b) {
    const int ab[2] = {0, b};
    if (law.template expected_info_dk<0>(st, 0, theta_slot, ab, par, nullptr, blk, ws)) {
      for (int i = 0; i < dx; ++i) {
        I[i * P + (dx + b)] = I[(dx + b) * P + i] = blk[i];
      }
    }
  }

  for (int a = 0; a < q; ++a) {
    for (int b = a; b < q; ++b) {
      const int ab[2] = {a, b};
      if (law.template expected_info_dk<0>(st, theta_slot, theta_slot, ab, par, nullptr, blk, ws)) {
        I[(dx + a) * P + (dx + b)] = I[(dx + b) * P + (dx + a)] = blk[0];
      }
    }
  }
}

/**
 * \ingroup distrib_mv_unit
 * \brief Concept for a law whose number of trials may be the sum of the counts of each unit (`size = 0`), such as `multinomial_distrib`.
 *
 * Requires a data field `size` and a member `trials(y)`, the number of trials of the unit with counts `y`.
 *
 * \tparam D Multivariate distribution type to check.
 */
template <class D>
concept mv_unit_counts_trials = requires(D d, const double* y) {
  d.size = 1.0;
  { d.trials(y) } -> std::same_as<double>;
};

/**
 * \ingroup distrib_mv_unit
 * \brief Assemble the expected Fisher information matrix of the unit with observation `y`.
 *
 * The matrix of the overload without `y`, except for a law that models `mv_unit_counts_trials` with `size = 0`:
 * the matrix is then that of the unit's own number of trials \f$N\f$, which is \f$N\f$ times the matrix of one
 * trial, and zero for \f$N = 0\f$. Given \f$N\f$ it does not depend on the counts.
 *
 * \tparam D Multivariate distribution satisfying `multivariate_distrib` and `mv_unit_has_expected_info`.
 * \param law Distribution instance.
 * \param y Observation of the unit, read only for its number of trials.
 * \param par Parameter vector \f$(x, \theta)\f$ of length \f$P\f$.
 * \param I Output array of length \f$P^2\f$ (full symmetric, row-major).
 * \param w Caller workspace of at least `mv_unit_expected_info_scratch_size(law)` doubles.
 */
template <multivariate_distrib D>
  requires mv_unit_has_expected_info<D>
LAPLACE_HD void mv_unit_expected_info(const D& law, const double* y, const double* par, double* I, double* w) {
  if constexpr (mv_unit_counts_trials<D>) {
    if (law.size == 0.0) {
      D one = law;
      one.size = 1.0;
      mv_unit_expected_info(one, par, I, w);
      const int P = detail_mv_unit::sum_dense_param_size(law, std::make_index_sequence<D::n_params>{}) + law.theta_size();
      const double n = law.trials(y);
      for (int k = 0; k < P * P; ++k) I[k] *= n;
      return;
    }
  }
  (void)y;
  mv_unit_expected_info(law, par, I, w);
}

}  // namespace laplace::distrib

#include <laplace/distrib/detail/elliptical_unit.hpp>
#include <laplace/distrib/detail/student_t_unit.hpp>
#include <laplace/distrib/detail/power_exponential_unit.hpp>

namespace laplace::distrib {

template <>
struct mv_unit_kernel<mvgaussian1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_unit<false, detail_mv_unit::gaussian_radial> {
  LAPLACE_HD explicit mv_unit_kernel(const mvgaussian1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_unit<false, detail_mv_unit::gaussian_radial>(law.dim()) {}
};

template <>
struct mv_unit_kernel<mvgaussian2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_unit<true, detail_mv_unit::gaussian_radial> {
  LAPLACE_HD explicit mv_unit_kernel(const mvgaussian2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_unit<true, detail_mv_unit::gaussian_radial>(law.dim()) {}
};

}  // namespace laplace::distrib

#include <laplace/distrib/detail/simplex_unit.hpp>
// Included here so that every use of the kernel of an elliptical law sees the same specialization.
#include <laplace/distrib/detail/scaled_elliptical_unit.hpp>
#include <laplace/distrib/detail/structured_elliptical_unit.hpp>
