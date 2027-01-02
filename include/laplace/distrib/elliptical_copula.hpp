// elliptical_copula_distrib<E, D...>: Gaussian or Student t copula with heterogeneous
// continuous univariate margins, and for the Gaussian copula also discrete ones and
// continuous ones with points of mass, chosen at runtime from the compiled list D...
//
// With normal scores z_k = Phi^-1(F_k(y_k; theta_k)), z = (z_1, ..., z_d),
// and correlation matrix R (from E = mvgaussian1_distrib<S> with S::unit_diagonal,
// or R = Q^-1 from E = mvgaussian2_distrib<S> with S::unit_diagonal_inverse):
//
//   log p(y; theta_1, ..., theta_d, eta)
//     = log N(z; 0, R) + sum_k [ log f_k(y_k; theta_k) + z_k^2 / 2 + log(2 pi) / 2 ].
//
// All P = sum_k p_k + q parameters are concatenated in a single dense parameter
// vector (theta_1, ..., theta_d, eta).
//
// Student t copula (E = mvstudent_t1_distrib<S> or mvstudent_t2_distrib<S>), nu degrees of freedom:
// with z_k = T_nu^-1(F_k(y_k; theta_k)),
//
//   log p(y; theta_1, ..., theta_d, eta, nu)
//     = log t_d(z; R, nu) + sum_k [ log f_k(y_k; theta_k) - log t_nu(z_k) ],
//
// and nu is the last parameter.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/student.hpp>
#include <laplace/pdmat/core.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>

#include <concepts>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {

namespace detail_copula {

template <class E>
struct elliptical_part;

template <pdmat::pdmat_structure S>
struct elliptical_part<mvgaussian1_distrib<S>> {
  using structure_type = S;
  static constexpr bool precision = false;
  using inner_law = mvgaussian1_distrib<detail_mv_unit::log_chol>;
  using unit = mv_unit_kernel<inner_law>;
};

template <pdmat::pdmat_structure S>
struct elliptical_part<mvgaussian2_distrib<S>> {
  using structure_type = S;
  static constexpr bool precision = true;
  using inner_law = mvgaussian2_distrib<detail_mv_unit::log_chol>;
  using unit = mv_unit_kernel<inner_law>;
};

template <pdmat::pdmat_structure S>
struct elliptical_part<mvstudent_t1_distrib<S>> {
  using structure_type = S;
  static constexpr bool precision = false;
  static constexpr bool student = true;
};

template <pdmat::pdmat_structure S>
struct elliptical_part<mvstudent_t2_distrib<S>> {
  using structure_type = S;
  static constexpr bool precision = true;
  static constexpr bool student = true;
};

// whether the copula of E is the Student t one, whose last parameter is nu
template <class E>
concept student_part = requires { requires elliptical_part<E>::student; };

// Recursive storage of the compiled univariate margin prototypes, dispatched by runtime code.
template <class... D>
struct margin_prototypes {
  template <class F>
  LAPLACE_HD void visit(int, F&&) const {}
  template <class F>
  void visit_host(int, F&&) const {}
};

template <class D, class... R>
struct margin_prototypes<D, R...> {
  D head{};
  margin_prototypes<R...> tail{};

  margin_prototypes() = default;
  LAPLACE_HD explicit margin_prototypes(const D& h, const R&... r) : head(h), tail(r...) {}

  template <class F>
  LAPLACE_HD void visit(int code, F&& f) const {
    if (code == 0) {
      f(head);
    } else {
      tail.visit(code - 1, f);
    }
  }
  // visit() for a function that runs on the host only
  template <class F>
  void visit_host(int code, F&& f) const {
    if (code == 0) {
      f(head);
    } else {
      tail.visit_host(code - 1, f);
    }
  }
};

template <class Dk>
LAPLACE_HD Dk make_law(const Dk& proto, const double* theta) {
  return distrib_with_params(proto, theta);
}

// whether distrib_start_value(prototype, sample) exists for the law of a component
template <class D>
concept margin_declares_start = requires(const D& d, const std::vector<double>& y) { d.start_value(y); } ||
                                requires(const D& d, const distrib_sample_summary& s) { d.start_value(s); };

// whether the distribution function of a law with points of mass can be read just before a point
template <class D>
concept has_left_limit = requires(const D& d) { d.log_cdf_tail(0.0, false, true); };

// a continuous law with points of mass
template <class D>
inline constexpr bool has_points = D::kind == distrib_kind::continuous && distrib_n_atoms<D>() > 0;

// The law whose distribution function is F(y^-): the score of the lower end of an event, which contains its end.
template <class D>
struct left_limit_law {
  static constexpr distrib_kind kind = D::kind;
  static constexpr int n_params = D::n_params;
  static constexpr int n_atoms = distrib_n_atoms<D>();
  D law;
  LAPLACE_HD double support_lower() const { return law.support_lower(); }
  LAPLACE_HD double support_upper() const { return law.support_upper(); }
  LAPLACE_HD double score_log_tail(double y, bool upper) const { return law.log_cdf_tail(y, upper, true); }
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> score_log_tail_dk(double y, bool upper) const {
    return law.template log_cdf_tail_dk<K>(y, upper, true);
  }
};

template <class D, bool Student>
constexpr void check_margin() {
  static_assert(D::kind == distrib_kind::continuous || !Student,
                "elliptical_copula_distrib: every margin of a Student t copula must be a continuous distribution");
  static_assert(!has_points<D> || !Student,
                "elliptical_copula_distrib: a margin of a Student t copula must have no point of mass");
  static_assert(!has_points<D> || has_left_limit<D>,
                "elliptical_copula_distrib: a continuous margin with points of mass must be an atom_mixture_distrib");
  static_assert(std::is_trivially_copyable_v<D>,
                "elliptical_copula_distrib: every margin must be trivially copyable");
  static_assert(sizeof(D) >= static_cast<std::size_t>(D::n_params) * sizeof(double),
                "elliptical_copula_distrib: every margin must store its parameters as its first doubles");
}

// What a unit says of one component: a point of a continuous law, or the event a < Y <= b, of which `end` is the finite
// side when the other is open for the law, or `end = a` and `upper_end = b` when both ends are inside the support. For a
// law with points of mass the event is a <= Y <= b.
enum class component_event : int { observed, left, right, two_ends, missing, impossible, invalid };

struct component_reading {
  component_event event;
  double end;
  double upper_end = 0.0;
};

// Reads the ends [lower, upper] of a component with law dk.
template <class Dk>
LAPLACE_HD component_reading read_component(const Dk& dk, double lower, double upper) {
  constexpr bool discrete = Dk::kind == distrib_kind::discrete;
  const int s = detail_mv_unit::censored_gaussian<false>::component_state(lower, upper);
  if (s < 0) return {component_event::invalid, 0.0};
  if (s == 2) return {component_event::missing, 0.0};
  if constexpr (has_points<Dk>) {
    const auto at_point = [&](double y) {
      for (int i = 0; i < distrib_n_atoms<Dk>(); ++i)
        if (distrib_atom_point(dk, i) == y) return true;
      return false;
    };
    if (s == 0 && !at_point(lower)) return {component_event::observed, lower};
    const double first = dk.support_lower(), last = dk.support_upper();
    if (upper < first || lower > last || (upper == first && !at_point(first)) || (lower == last && !at_point(last)))
      return {component_event::impossible, 0.0};
    if (lower <= first && upper >= last) return {component_event::missing, 0.0};
    if (lower <= first) return {component_event::left, upper};
    if (upper >= last) return {component_event::right, lower};
    return {component_event::two_ends, lower, upper};
  }
  if (s == 0 && !discrete) return {component_event::observed, lower};
  const double a = discrete ? Kokkos::ceil(lower) - 1.0 : lower;
  const double b = discrete ? Kokkos::floor(upper) : upper;
  const double first = dk.support_lower(), last = dk.support_upper();
  if (a >= b || a >= last || (discrete ? b < first : b <= first)) return {component_event::impossible, 0.0};
  const bool open_below = discrete ? a < first : a <= first;  // the law has nothing at or below a
  const bool open_above = b >= last;
  if (open_below && open_above) return {component_event::missing, 0.0};
  if (open_below) return {component_event::left, b};
  if (open_above) return {component_event::right, a};
  return {component_event::two_ends, a, b};
}

LAPLACE_HD int component_code_of(component_event e) {
  using code = detail_mv_unit::component_code;
  switch (e) {
    case component_event::observed: return code::observed;
    case component_event::left:
    case component_event::right:
    case component_event::two_ends: return code::censored;
    case component_event::missing: return code::missing;
    case component_event::impossible: return code::impossible;
    default: return code::invalid;
  }
}

inline constexpr const char* known_by_event_text =
    "components known by an interval or on one side (counts, intervals, one-sided and binary ones together)";

}  // namespace detail_copula

/**
 * \ingroup distrib_elliptical_copula
 * \brief Gaussian or Student t copula distribution with continuous univariate margins, and for the Gaussian copula
 * also discrete ones and continuous ones with points of mass, selected from `D...`.
 *
 * Models \f$Y = (Y_1, \dots, Y_d)\f$ whose normal scores \f$z_k = \Phi^{-1}(F_k(Y_k; \theta_k))\f$
 * follow a zero-mean multivariate Gaussian with correlation matrix \f$R(\eta)\f$ (covariance form
 * `mvgaussian1_distrib<S>` with `S::unit_diagonal`) or precision \f$Q(\eta) = R(\eta)^{-1}\f$
 * (precision form `mvgaussian2_distrib<S>` with `S::unit_diagonal_inverse`). All \f$P = \sum_k p_k + q\f$
 * parameters are stored in one dense vector \f$(\theta_1, \dots, \theta_d, \eta)\f$. At most three components of a
 * unit may be known by an interval or on one side (counts, intervals, one-sided and binary ones together).
 *
 * A margin may be an `atom_mixture_distrib` over a continuous law. Away from its points the component is observed, with
 * the density of the law and the score \f$\Phi^{-1}(F_k(y))\f$. At a point \f$c\f$ it is known by the interval
 * \f$\Phi^{-1}(F_k(c^-)) < Z_k \le \Phi^{-1}(F_k(c))\f$, and counts among the three; on one side only when the law has
 * nothing below, or above, the point.
 *
 * With `mvstudent_t1_distrib<S>` or `mvstudent_t2_distrib<S>` the scores are
 * \f$z_k = T_\nu^{-1}(F_k(Y_k; \theta_k))\f$ and follow a multivariate Student t with \f$\nu\f$ degrees of
 * freedom; the parameters are \f$(\theta_1, \dots, \theta_d, \eta, \nu)\f$.
 *
 * \tparam E Elliptical coupling (`mvgaussian1_distrib<S>`, `mvgaussian2_distrib<S>`, `mvstudent_t1_distrib<S>` or
 * `mvstudent_t2_distrib<S>`).
 * \tparam D Compiled list of univariate margins: continuous ones, and for the Gaussian copula also discrete ones and
 * `atom_mixture_distrib` over a continuous law.
 */
template <class E, class... D>
struct elliptical_copula_distrib {
  using elliptical_type = E;
  using structure_type = typename detail_copula::elliptical_part<E>::structure_type;
  static constexpr bool precision = detail_copula::elliptical_part<E>::precision;
  /// Whether the copula is the Student t one, with the degrees of freedom \f$\nu\f$ as last parameter.
  static constexpr bool student = detail_copula::student_part<E>;
  /// Whether a law of `D...` is discrete.
  static constexpr bool has_discrete = ((D::kind == distrib_kind::discrete) || ...);
  /// Whether a value of some law of `D...` is known by an interval of its score: a discrete law, or points of mass.
  static constexpr bool has_events = has_discrete || (detail_copula::has_points<D> || ...);

  static_assert(sizeof...(D) >= 1, "elliptical_copula_distrib: at least one margin type is required");
  static_assert((true && ... && (detail_copula::check_margin<D, student>(), true)));
  static_assert(precision || structure_type::unit_diagonal,
                "elliptical_copula_distrib: covariance form requires S::unit_diagonal");
  static_assert(!precision || pdmat::has_unit_diagonal_inverse<structure_type>,
                "elliptical_copula_distrib: precision form requires S::unit_diagonal_inverse == true");

  /// Maximum supported copula dimension.
  static constexpr int max_dim = 16;

  /// Underlying correlation or unit-diagonal-inverse precision structure.
  structure_type structure{};
  /// Margin law index in `D...` for each coordinate \f$0 \le k < d\f$.
  int margin[max_dim] = {};
  /// Compiled list of univariate margin prototypes.
  detail_copula::margin_prototypes<D...> prototypes{};

  /// Normalization regime: proper.
  static constexpr distrib_normalization normalization = distrib_normalization::proper;
  /// Distribution kind: continuous.
  static constexpr distrib_kind kind = distrib_kind::continuous;
  /// Number of parameter slots: one dense parameter vector concatenating all margin and structure parameters.
  static constexpr int n_params = 1;
  /// Parameter descriptor for the concatenated parameter vector.
  static constexpr distrib_mv_param_info params[n_params] = {
      {"parameters", distrib_mv_param_kind::vector, -distrib_infinity, distrib_infinity, infinitely_smooth}};

  /// Precomputed state holding caller workspace for the unit kernel.
  struct state_type {
    /// Workspace buffer of length `state_size()`.
    double* w;
  };

  /// Default constructor.
  elliptical_copula_distrib() = default;

  /**
   * \brief Construct from a matrix structure, margin codes, dimension, and margin prototypes.
   * \param s Matrix structure of dimension \f$d \in [2, 16]\f$.
   * \param codes Array of \p d margin indices in \f$[0, \text{sizeof...}(D))\f$.
   * \param d Copula dimension (must equal `s.dim`).
   * \param protos Prototypes for each compiled margin type in `D...`.
   * \throws std::invalid_argument on invalid dimension or out-of-range margin code.
   */
  explicit elliptical_copula_distrib(const structure_type& s, const int* codes, int d, const D&... protos)
      : structure(s), prototypes(protos...) {
    if (d != s.dim || d < 2 || d > max_dim) {
      throw std::invalid_argument("elliptical_copula_distrib: invalid dimension");
    }
    for (int k = 0; k < d; ++k) {
      if (codes[k] < 0 || codes[k] >= static_cast<int>(sizeof...(D))) {
        throw std::invalid_argument("elliptical_copula_distrib: margin code out of range");
      }
      margin[k] = codes[k];
    }
  }

  /**
   * \brief Construct from a matrix structure and an initializer list of margin codes with default prototypes.
   * \param s Matrix structure of dimension \f$d \in [2, 16]\f$.
   * \param codes Initializer list of \f$d\f$ margin indices in \f$[0, \text{sizeof...}(D))\f$.
   * \throws std::invalid_argument on invalid length, dimension, or out-of-range margin code.
   */
  explicit elliptical_copula_distrib(const structure_type& s, std::initializer_list<int> codes)
      : structure(s), prototypes() {
    const int d = static_cast<int>(codes.size());
    if (d != s.dim || d < 2 || d > max_dim) {
      throw std::invalid_argument("elliptical_copula_distrib: invalid dimension");
    }
    int k = 0;
    for (int c : codes) {
      if (c < 0 || c >= static_cast<int>(sizeof...(D))) {
        throw std::invalid_argument("elliptical_copula_distrib: margin code out of range");
      }
      margin[k] = c;
      ++k;
    }
  }

  /**
   * \brief State code of component \p j for ends `[lower, upper]` (host).
   * \param j Component index in \f$[0, d)\f$.
   * \param lower Lower end of the interval.
   * \param upper Upper end of the interval.
   * \return One of the codes of `detail_mv_unit::component_code`.
   */
  int component_state(int j, double lower, double upper) const {
    int code = detail_mv_unit::component_code::invalid;
    prototypes.visit_host(margin[j], [&](const auto& proto) {
      code = detail_copula::component_code_of(detail_copula::read_component(proto, lower, upper).event);
    });
    return code;
  }

  /**
   * \brief Refuse the records of a sample that the law does not admit (host).
   *
   * Throws `std::invalid_argument`, with the unit and the component, for a record whose size is not `dim()`, a value
   * that is not one of the component's law, a unit with more than `max_censored` (three) components at a discrete value
   * or at a point of mass, or a component missing in every unit.
   *
   * \param n Number of units.
   * \param size Doubles of a record.
   * \param record The records, \f$n \times \mathrm{size}\f$ by rows.
   * \param unit Number of each record's unit, for the messages, or `nullptr` for the row itself.
   */
  void check_records(int n, int size, const double* record, const int* unit) const
    requires(has_events)
  {
    detail_mv_unit::check_unit_records("elliptical_copula_distrib", false, dim(), n, size, record, unit,
                                       detail_copula::known_by_event_text,
                                       [this](int j, double lower, double upper) {
                                         return component_state(j, lower, upper);
                                       });
  }

  /// Observation dimension \f$d\f$.
  LAPLACE_HD int dim() const { return structure.dim; }
  /// Number of \f$y\f$ coordinates for derivatives in \f$y\f$ (`dim()`).
  LAPLACE_HD int y_coord_size() const { return structure.dim; }

  /// Number of parameters of margin \p k.
  LAPLACE_HD int margin_param_count(int k) const {
    int p = 0;
    prototypes.visit(margin[k], [&](const auto& proto) {
      using Dk = std::remove_cvref_t<decltype(proto)>;
      p = Dk::n_params;
    });
    return p;
  }

  /// Starting offset of margin \p k's parameters in the concatenated parameter vector.
  LAPLACE_HD int margin_param_offset(int k) const {
    int off = 0;
    for (int i = 0; i < k; ++i) off += margin_param_count(i);
    return off;
  }

  /// Total number of scalar parameters: \f$P = \sum_k p_k + q\f$, plus 1 for a Student t copula.
  LAPLACE_HD int param_size(int j) const {
    (void)j;
    return margin_param_offset(structure.dim) + structure.n_params() + (student ? 1 : 0);
  }

  /// Offset of parameter slot \p j (always 0).
  LAPLACE_HD int param_offset(int j) const { return (void)j, 0; }
  /// Number of indexed parameters (0: all parameters live in the single dense vector).
  LAPLACE_HD int theta_size() const { return 0; }

  /// Workspace doubles backing `state_type`.
  LAPLACE_HD int state_size() const { return mv_unit_kernel<elliptical_copula_distrib>(*this).scratch_size(2, 0); }

  /// Workspace doubles required by `logpdf_dk` and `logpdf_dy_dk` (\f$P^2\f$).
  LAPLACE_HD int scratch_size() const {
    const int P = param_size(0);
    return P * P;
  }

  /// Build a `state_type` pointing into caller workspace `w`.
  LAPLACE_HD state_type theta_state(const double* theta, double* w) const {
    (void)theta;
    return state_type{w};
  }

  /**
   * \brief Evaluate the copula log-density at observation `y` and parameters `par`.
   *
   * With a discrete component, or one at a point of mass, it is the logarithm of the density of the other components
   * times the probability of these given them.
   */
  LAPLACE_HD double logpdf(const state_type& st, const double* y, const double* par) const {
    const mv_unit_kernel<elliptical_copula_distrib> kern(*this);
    const auto u = kern.prepare(y, par, 0, 0, st.w);
    return kern.value(u);
  }

  /**
   * \brief Evaluate derivatives of the log-density with respect to the dense parameter vector (order `A` in `{0, 1, 2}`).
   *
   * Returns `false` for `K >= 1` (there are no indexed parameters). For `A = 2`, writes the Hessian
   * packed by rows of the lower triangle (`entry (i, j)` at `i(i+1)/2 + j`).
   */
  template <int K, int... A>
  LAPLACE_HD bool logpdf_dk(const state_type& st, const double* y, const double* par, const int* idx, double* out,
                            double* w) const {
    constexpr int ord = detail_mv::dense_order<A...>();
    static_assert(K >= 0 && ord >= 0 && ord <= 2, "elliptical_copula_distrib::logpdf_dk supports A in {0, 1, 2}");
    (void)idx;
    if constexpr (K >= 1) {
      (void)st;
      (void)y;
      (void)par;
      (void)out;
      (void)w;
      return false;
    } else {
      const mv_unit_kernel<elliptical_copula_distrib> kern(*this);
      if constexpr (ord == 0) {
        (void)w;
        const auto u = kern.prepare(y, par, 0, 0, st.w);
        out[0] = kern.value(u);
        return true;
      } else if constexpr (ord == 1) {
        (void)w;
        const auto u = kern.prepare(y, par, 1, 0, st.w);
        kern.d1(u, out);
        return true;
      } else {
        const auto u = kern.prepare(y, par, 2, 0, st.w);
        kern.d2(u, w);
        const int P = param_size(0);
        for (int i = 0; i < P; ++i) {
          for (int j = 0; j <= i; ++j) {
            out[pdmat::packed_index(i, j)] = w[i * P + j];
          }
        }
        return true;
      }
    }
  }

  /**
   * \brief Evaluate derivatives of the log-density with respect to \f$y\f$ (`J = 0` or `J = 1, A = 0`).
   *
   * Returns `false` for `K >= 1`, and `false` also for `J = 1` when `has_events` holds. For `J = 1, K = 0, A = 0`, computes
   * \f$\partial_{y_k} \ell = \partial_{y_k} \log f_k + (z_k - (R^{-1} z)_k) \frac{\partial z_k}{\partial y_k}\f$
   * for the Gaussian copula; for the Student t one the factor of \f$\partial z_k / \partial y_k\f$ is the derivative in
   * \f$z_k\f$ of \f$\log t_d(z; R, \nu) - \log t_\nu(z_k)\f$.
   */
  template <int J, int K, int... A>
  LAPLACE_HD bool logpdf_dy_dk(const state_type& st, const double* y, const double* par, const int* idx, double* out,
                               double* w) const {
    constexpr int ord = detail_mv::dense_order<A...>();
    if constexpr (K >= 1) {
      (void)st;
      (void)y;
      (void)par;
      (void)idx;
      (void)out;
      (void)w;
      return false;
    } else if constexpr (J == 0) {
      return logpdf_dk<0, A...>(st, y, par, idx, out, w);
    } else {
      static_assert(J == 1 && ord == 0,
                    "elliptical_copula_distrib::logpdf_dy_dk supports J = 0 or (J = 1, A = 0)");
      if constexpr (has_events) {
        (void)st;
        (void)y;
        (void)par;
        (void)idx;
        (void)out;
        (void)w;
        return false;
      } else {
        (void)idx;
        (void)w;
        const mv_unit_kernel<elliptical_copula_distrib> kern(*this);
        const auto u = kern.prepare(y, par, 1, 0, st.w);
        const int d = structure.dim;
        if (!u.valid) {
          const double nan = math::detail::quiet_nan();
          for (int k = 0; k < d; ++k) out[k] = nan;
          return true;
        }
        int off = 0;
        for (int k = 0; k < d; ++k) {
          const double yk = y[k];
          double slope;  // (d l / d z_k) dz_k / dy_k
          if constexpr (student) {
            slope = kern.score_slope(u, k);
          } else {
            const double zk = u.z[k];
            const double dz_dy = math::exp(u.fk[k] + 0.5 * zk * zk + detail_normal_score::half_log_2pi);
            slope = (zk - u.l1[k]) * dz_dy;
          }
          prototypes.visit(margin[k], [&](const auto& proto) {
            using Dk = std::remove_cvref_t<decltype(proto)>;
            const Dk dk = detail_copula::make_law(proto, par + off);
            out[k] = detail_normal_score::eval_logpdf_dy_dk<1, 0>(dk, yk)[0] + slope;
            off += Dk::n_params;
          });
        }
        return true;
      }
    }
  }

  /**
   * \brief Starting parameters from a sample: each component's law from its own column, and correlations 0.
   *
   * \f$\theta_k\f$ is distrib_start_value() of the law of component \f$k\f$ on the sample
   * \f$y_{0k}, \dots, y_{n-1,k}\f$, and \f$\eta\f$ is `structure.params_from_matrix()` of the identity matrix.
   * The correlation of the sample is not read: explanatory variables shared by the components change it, even
   * in sign. A NaN is a missing component and is left out of its column. The degrees of freedom of a Student t copula
   * start at 5. Host-only.
   *
   * \param y Sample of `n` units, `dim()` values per unit, unit after unit.
   * \param n Number of units.
   * \param par Output parameter vector of length `param_size(0)`.
   * \throws std::invalid_argument when the law of a component declares no start; the message names the
   * component and the position of its law in `D...`. Also when missing values leave a component without observed
   * values, or with a single one and a law of more than one parameter, whose spread it does not tell.
   * \see distrib_start_value(), \ref distrib_start
   */
  void start_value(const double* y, int n, double* par) const {
    const int d = structure.dim;
    std::vector<double> column;
    for (int k = 0; k < d; ++k) {
      column.clear();
      for (int i = 0; i < n; ++i)
        if (const double v = y[static_cast<std::size_t>(i) * d + k]; v == v) column.push_back(v);
      prototypes.visit_host(margin[k], [&](const auto& proto) {
        using Dk = std::remove_cvref_t<decltype(proto)>;
        if constexpr (detail_copula::margin_declares_start<Dk>) {
          const int seen = static_cast<int>(column.size());
          if (seen < n && seen < (Dk::n_params > 1 ? 2 : 1))
            throw std::invalid_argument("elliptical_copula_distrib: component " + std::to_string(k) +
                                        " is observed in " + std::to_string(seen) +
                                        " units, too few for the start of its law; give x0");
          for (double v : distrib_param_values(distrib_start_value(proto, column))) *par++ = v;
        } else {
          throw std::invalid_argument("elliptical_copula_distrib: component " + std::to_string(k) + " has law " +
                                      std::to_string(margin[k]) + " of the list, which declares no start; give x0");
        }
      });
    }
    std::vector<double> identity(static_cast<std::size_t>(pdmat::packed_size(d)), 0.0);
    for (int k = 0; k < d; ++k) identity[pdmat::packed_index(k, k)] = 1.0;
    structure.params_from_matrix(identity.data(), par);
    if constexpr (student) par[structure.n_params()] = 5.0;
  }

  /// Number of workspace doubles required by `rng()`.
  LAPLACE_HD int rng_scratch_size() const {
    const pdmat::log_cholesky_map<structure_type> map{structure};
    return map.table_size(0) + map.scratch_size(0) + structure.dim;
  }

  /**
   * \brief Draw one observation `y` from the copula at `par` using `counter_uniform_source{seed, unit}`.
   * \param par Concatenated parameter vector of length `param_size(0)`.
   * \param seed Global random seed.
   * \param unit Observation index.
   * \param y Output observation array of length `dim()`.
   * \param w Caller scratch buffer of at least `rng_scratch_size()` doubles.
   */
  LAPLACE_HD void rng(const double* par, std::uint64_t seed, std::uint64_t unit, double* y, double* w) const {
    const int d = structure.dim;
    const pdmat::log_cholesky_map<structure_type> map{structure};
    const int eta_off = margin_param_offset(d);
    double* L = w;
    double* z = L + map.table_size(0);
    double* ws = z + d;

    map.fill(par + eta_off, 0, L, ws);
    for (int i = 0; i < d; ++i) {
      const int diag = pdmat::packed_index(i, i);
      L[diag] = math::exp(L[diag]);
    }

    counter_uniform_source src{seed, unit};
    for (int k = 0; k < d; ++k) z[k] = standard_normal_by_inversion(src);
    for (int i = d - 1; i >= 0; --i) {
      if constexpr (precision) {
        double t = z[i];
        for (int k = i + 1; k < d; ++k) t -= L[pdmat::packed_index(k, i)] * z[k];
        z[i] = t / L[pdmat::packed_index(i, i)];
      } else {
        double t = 0.0;
        for (int k = 0; k <= i; ++k) t += L[pdmat::packed_index(i, k)] * z[k];
        z[i] = t;
      }
    }
    if constexpr (student) {
      const double nu = par[eta_off + structure.n_params()];
      const double sw = Kokkos::sqrt(2.0 * standard_gamma_by_inversion(0.5 * nu, src) / nu);
      for (int k = 0; k < d; ++k) z[k] /= sw;
    }
    const auto log_cdf = [&](double t) {  // of a score, at t <= 0
      if constexpr (student) {
        return math::log_student_cdf(t, par[eta_off + structure.n_params()]);
      } else {
        return math::log_Phi(t);
      }
    };

    int off = 0;
    for (int k = 0; k < d; ++k) {
      const double zk = z[k];
      prototypes.visit(margin[k], [&](const auto& proto) {
        using Dk = std::remove_cvref_t<decltype(proto)>;
        const Dk dk = detail_copula::make_law(proto, par + off);
        if constexpr (detail_copula::has_points<Dk>) {  // the member that gives a point exactly
          y[k] = distrib_quantile(dk, zk <= 0.0 ? math::exp(log_cdf(zk)) : -Kokkos::expm1(log_cdf(-zk)));
        } else {
          y[k] = (zk <= 0.0) ? distrib_quantile_from_log(dk, log_cdf(zk))
                             : distrib_quantile_from_log_upper(dk, log_cdf(-zk));
        }
        off += Dk::n_params;
      });
    }
  }
};

namespace detail_mv_unit {

template <class E, class... D>
  requires(!detail_copula::student_part<E>)
struct censored_component<elliptical_copula_distrib<E, D...>> {
  static constexpr bool available = true;
  static constexpr const char* counted = detail_copula::known_by_event_text;
  static int state(const elliptical_copula_distrib<E, D...>& law, int j, double lower, double upper) {
    return law.component_state(j, lower, upper);
  }
};

}  // namespace detail_mv_unit

}  // namespace laplace::distrib

#include <laplace/distrib/detail/elliptical_copula_unit.hpp>
#include <laplace/distrib/detail/student_copula_unit.hpp>
