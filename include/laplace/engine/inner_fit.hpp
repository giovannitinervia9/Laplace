#pragma once

// The inner fit of a model (laplace::engine; plan, sections 7.9 and 7.12): the
// objective that the library's optimizers minimize,
//
//   f(x) = -sum_i w_i l_i(x) + sum_t sum_r pen_t(x[C_tr]; theta_t),
//
// the row kernels (row_kernels.hpp) for the first term and the penalty terms
// (penalty_term.hpp) for the second: penalty t applied to each of its
// replicates, the gathered coordinate lists C_tr, at its hyperparameters
// theta_t, whose free ones are read from the vector of natural hyperparameter
// values that the objective holds (set_hyperparameters).
//
// row_model_objective is a curvature_objective (optimizers/objective.hpp)
// whose curvature is dense (dense_curvature_matrix) or sparse
// (sparse_curvature_matrix, in the pattern of the information of
// row_model.hpp, an arrowhead with one grouping, joined with the pairs of
// coordinates of every replicate). The curvature is
// the observed information, the expected one, or the observed one replaced by
// the expected one when it is not positive definite (observed_else_expected;
// an expected information with a non-finite entry is never written, H then
// keeps the observed one and the optimizer's rule for a matrix without a
// factor applies: the eigenvalue correction of a dense H, the scaled shift of
// a sparse one, its decrement certified through the floor). In a search of
// fit_inner() with a Newton optimizer, observed_else_expected keeps the
// observed information once expected_fallbacks reaches
// inner_expected_information_limit, and a search that converges where the
// observed information has no factor continues from there with the shifted
// observed information. The penalties add their
// Hessian in beta to every one of them; every penalty of this objective is at
// least C2 in beta (beta_regularity() >= 2), and a penalty below goes to
// row_model_composite_objective.
//
// Held coordinates keep their value: their gradient is zero and their row
// and column of H are those of the identity.
//
// The objective keeps its last assembly: a call at the point of the previous
// one that needs no more than it computed runs no kernel (plan, 7.9 point 6).
// It counts the kernels it runs and the time spent in them.

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/optimizers/dense_curvature_solver.hpp>
#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/objective.hpp>
#include <laplace/optimizers/proximal_newton.hpp>
#include <laplace/optimizers/sparse_curvature_solver.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_inner_objective
 * \brief Selects the curvature matrix provided by row_model_objective.
 *
 * `observed` supplies the observed Hessian; `expected` supplies the expected Fisher information
 * \f$\sum_i w_i J_i^\top I(\theta_i) J_i\f$ plus penalties; `observed_else_expected` tries the
 * observed Hessian and replaces it with the expected information when factorization is not
 * `positive_definite`.
 * A censored distrib (distrib::distrib_is_censored()) and a multivariate one that declares none
 * (distrib::mv_unit_has_expected_info) have no expected information: `expected` is refused for them, and
 * `observed_else_expected` keeps the observed Hessian where that one has no factor.
 *
 * \see row_model_objective, \ref engine
 */
enum class row_curvature : int { observed = 0, expected = 1, observed_else_expected = 2 };

/**
 * \ingroup engine_inner_fit
 * \brief Steps with the expected information in place of an observed one without a factor before fit_inner() keeps the observed one.
 *
 * The number of steps with the expected information in place of an observed one without a factor after which
 * a search of fit_inner() keeps the observed one, shifted by the optimizer. A search that only crosses a
 * region where H is indefinite leaves it in fewer steps, while one that needs more creeps.
 *
 * \see row_model_objective, fit_inner(), \ref engine
 */
inline constexpr int inner_expected_information_limit = 20;

/**
 * \ingroup engine_inner_objective
 * \brief Counts of row-kernel calls, elapsed assembly time, fallbacks, and cache hits on a row_model_objective.
 *
 * `calls` is indexed by `static_cast<int>(row_quantity)`: `[0]` value, `[1]` gradient,
 * `[2]` observed information, `[3]` expected information, and `[4]` complete-data information. `seconds` accumulates wall-clock
 * assembly time including host-device transfers.
 *
 * \see row_model_objective, inner_fit_report, \ref engine
 */
struct row_kernel_counts {
  long calls[5] = {0, 0, 0, 0, 0};
  double seconds = 0.0;
  long expected_fallbacks = 0;  ///< observed_else_expected: times the observed information had no factor and the expected one was assembled
  long expected_not_finite = 0;  ///< of those, times the expected information was not finite and the observed one was kept
  long expected_unavailable = 0;  ///< observed_else_expected: times the observed information had no factor in a model whose response comes through a node or whose recursion is a regime2 or regime chain or that has a latent class per group, or whose distrib has no expected information (row_curvature), and the observed one was kept
  long complete_data_fallbacks = 0;  ///< of the expected_unavailable ones in a model with a latent class per group, times the complete-data information had a positive definite factor and replaced the observed one
  long observed_kept = 0;  ///< observed_else_expected in fit_inner(): times the observed information had no factor and was kept, because the search had left the expected one (inner_expected_information_limit)
  long reused = 0;              ///< calls answered from the last assembly
  row_accumulator_route accumulator_route_used = row_accumulator_route::stack;  ///< where the last launch kept a block's sums

  /// \brief Adds the counts and the seconds of `other`; the route becomes that of `other`.
  row_kernel_counts& operator+=(const row_kernel_counts& other) {
    for (int k = 0; k < 5; ++k) calls[k] += other.calls[k];
    seconds += other.seconds;
    expected_fallbacks += other.expected_fallbacks;
    expected_not_finite += other.expected_not_finite;
    expected_unavailable += other.expected_unavailable;
    complete_data_fallbacks += other.complete_data_fallbacks;
    observed_kept += other.observed_kept;
    reused += other.reused;
    accumulator_route_used = other.accumulator_route_used;
    return *this;
  }
};

/**
 * \ingroup engine_inner_objective
 * \brief The penalty terms of a model with their current hyperparameters, evaluated on the host.
 *
 * Holds one evaluator per term, keeps it at the natural hyperparameters \f$\theta_t\f$ (the fixed
 * values and the free ones read from the vector given to set_hyperparameters()), and sums the
 * value, the gradient and the Hessian in \f$\beta\f$ of every replicate.
 *
 * \see penalty_term, row_model_objective, \ref engine
 */
class penalty_set {
 public:
  /**
   * \ingroup engine_inner_objective
   * \brief Constructs an empty penalty set with no terms or hyperparameters.
   */
  penalty_set() = default;
  /**
   * \ingroup engine_inner_objective
   * \brief Takes the terms and the natural values of the outer hyperparameters they read.
   * \param terms The penalty terms.
   * \param hyperparameters One natural value per outer hyperparameter (at least one more than the largest source).
   * \param n Number of model coordinates, for the checks.
   */
  penalty_set(std::vector<penalty_term> terms, std::vector<double> hyperparameters, int n)
      : terms_(std::move(terms)), hyper_(std::move(hyperparameters)) {
    for (const auto& t : terms_) {
      if (!t.penalty) throw std::invalid_argument("penalty_set: a term without a penalty");
      const int d = t.penalty->dim();
      for (const auto& r : t.replicates) {
        if (static_cast<int>(r.size()) != d) throw std::invalid_argument("penalty_set: a replicate of the wrong length");
        std::vector<int> s = r;
        std::sort(s.begin(), s.end());
        if (std::adjacent_find(s.begin(), s.end()) != s.end())
          throw std::invalid_argument("penalty_set: a replicate reads a coordinate twice");
        for (int c : r)
          if (c < 0 || c >= n) throw std::invalid_argument("penalty_set: a replicate outside [0, n)");
      }
      for (int j : t.theta_source)
        if (j >= static_cast<int>(hyper_.size()))
          throw std::invalid_argument("penalty_set: a hyperparameter source without a value");
      eval_.push_back(t.penalty->clone());
      theta_.emplace_back(t.theta_value);
    }
    refresh();
  }
  penalty_set(const penalty_set& o) : terms_(o.terms_), hyper_(o.hyper_), theta_(o.theta_) {
    for (const auto& e : o.eval_) eval_.push_back(e->clone());
  }
  penalty_set& operator=(const penalty_set& o) {
    if (this != &o) {
      penalty_set c(o);
      std::swap(terms_, c.terms_), std::swap(hyper_, c.hyper_), std::swap(theta_, c.theta_), std::swap(eval_, c.eval_);
    }
    return *this;
  }
  penalty_set(penalty_set&&) = default;
  penalty_set& operator=(penalty_set&&) = default;

  /**
   * \ingroup engine_inner_objective
   * \brief Returns the penalty terms held by this set.
   * \return Const reference to the vector of `penalty_term`.
   */
  const std::vector<penalty_term>& terms() const { return terms_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the natural values of the outer hyperparameters.
   * \return Const reference to the hyperparameter vector.
   */
  const std::vector<double>& hyperparameters() const { return hyper_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the current natural hyperparameters of term `t`.
   * \param t Term index in \f$[0,\f$ `terms().size()`\f$)\f$.
   * \return Const reference to term `t`'s natural hyperparameter vector.
   */
  const std::vector<double>& theta(int t) const { return theta_[t]; }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the host evaluator of term `t` at its current hyperparameters.
   * \param t Term index in \f$[0,\f$ `terms().size()`\f$)\f$.
   * \return Reference to the term's `penalty_evaluator`.
   */
  penalty_evaluator& evaluator(int t) const { return *eval_[t]; }
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the natural values of the outer hyperparameters and recomputes the states.
   * \param h One value per outer hyperparameter.
   */
  void set_hyperparameters(const std::vector<double>& h) {
    if (h.size() != hyper_.size()) throw std::invalid_argument("penalty_set: one value per outer hyperparameter");
    hyper_ = h;
    refresh();
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Sums the penalty values over all terms and replicates at `x`.
   * \tparam X Callable supporting `x(j)` for coordinate index `j`.
   * \param x Model coordinate vector.
   * \return \f$\sum_t \sum_r \mathrm{pen}_t(x_{C_{tr}}; \theta_t)\f$.
   */
  template <class X>
  double value(const X& x) const {
    double v = 0.0;
    std::vector<double> b;
    for (std::size_t t = 0; t < terms_.size(); ++t)
      for (const auto& r : terms_[t].replicates) {
        gather(x, static_cast<int>(t), r, b);
        v += eval_[t]->value(b.data());
      }
    return v;
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Accumulates the gradient in \f$x\f$ of all penalty terms into `g`.
   * \tparam X Callable supporting `x(j)` for coordinate index `j`.
   * \tparam G Callable `g(j, v)` adding `v` to coordinate `j` of the gradient.
   * \param x Model coordinate vector.
   * \param g Gradient accumulator callback.
   */
  template <class X, class G>
  void add_gradient(const X& x, G&& g) const {
    std::vector<double> b, d;
    for (std::size_t t = 0; t < terms_.size(); ++t) {
      auto& e = *eval_[t];
      d.resize(e.tensor_size(1));
      for (const auto& r : terms_[t].replicates) {
        gather(x, static_cast<int>(t), r, b);
        if (!e.derivative(1, 0, nullptr, b.data(), d.data())) continue;
        for_each_penalty_entry(e, 1, d.data(), [&](const int* c, double v) { g(r[c[0]], v); });
      }
    }
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Invokes `h(row, column, value)` for every nonzero Hessian entry of the penalties, visiting both triangles.
   * \tparam X Callable supporting `x(j)` for coordinate index `j`.
   * \tparam H Callable `h(row, column, value)` receiving model coordinates and Hessian entry.
   * \param x Model coordinate vector.
   * \param h Hessian entry callback.
   */
  template <class X, class H>
  void for_each_hessian_entry(const X& x, H&& h) const {
    std::vector<double> b, d;
    for (std::size_t t = 0; t < terms_.size(); ++t) {
      auto& e = *eval_[t];
      d.resize(e.tensor_size(2));
      for (const auto& r : terms_[t].replicates) {
        gather(x, static_cast<int>(t), r, b);
        if (!e.derivative(2, 0, nullptr, b.data(), d.data())) continue;
        for_each_penalty_entry(e, 2, d.data(), [&](const int* c, double v) { h(r[c[0]], r[c[1]], v); });
      }
    }
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Gathers the coordinates `r` from `x` into `b`.
   * \tparam X Callable supporting `x(j)` for coordinate index `j`.
   * \param x Model coordinate vector.
   * \param r Replicate coordinate list.
   * \param b Output buffer resized to `r.size()`.
   */
  template <class X>
  static void gather(const X& x, const std::vector<int>& r, std::vector<double>& b) {
    b.resize(r.size());
    for (std::size_t k = 0; k < r.size(); ++k) b[k] = x(r[k]);
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Gathers the coordinates of a replicate of term `t` and tells its evaluator which replicate it is.
   * \tparam X Callable supporting `x(j)` for coordinate index `j`.
   * \param x Model coordinate vector.
   * \param t Term index in \f$[0,\f$ `terms().size()`\f$)\f$.
   * \param r An element of `terms()[t].replicates` (the element itself, not a copy of it).
   * \param b Output buffer resized to `r.size()`.
   * \see penalty_evaluator::set_replicate()
   */
  template <class X>
  void gather(const X& x, int t, const std::vector<int>& r, std::vector<double>& b) const {
    gather(x, r, b);
    eval_[t]->set_replicate(static_cast<int>(&r - terms_[t].replicates.data()));
  }

 private:
  std::vector<penalty_term> terms_;
  std::vector<double> hyper_;
  std::vector<std::vector<double>> theta_;
  std::vector<std::unique_ptr<penalty_evaluator>> eval_;

  void refresh() {
    for (std::size_t t = 0; t < terms_.size(); ++t) {
      const auto& s = terms_[t].theta_source;
      for (std::size_t j = 0; j < s.size(); ++j)
        if (s[j] >= 0) theta_[t][j] = hyper_[s[j]];
      eval_[t]->set_theta(theta_[t].data());
    }
  }
};

/**
 * \ingroup engine_inner_fit
 * \brief Thrown by row_model_start_value() and row_model_start_values() when a valid model has no start from its data.
 *
 * A parameter fed by a formula, for example. A caller that has an `x0` of its own can go on without those starts; the
 * errors of a wrong model are other exceptions.
 */
struct row_model_start_refused : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

namespace detail_inner_start {

// The model an inner objective fits, for the overloads of fit_inner() without x0 (a friend of the objective).
struct model_access;

// The distrib's parameters theta^(0) from the sample: its own start_value through distrib_start_value(), on
// the units' responses and data fields, read back with distrib_param_values().
// Whether D declares a start_value member in any of its three forms (a law without one, such as
// finite_mixture_distrib, has no start from the data).
template <class D>
concept distrib_declares_start =
    requires(const D d, const distrib::distrib_sample_summary s) { d.start_value(s); } ||
    requires(const D d, const std::vector<double> v) { d.start_value(v); } ||
    requires(const D d, const std::vector<double> v) { d.start_value(v, v); };

template <class D>
std::vector<double> distrib_start(const row_model& m, const std::vector<double>& y, const std::vector<double>& data) {
  if constexpr (!distrib_declares_start<D>) {
    (void)m, (void)y, (void)data;
    throw row_model_start_refused("row_model_start_value: the model's distrib declares no start; give x0");
  } else {
  const D d = distrib::distrib_start_value(detail_rows::model_instance<D>(m), y, data);
  const auto a = distrib::distrib_param_values(d);
  return std::vector<double>(a.begin(), a.end());
  }
}

template <class D>
concept mv_declares_start_theta =
    requires(const D d, const distrib::distrib_mv_sample_summary& s, double* t) { d.start_value(s, t); };

template <class D>
concept mv_declares_start_dense =
    requires(const D d, const distrib::distrib_mv_sample_summary& s, double* t) { d.start_value(s, t, t); };

// a law without a start from the summary that gives all its parameters from the sample itself, as the copula does for
// its components (mvpowerexp1 and mvpowerexp2 declare both starts, and only their theta comes from the sample)
template <class D>
concept mv_declares_start_sample = !mv_declares_start_dense<D> && !mv_declares_start_theta<D> &&
                                   requires(const D d, const double* y, double* t) { d.start_value(y, 1, t); };

template <distrib::multivariate_distrib D>
std::vector<double> distrib_start(const row_model& m, const std::vector<double>& y, const std::vector<double>& data) {
  if constexpr (!mv_declares_start_dense<D> && !mv_declares_start_theta<D> && !mv_declares_start_sample<D>) {
    (void)m, (void)y, (void)data;
    throw row_model_start_refused("row_model_start_value: the model's distrib declares no start; give x0");
  } else {
    const D law = detail_rows::model_instance<D>(m);
    const int n = static_cast<int>(y.size());
    const int d = law.dim();
    const int Q = m.view.unit_record_size - 1;
    std::vector<double> sample(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
    bool missing = false;
    for (int i = 0; i < n; ++i) {
      const double* const rest = data.data() + static_cast<std::size_t>(i) * Q;
      for (int j = 0; j < d; ++j) {
        double v = j == 0 ? y[i] : rest[j - 1];
        // a censored component is read as the middle of its interval, or as the finite end
        if constexpr (distrib::distrib_is_censored<D>()) {
          const double upper = rest[d - 1 + j];
          if (!std::isfinite(v)) v = std::isfinite(upper) ? upper : std::numeric_limits<double>::quiet_NaN();
          else if (std::isfinite(upper)) v += 0.5 * (upper - v);
        }
        missing = missing || std::isnan(v);
        sample[static_cast<std::size_t>(i) * d + j] = v;
      }
    }
    // For the start only, a missing component is read as the mean of the observed ones, and the deviations of these are
    // enlarged so that the variance of the coordinate stays that of its observed values. A law that reads the sample
    // itself finds the NaN there.
    if (missing && !mv_declares_start_sample<D>)
      for (int j = 0; j < d; ++j) {
        double sum = 0.0;
        int count = 0;
        for (int i = 0; i < n; ++i) {
          const double v = sample[static_cast<std::size_t>(i) * d + j];
          if (!std::isnan(v)) sum += v, ++count;
        }
        for (int i = 0; i < n; ++i) {
          double& v = sample[static_cast<std::size_t>(i) * d + j];
          const double mean = count > 0 ? sum / count : 0.0;
          v = std::isnan(v) ? mean : count == n ? v : mean + (v - mean) * std::sqrt(static_cast<double>(n) / count);
        }
      }
    const auto s = distrib::summarize_mv_sample(sample.data(), n, d);
    const int P = detail_rows::checked_unit_kernel(law).param_size();
    const int T = law.theta_size();
    const int D_size = P - T;
    std::vector<double> out(static_cast<std::size_t>(P), 0.0);
    double* const dense = out.data();
    double* const theta = out.data() + D_size;
    if constexpr (mv_declares_start_dense<D>) {
      law.start_value(s, theta, dense);
    } else if constexpr (mv_declares_start_sample<D>) {
      law.start_value(sample.data(), n, dense);
    } else {
      if (D_size != d)
        throw std::invalid_argument(
            "row_model_start_value: the multivariate distrib's dense parameter size differs from dim(); give x0");
      for (int j = 0; j < d; ++j) dense[j] = s.mean[j];
      law.start_value(s, theta);
    }
    return out;
  }
}

[[noreturn]] inline void refuse(const std::string& what) {
  throw row_model_start_refused("row_model_start_value: " + what + "; give x0");
}

inline void model_intercepts(const row_model& m, std::vector<int>& intercept, std::vector<double>& offset_mean) {
  const auto& V = m.view;
  const int n = V.n, R = V.R;
  const auto dv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V.design_value);
  const auto ds = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V.design_slot);
  const auto ep = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V.entry_predictor);
  intercept.assign(R, -1);
  for (int e = 0; e < V.width; ++e) {
    const int r = ep(e), c = ds(0, e);
    if (intercept[r] >= 0 || c < 0 || c >= V.n_global) continue;
    bool one = true;
    for (int i = 0; one && i < n; ++i) one = ds(i, e) == c && dv(i, e) == 1.0;
    if (one) intercept[r] = c;
  }
  offset_mean.assign(R, 0.0);
  if (V.has_offset) {
    const auto off = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V.offset);
    for (int r = 0; r < R; ++r) {
      for (int i = 0; i < n; ++i) offset_mean[r] += off(i, r);
      offset_mean[r] /= n;
    }
  }
}

// Place value k at a: on the intercept of its predictor, through the links of a chain of link nodes.
inline void place_model_value(const row_model_view& V, const std::vector<int>& intercept,
                              const std::vector<double>& offset_mean, std::vector<double>& x, int k, double a) {
  const int R = V.R;
  if (k < R) {
    if (intercept[k] >= 0 && std::isfinite(a)) x[intercept[k]] = a - offset_mean[k];
    return;
  }
  const auto& nd = V.node(k - R);
  if (nd.kind == pointwise_node_kind::smooth_of_value) {
    // Set the constant smooth s = a: every B-spline coefficient is a (partition of unity),
    // or the Legendre coefficient of degree 0 is a * sqrt(upper - lower) and the rest are 0.
    if (!std::isfinite(a)) return;
    const smooth_of_value_block& sb = V.host_smooths ? V.host_smooths->block[V.host_smooths->of_node[k - R]] : V.smooth;
    const int J = smooth_of_value_node_type::dimension(sb);
    for (int j = 0; j < J; ++j)
      x[sb.coefficient_first + j] = sb.basis == smooth_basis_kind::bspline ? a
                                    : j == 0 ? a * std::sqrt(sb.legendre.upper - sb.legendre.lower) : 0.0;
    return;
  }
  if (!declare_node(nd).has_inverse)
    refuse("a node's input is the output of nonlinear node " + std::to_string(k - R) + ", which has no inverse");
  place_model_value(V, intercept, offset_mean, x, nd.input[0], node_inverse(nd, a));
}

template <class List>
std::vector<double> natural_start(const row_model& m) {
  check_row_model_distrib<List>(m);
  const auto& V = m.view;
  const int n = V.n, N = m.n_coordinates(), R = V.R, Q = V.unit_record_size - 1;
  if (n < 1) refuse("the model has no units");
  if (V.has_response) refuse("a model whose response comes through a node has no start from the data in this version");
  const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V.unit_record);
  std::vector<double> y(n), data(static_cast<std::size_t>(n) * Q);
  for (int i = 0; i < n; ++i) {
    y[i] = rec(i, 0);
    for (int j = 0; j < Q; ++j) data[static_cast<std::size_t>(i) * Q + j] = rec(i, 1 + j);
  }
  std::vector<double> theta;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (theta = detail_inner_start::distrib_start<Ds>(m, y, data), true) : false), ...);
  }(List{});

  // the intercept of each predictor and the mean of its offset
  std::vector<int> intercept;
  std::vector<double> offset_mean;
  detail_inner_start::model_intercepts(m, intercept, offset_mean);

  std::vector<double> x(N, 0.0);
  for (int p = 0; p < V.P; ++p) {
    const int k = V.parameter_value(p);
    if (k < R || declare_node(V.node(k - R)).has_inverse || V.node(k - R).kind == pointwise_node_kind::smooth_of_value) {
      detail_inner_start::place_model_value(V, intercept, offset_mean, x, k, theta[p]);
      continue;
    }
    const auto& nd = V.node(k - R);
    if (nd.kind == pointwise_node_kind::formula)
      refuse("node " + std::to_string(k - R) +
             " (a formula) has no start from the data; nonlinear_start_values() computes one");
    refuse("parameter " + std::to_string(p) + " is fed by nonlinear node " + std::to_string(k - R) +
           ", which has no start from the data");
  }
  return x;
}

}  // namespace detail_inner_start

namespace detail_inner_search {
struct search_scope;
}  // namespace detail_inner_search

/**
 * \ingroup engine_inner_fit
 * \brief A start of the inner fit read from the model's declarations and its data, without a fit.
 *
 * \f$\theta^{(0)}\f$ is the distrib's own start from the sample of units (distrib::distrib_start_value()
 * on the responses and the data fields of the unit records, unweighted: the start takes no observation
 * weights). Each parameter \f$p\f$ is then placed on the value that feeds it:
 * - a linear predictor \f$r\f$, or a `link` node whose input is \f$r\f$ (through its link
 *   \f$g\f$, as \f$g(\theta^{(0)}_p)\f$, a chain of links followed down to the predictor): the
 *   intercept of \f$r\f$ (a global coordinate whose design entry for \f$r\f$ is 1 on every unit) is
 *   set to that value less the mean of \f$r\f$'s offset over the units, so that the start's linear
 *   predictor has the value on average.
 *
 * Every other coordinate, latent ones included, is 0, and so is a predictor's start when it has no
 * intercept or the value is not finite. Throws `std::invalid_argument`, with the reason, when a
 * parameter is fed by a formula node (use nonlinear_start_values() to compute a start for such a
 * model) or by another nonlinear node without an inverse, when a node's input is the output of a
 * nonlinear node without an inverse, when the model has no units, and when its response comes
 * through a node. Runs on the host; copies the model's data from the device once.
 * With coordinate charts the start is returned in the free coordinates y: each chart's natural values go
 * through the bijector's forward map; a value outside the chart's image is refused ("the start of chart c
 * is not stationary").
 * For a multivariate distrib, the sample summary is formed from the `response_dimension` coordinates of each
 * unit and passed to the distrib's `start_value()` (using the sample mean for the dense parameters when the
 * distrib writes \f$\theta\f$ alone). With missing components (NaN), the mean and the variance of a coordinate in this
 * summary are those of its observed values, and the covariances are taken with each missing value at the mean. A censored
 * component is read as the middle of its interval, or as the finite end where the other is infinite. A copula reads the
 * sample itself, and each component from its observed values (elliptical_copula_distrib::start_value()).
 *
 * \tparam List `distrib_list` of the distribs the model may name.
 * \param m Built model.
 * \return The start, \f$N\f$ coordinates.
 * \see distrib::distrib_start_value(), fit_inner(), \ref engine
 */
template <class List>
std::vector<double> row_model_start_value(const row_model& m) {
  return row_model_chart_free(m, detail_inner_start::natural_start<List>(m));
}

/// The natural values (kappa0, xi0) of the four starts of a recursive model, in order.
inline constexpr double row_recursion_start_values[4][2] = {{0.05, 0.0}, {0.05, 0.5}, {0.2, 0.0}, {0.2, 0.9}};

/**
 * \ingroup engine_inner_fit
 * \brief Starting vectors of the inner fit read from the model's declarations and its data, without a fit.
 *
 * Returns a single vector equal to row_model_start_value() on a model without a recursion. On a model
 * with a recursion (`m.rec.n_series > 0`), returns four vectors: each starts from row_model_start_value()
 * and places the natural values \f$(\kappa_0, \xi_0)\f$ of row_recursion_start_values onto the recursion's
 * two step values (`m.rec.step_value[0]` and `m.rec.step_value[1]`) through the same placing rule
 * (intercept less offset mean, following any chain of link nodes through their inverses). With `gas_pq`
 * (`m.rec.step == 1`), the natural values go directly onto the coordinates of \f$\kappa_1\f$ and \f$\xi_1\f$.
 * With `gas_joint` (`m.rec.step == 2`), \f$\kappa_0\f$ goes onto the slot of every lag-1 own-score term
 * (`source_kind == score`, `source_index == target`, `lag == 1`) and \f$\xi_0\f$ goes onto the slot of every
 * lag-1 own-level term (`source_kind == level`, `source_index == target`, `lag == 1`), while every other term
 * keeps the base start (0). A coefficient of `gas_pq` or `gas_joint` read from a value takes its natural value through the
 * placing rule of `gas`. An entry of `row_recursion::step_start_value` replaces the rule for its coefficient.
 *
 * Throws `std::invalid_argument` when row_model_start_value() refuses, or when either step value's chain
 * ends on a linear predictor that has no intercept.
 * With coordinate charts the start is returned in the free coordinates y: each chart's natural values go
 * through the bijector's forward map; a value outside the chart's image is refused ("the start of chart c
 * is not stationary").
 *
 * \tparam List `distrib_list` of the distribs the model may name.
 * \param m Built model.
 * \return One start on a non-recursive model, four starts on a recursive model; each of length \f$N\f$.
 * \see row_model_start_value(), row_recursion_start_values, fit_inner(), \ref engine
 */
template <class List>
std::vector<std::vector<double>> row_model_start_values(const row_model& m) {
  std::vector<double> base = detail_inner_start::natural_start<List>(m);
  if (m.rec.n_series <= 0) return {row_model_chart_free(m, base)};
  if (m.rec.step == 3 || m.rec.step == 4)
    throw std::invalid_argument("row_model_start_values: a regime2 or regime model has no start; give x0 (a start "
                                "with the components at one point is a stationary point of the likelihood)");
  std::vector<int> intercept;
  std::vector<double> offset_mean;
  detail_inner_start::model_intercepts(m, intercept, offset_mean);
  const auto& V = m.view;
  const int R = V.R;
  // coefficient e of the step, read from value `own`
  const auto start_value_of = [&](int e, int own) {
    const bool declared = !m.step_start_value.empty() && m.step_start_value[static_cast<std::size_t>(e)].value >= 0;
    return declared ? m.step_start_value[static_cast<std::size_t>(e)].value : own;
  };
  const auto check_step_value = [&](int e, int own) {
    const int k = start_value_of(e, own);
    const bool on_coordinates = !m.step_start_value.empty() && m.step_start_value[static_cast<std::size_t>(e)].on_coordinates;
    int cur = k;
    while (cur >= R) {
      const auto& nd = V.nodes[cur - R];
      if (nd.kind == pointwise_node_kind::smooth_of_value) break;
      if (!declare_node(nd).has_inverse)
        detail_inner_start::refuse("a node's input is the output of nonlinear node " + std::to_string(cur - R) +
                                   ", which has no inverse");
      cur = nd.input[0];
    }
    if (cur < R && intercept[cur] < 0 && !on_coordinates)
      detail_inner_start::refuse("the recursion's step value " + std::to_string(k) + " reaches linear predictor " +
                                 std::to_string(cur) + ", which has no intercept to start from");
  };
  const auto place_step_value = [&](std::vector<double>& x, int e, int own, double a) {
    const int k = start_value_of(e, own);
    if (m.step_start_value.empty() || !m.step_start_value[static_cast<std::size_t>(e)].on_coordinates) {
      detail_inner_start::place_model_value(V, intercept, offset_mean, x, k, a);
      return;
    }
    const row_step_start_value& w = m.step_start_value[static_cast<std::size_t>(e)];
    std::vector<double> wanted{0.0};  // the start less the mean of the offset, on the scale of the predictor
    detail_inner_start::place_model_value(V, std::vector<int>(static_cast<std::size_t>(R), 0), offset_mean, wanted, k, a);
    for (std::size_t j = 0; j < w.coordinate.size(); ++j)
      x[static_cast<std::size_t>(w.coordinate[j])] = w.weight[j] * wanted[0];
  };
  if (m.rec.step == 1 || m.rec.step == 2) {
    auto set_slot = [&](std::vector<double>& x, int l, double val) {
      if (l < V.n_global) {
        x[static_cast<std::size_t>(l)] = val;
        return;
      }
      const int k = V.slot_grouping(l);
      if (V.grouping_groups[k] == 0)
        detail_inner_start::refuse(m.rec.step == 1
                                       ? "a gas_pq step slot of a grouping that reads another grouping's coordinates"
                                       : "a gas_joint step slot of a grouping that reads another grouping's coordinates");
      const int offset = l - V.grouping_slot[k];
      for (int g = 0; g < V.grouping_groups[k]; ++g)
        x[static_cast<std::size_t>(V.grouping_coordinate[k] + g * V.grouping_width[k] + offset)] = val;
    };
    // coefficient e of the step at the natural value a
    auto set_coefficient = [&](std::vector<double>& x, int e, double a) {
      const int k = m.rec.term_value[e];
      if (k < 0) {
        set_slot(x, m.rec.term_slot[e], a);
        return;
      }
      check_step_value(e, k);
      place_step_value(x, e, k, a);
    };
    std::vector<std::vector<double>> xs(4, base);
    for (int s = 0; s < 4; ++s) {
      if (m.rec.step == 1) {
        set_coefficient(xs[s], 0, row_recursion_start_values[s][0]);
        set_coefficient(xs[s], m.rec.score_lags, row_recursion_start_values[s][1]);
      } else {
        for (int e = 0; e < m.rec.n_terms; ++e) {
          if (m.rec.term_lag[e] != 1 || m.rec.term_source[e] != m.rec.term_target[e]) continue;
          if (m.rec.term_source_kind[e] == 1)
            set_coefficient(xs[s], e, row_recursion_start_values[s][0]);
          else
            set_coefficient(xs[s], e, row_recursion_start_values[s][1]);
        }
      }
      xs[s] = row_model_chart_free(m, xs[s]);
    }
    return xs;
  }
  for (int j = 0; j < 2; ++j) check_step_value(j, m.rec.step_value[j]);
  std::vector<std::vector<double>> xs(4, base);
  for (int s = 0; s < 4; ++s) {
    for (int j = 0; j < 2; ++j) place_step_value(xs[s], j, m.rec.step_value[j], row_recursion_start_values[s][j]);
    xs[s] = row_model_chart_free(m, xs[s]);
  }
  return xs;
}

/**
 * \ingroup engine_inner_objective
 * \brief Inner objective \f$F(x) = -\sum_i w_i \ell_i(x) + \sum_t \sum_r \mathrm{pen}_t(x_{C_{tr}}; \theta_t)\f$ for the library's optimizers.
 *
 * Satisfies `optimizers::curvature_objective` on the host, assembling the log-likelihood term on
 * `Kokkos::DefaultExecutionSpace` via assemble_row_model(), adding the penalty terms on the host,
 * zeroing gradient/off-diagonal Hessian rows and columns for held coordinates, and caching the
 * last evaluation point and assembly.
 *
 * \tparam List distrib_list of the distribs the model may name.
 * \tparam Curvature optimizers::dense_curvature_matrix or optimizers::sparse_curvature_matrix.
 * \see fit_inner(), row_curvature, penalty_term, \ref optimizers "Optimizers", \ref engine
 */
template <class List, class Curvature = optimizers::dense_curvature_matrix>
class row_model_objective {
 public:
  /**
   * \ingroup engine_inner_objective
   * \brief Curvature matrix type exposed to `optimizers::curvature_objective`.
   */
  using curvature_type = Curvature;
  /**
   * \ingroup engine_inner_objective
   * \brief `true` when `Curvature` is `optimizers::sparse_curvature_matrix`, `false` for dense.
   */
  static constexpr bool sparse = std::is_same_v<Curvature, optimizers::sparse_curvature_matrix>;

  /**
   * \ingroup engine_inner_objective
   * \brief Deleted: the objective keeps the address of the model, so a temporary model does not compile.
   */
  row_model_objective(const row_model&&, std::vector<penalty_term>, std::vector<double> = {},
                      row_curvature = row_curvature::observed, std::vector<int> = {}) = delete;

  /**
   * \ingroup engine_inner_objective
   * \brief Constructs an inner objective from a built model, penalty terms, curvature choice, and held indices.
   *
   * Validates that the model fits its distrib (check_row_model_distrib()), held indices in \f$[0, N)\f$
   * and the penalty terms (throwing `std::invalid_argument` on error), and builds the sparse pattern
   * once when `sparse` is `true`. Throws `std::invalid_argument` if any penalty has
   * `beta_regularity()` below \f$2\f$, the order asked by the inner Newton's Hessian.
   *
   * \param m Built model (must outlive the objective).
   * \param penalties Penalty terms.
   * \param hyperparameters Natural values of the outer hyperparameters the terms read.
   * \param curvature Curvature selection (defaults to `observed_else_expected` if `sparse`, else `observed`).
   * \param held Coordinate indices held fixed at their starting values.
   */
  row_model_objective(const row_model& m, std::vector<penalty_term> penalties, std::vector<double> hyperparameters = {},
                      row_curvature curvature = sparse ? row_curvature::observed_else_expected : row_curvature::observed,
                      std::vector<int> held = {})
      : model_(&m), n_(m.n_coordinates()), pen_(std::move(penalties), std::move(hyperparameters), n_),
        curvature_(curvature), held_(n_, 0), xd_("laplace::engine::row_model_objective::x", n_), check_(n_) {
    check_row_model_distrib<List>(m);
    if (curvature == row_curvature::expected)
      detail_rows::check_expected_information<List>(m, "row_model_objective");
    for (const auto& t : pen_.terms())
      if (t.penalty->beta_regularity() < 2)
        throw std::invalid_argument("row_model_objective: a penalty of beta_regularity " +
                                    std::to_string(t.penalty->beta_regularity()) +
                                    " (the inner Newton asks order 2 in beta; a penalty below goes to the composite objective)");
    for (int h : held) {
      if (h < 0 || h >= n_) throw std::invalid_argument("row_model_objective: a held coordinate outside [0, n)");
      held_[h] = 1;
    }
    if constexpr (sparse) build_pattern();
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Returns the accumulated row-kernel call counts, wall time, fallbacks, and cache hits.
   * \return Const reference to `row_kernel_counts`.
   */
  const row_kernel_counts& counts() const { return counts_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Resets all counters in counts() to zero without clearing the cached assembly.
   */
  void reset_counts() { counts_ = row_kernel_counts{}; }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the last unpenalized row_assembly, its information in the layout of row_model.hpp.
   * \return Const reference to the cached `row_assembly`.
   */
  const row_assembly& last_assembly() const { return last_; }
  /**
   * \ingroup engine_inner_objective
   * \brief The penalty terms at their current hyperparameters.
   * \return Const reference to the penalty_set.
   */
  const penalty_set& penalties() const { return pen_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the natural values of the outer hyperparameters; the cached assembly stays valid.
   * \param h One value per outer hyperparameter.
   */
  void set_hyperparameters(const std::vector<double>& h) { pen_.set_hyperparameters(h); }
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the curvature that value_gradient_curvature() gives from now on.
   *
   * Throws `std::invalid_argument` for `row_curvature::expected` on a model without an expected information.
   * \param curvature Observed, expected, or observed else expected.
   */
  void set_curvature(row_curvature curvature) {
    if (curvature == row_curvature::expected) detail_rows::check_expected_information<List>(*model_, "row_model_objective");
    curvature_ = curvature;
    check_current_ = false;
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Whether coordinate `j` is held at its value.
   * \param j Coordinate of the model.
   * \return `true` for a coordinate of the list `held` of the constructor.
   */
  bool is_held(int j) const { return held_[static_cast<std::size_t>(j)] != 0; }

  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the penalized objective \f$F(x)\f$, reusing the cached assembly if `x` matches.
   * \param x Host coordinate vector of length \f$N\f$.
   * \return Objective value \f$F(x)\f$.
   */
  double value(const optimizers::optimizer_point& x) {
    assemble(x, 0);
    return last_.value + pen_.value(x);
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates \f$F(x)\f$ and writes \f$\nabla F(x)\f$ into `g`, zeroing held coordinates.
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient.
   * \return Objective value \f$F(x)\f$.
   */
  double value_gradient(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g) {
    assemble(x, 1);
    write_gradient(x, g);
    return last_.value + pen_.value(x);
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates \f$F(x)\f$, \f$\nabla F(x)\f$, and curvature `H`, applying `row_curvature` and held identity rows/columns.
   *
   * When `row_curvature::observed_else_expected` is active and the observed matrix fails
   * `positive_definite` factorization, re-assembles `expected_information` and increments
   * `counts().expected_fallbacks` (in a model whose response comes through a node or whose distrib has no expected information,
   * `H` keeps the observed matrix and `counts().expected_unavailable` is incremented; in a model with a latent class per
   * group the complete-data information is assembled in its place and written when it has a positive definite
   * factor, which increments `counts().complete_data_fallbacks`); when an entry of the expected
   * information is not finite, `H` keeps the
   * observed matrix and `counts().expected_not_finite` is incremented. In a search of fit_inner()
   * with a Newton optimizer, once `counts().expected_fallbacks` reaches
   * `inner_expected_information_limit` (or after the search has left the expected information),
   * `H` keeps the observed matrix and `counts().observed_kept` is incremented.
   *
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient.
   * \param H Curvature matrix populated in dense or sparse CSC format.
   * \return Objective value \f$F(x)\f$.
   */
  double value_gradient_curvature(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g,
                                  curvature_type& H) {
    check_current_ = false;
    without_factor_ = false;
    assemble(x, curvature_ == row_curvature::expected ? 3 : 2);
    write_gradient(x, g);
    write_curvature(x, H);
    if (curvature_ == row_curvature::observed_else_expected && last_level_ == 2) {
      if (check_.factorize(H) == optimizers::curvature_factorization::positive_definite) {
        check_current_ = true;
      } else if (model_->view.has_response || (model_->rec.n_series > 0 && (model_->rec.step == 3 || model_->rec.step == 4)) ||
                 model_->latent.n_classes > 0 || !detail_rows::model_distrib_has_expected_information<List>(*model_)) {
        // a response through a node, a regime2 or regime chain, a latent class per group, a censored distrib and a
        // multivariate one that declares none have no expected information in this version: H keeps
        // the observed one, which the optimizer's own rule for a matrix without a factor then handles; a latent class
        // per group takes its complete-data information instead when that one has a factor (a component whose own
        // curvature is indefinite can leave it without one)
        ++counts_.expected_unavailable;
        if (model_->latent.n_classes > 0) {
          assemble(x, 4);
          write_curvature(x, H);
          if (check_.factorize(H) == optimizers::curvature_factorization::positive_definite) {
            check_current_ = true;
            ++counts_.complete_data_fallbacks;
          } else {
            assemble(x, 2);
            write_curvature(x, H);
          }
        }
      } else if (without_factor_ = true;
                 keep_observed_ || (in_search_ && counts_.expected_fallbacks >= inner_expected_information_limit)) {
        // The search creeps with the expected information: H keeps the observed one from here on, and the
        // optimizer's rule for a matrix without a factor shifts it.
        keep_observed_ = true;
        ++counts_.observed_kept;
      } else {
        assemble(x, 3);
        ++counts_.expected_fallbacks;
        // a non-finite expected information is never written: H keeps the observed one, which the
        // optimizer's own rule for a matrix without a factor then handles
        bool finite = true;
        for (double v : last_.information) finite = finite && std::isfinite(v);
        if (finite) write_curvature(x, H);
        else ++counts_.expected_not_finite;
      }
    }
    return last_.value + pen_.value(x);
  }

  /**
   * \ingroup engine_inner_objective
   * \brief The positive definite factor of the curvature written by the last value_gradient_curvature(), or `nullptr`.
   *
   * Not null only when that call checked the observed information (`row_curvature::observed_else_expected`)
   * and found it positive definite, or wrote the complete-data information of a latent class per group in its place
   * and found that one positive definite: the factor is then of exactly the matrix written into `H`, and
   * \ref laplace::optimizers::newton_optimizer "newton_optimizer" solves with it instead of factorizing `H` again.
   * Null after a fallback to the expected information, with the other curvature choices, and after
   * observed_value_gradient_curvature(). Valid while the caller leaves that `H` unchanged.
   * \return Pointer to the solver holding the factor, or `nullptr`.
   * \see optimizers::factorized_curvature_objective
   */
  typename optimizers::curvature_solver_for<Curvature>::type* factorized_curvature() {
    return check_current_ ? &check_ : nullptr;
  }

  /**
   * \ingroup engine_inner_objective
   * \brief As value_gradient_curvature(), with the observed information whatever curvature was chosen.
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient.
   * \param H Curvature matrix receiving the observed Hessian with identity rows and columns for held coordinates.
   * \return Objective value \f$F(x)\f$.
   */
  double observed_value_gradient_curvature(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g,
                                           curvature_type& H) {
    check_current_ = false;
    assemble(x, 2);
    write_gradient(x, g);
    write_curvature(x, H);
    return last_.value + pen_.value(x);
  }

  /**
   * \ingroup engine_inner_objective
   * \brief The position of entry \f$(r, c)\f$, \f$r \ge c\f$, in the sparse pattern (sparse objectives only).
   *
   * A held coordinate has its diagonal entry alone.
   *
   * \param r Row.
   * \param c Column.
   * \return Index into the values of the pattern; throws `std::logic_error` when the entry is outside it.
   */
  int pattern_position(int r, int c) const {
    const auto b = row_idx_.begin() + col_ptr_[c], e = row_idx_.begin() + col_ptr_[c + 1];
    const auto it = std::lower_bound(b, e, r);
    if (it == e || *it != r) throw std::logic_error("row_model_objective: an entry outside the pattern");
    return static_cast<int>(it - row_idx_.begin());
  }

 private:
  friend struct detail_inner_start::model_access;
  friend struct detail_inner_search::search_scope;
  const row_model* model_;
  int n_;
  penalty_set pen_;
  row_curvature curvature_;
  std::vector<int> held_;
  row_model_view::dview xd_;
  typename optimizers::curvature_solver_for<Curvature>::type check_;
  bool check_current_ = false;  // check_ holds the factor of the H last written by value_gradient_curvature()
  bool in_search_ = false;       // inside a search of fit_inner() with a Newton optimizer (search_scope)
  bool keep_observed_ = false;   // the search has left the expected information
  bool without_factor_ = false;  // the observed information of the last value_gradient_curvature() had no factor and an expected one exists
  row_assembly last_;
  std::vector<double> x_last_;
  int last_level_ = -1;  // 0 value, 1 gradient, 2 observed, 3 expected, 4 complete data
  row_kernel_counts counts_;
  std::vector<int> col_ptr_, row_idx_, pos_;  // sparse: the pattern, and the information position of each entry (-1 if none)

  // runs the kernel of the given level unless the last assembly at x already has it
  void assemble(const optimizers::optimizer_point& x, int level) {
    bool same = last_level_ >= 0 && static_cast<int>(x_last_.size()) == n_;
    for (int j = 0; same && j < n_; ++j) same = x(j) == x_last_[j];
    const bool enough = level <= 1 ? last_level_ >= level : last_level_ == level;
    if (same && enough) {
      ++counts_.reused;
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto h = Kokkos::create_mirror_view(xd_);
    for (int j = 0; j < n_; ++j) h(j) = x(j);
    Kokkos::deep_copy(xd_, h);
    assemble_row_model<List>(*model_, xd_, static_cast<row_quantity>(level), last_);
    counts_.accumulator_route_used = detail_scratch::rows_route(*model_);
    counts_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++counts_.calls[level];
    x_last_.assign(x.data(), x.data() + n_);
    last_level_ = level;
  }

  void write_gradient(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g) const {
    for (int j = 0; j < n_; ++j) g(j) = last_.gradient[j];
    pen_.add_gradient(x, [&](int j, double v) { g(j) += v; });
    for (int j = 0; j < n_; ++j)
      if (held_[j]) g(j) = 0.0;
  }

  // whether coordinate j has the row and column of the identity in the sparse curvature, its diagonal entry alone
  bool leaves_pattern(int j) const { return held_[j] != 0; }

  // the lower triangle of the information joined with the diagonal and the pairs of every replicate whose penalty
  // couples its coordinates (penalty_evaluator::couples_coordinates),
  // column by column, the rows sorted (the diagonal first). A coordinate that leaves the pattern has its diagonal entry
  // alone: the zeros of its row and column would otherwise fill the factor
  void build_pattern() {
    const auto& ir = model_->information_row;
    const auto& ic = model_->information_column;
    std::unordered_map<long long, int> where;
    std::vector<std::vector<int>> rows(n_);
    auto key = [&](int r, int c) { return static_cast<long long>(r) * n_ + c; };
    for (std::size_t q = 0; q < ir.size(); ++q) {
      where[key(ir[q], ic[q])] = static_cast<int>(q);
      rows[ic[q]].push_back(ir[q]);
    }
    for (int c = 0; c < n_; ++c) rows[c].push_back(c);
    for (const auto& t : pen_.terms())
      if (t.penalty->couples_coordinates())  // a separable penalty adds its diagonal only, which is there
        for (const auto& r : t.replicates)
          for (int a : r)
            for (int b : r)
              if (a > b) rows[b].push_back(a);
    col_ptr_.assign(1, 0);
    for (int c = 0; c < n_; ++c) {
      auto& rc = rows[c];
      if (leaves_pattern(c)) rc.assign(1, c);
      else std::erase_if(rc, [&](int r) { return leaves_pattern(r); });
      std::sort(rc.begin(), rc.end());
      rc.erase(std::unique(rc.begin(), rc.end()), rc.end());
      for (int r : rc) {
        row_idx_.push_back(r);
        const auto it = where.find(key(r, c));
        pos_.push_back(it == where.end() ? -1 : it->second);
      }
      col_ptr_.push_back(static_cast<int>(row_idx_.size()));
    }
  }

  void write_curvature(const optimizers::optimizer_point& x, curvature_type& H) const {
    const auto& A = last_.information;
    if constexpr (sparse) {
      // compared entry by entry: two objectives with other held coordinates can have patterns of one size
      if (H.row_idx != row_idx_ || H.col_ptr != col_ptr_) {
        H.n = n_;
        H.col_ptr = col_ptr_;
        H.row_idx = row_idx_;
      }
      H.values.resize(row_idx_.size());
      for (std::size_t q = 0; q < row_idx_.size(); ++q) H.values[q] = pos_[q] >= 0 ? A[pos_[q]] : 0.0;
      pen_.for_each_hessian_entry(x, [&](int r, int c, double v) {
        if (r >= c && !leaves_pattern(r) && !leaves_pattern(c)) H.values[pattern_position(r, c)] += v;
      });
      for (int c = 0; c < n_; ++c)
        if (leaves_pattern(c)) H.values[col_ptr_[c]] = 1.0;
    } else {
      for (int c = 0; c < n_; ++c)
        for (int r = 0; r < n_; ++r) H(r, c) = 0.0;
      for (std::size_t q = 0; q < A.size(); ++q) {
        const int r = model_->information_row[q], c = model_->information_column[q];
        H(r, c) = H(c, r) = A[q];
      }
      pen_.for_each_hessian_entry(x, [&](int r, int c, double v) { H(r, c) += v; });
      for (int j = 0; j < n_; ++j)
        if (held_[j])
          for (int i = 0; i < n_; ++i) H(i, j) = H(j, i) = i == j ? 1.0 : 0.0;
    }
  }
};

/**
 * \ingroup engine_inner_objective
 * \brief Inner objective with penalties below \f$C^2\f$ in \f$\beta\f$, as a composite objective for `optimizers::proximal_newton_optimizer`.
 *
 * Splits the penalty terms by `beta_regularity()`: those with `beta_regularity()` at least \f$2\f$
 * go with the likelihood into the smooth part, a row_model_objective (sparse curvature by default,
 * dense with `optimizers::dense_curvature_matrix`), which gives the value, the gradient and the
 * curvature; those with `beta_regularity()` below \f$2\f$ form the non-smooth part, with their value
 * and proximal operator. Each coordinate of a separable non-smooth penalty (a lasso through a product
 * of univariate laws, SCAD, MCP) is a block of its own, so the optimizer runs coordinate descent on
 * its subproblem; any other non-smooth penalty (a group lasso) is one block per replicate, and the
 * optimizer runs FISTA on the subproblem.
 *
 * Refused (`std::invalid_argument`): a penalty of `beta_regularity` below \f$2\f$ without a proximal
 * operator, two non-smooth replicates that share a coordinate, and a held coordinate that a
 * non-smooth penalty reads.
 *
 * \tparam List distrib_list of the distribs the model may name.
 * \tparam Curvature `optimizers::sparse_curvature_matrix` (default) or `optimizers::dense_curvature_matrix`.
 * \see fit_inner(), row_model_objective, penalty_term, \ref optimizers_proximal "Proximal methods", \ref engine
 */
template <class List, class Curvature = optimizers::sparse_curvature_matrix>
class row_model_composite_objective {
 public:
  /**
   * \ingroup engine_inner_objective
   * \brief Curvature matrix type of the smooth part (dense or sparse).
   */
  using curvature_type = Curvature;

  /**
   * \ingroup engine_inner_objective
   * \brief Deleted: the objective keeps the address of the model, so a temporary model does not compile.
   */
  row_model_composite_objective(const row_model&&, const std::vector<penalty_term>&, std::vector<double> = {},
                                row_curvature = row_curvature::observed, std::vector<int> = {}) = delete;

  /**
   * \ingroup engine_inner_objective
   * \brief Builds the composite objective by splitting penalty terms at `beta_regularity()` below \f$2\f$.
   * \param m Built model (must outlive the objective).
   * \param penalties Penalty terms; those with `beta_regularity()` at least \f$2\f$ go to the smooth part and those below \f$2\f$ to the non-smooth part.
   * \param hyperparameters Natural values of the outer hyperparameters the terms read.
   * \param curvature Curvature of the smooth part (observed by default; proximal Newton corrects an indefinite one).
   * \param held Coordinates held at their starting values.
   */
  row_model_composite_objective(const row_model& m, const std::vector<penalty_term>& penalties,
                                std::vector<double> hyperparameters = {}, row_curvature curvature = row_curvature::observed,
                                std::vector<int> held = {})
      : smooth_(m, split(penalties, false), hyperparameters, curvature, held),
        kinked_(split(penalties, true), hyperparameters, m.n_coordinates()) {
    const int n = m.n_coordinates();
    std::vector<int> owner(n, 0);
    for (int h : held) owner[h] = -1;
    const auto& terms = kinked_.terms();
    for (int t = 0; t < static_cast<int>(terms.size()); ++t) {
      const auto& e = kinked_.evaluator(t);
      if (!e.has_prox())
        throw std::invalid_argument("row_model_composite_objective: a penalty of beta_regularity " +
                                    std::to_string(e.beta_regularity()) +
                                    " (below 2, the order of the inner Newton) has no proximal operator");
      const bool sep = e.structure() == penalty::penalty_structure::separable;
      for (int r = 0; r < static_cast<int>(terms[t].replicates.size()); ++r) {
        const auto& rep = terms[t].replicates[r];
        for (int c : rep) {
          if (owner[c] < 0) throw std::invalid_argument("row_model_composite_objective: a held coordinate read by a penalty with kinks");
          if (owner[c] > 0) throw std::invalid_argument("row_model_composite_objective: two replicates with kinks share a coordinate");
          owner[c] = 1;
        }
        if (sep)
          for (int k = 0; k < static_cast<int>(rep.size()); ++k) blocks_.push_back({t, r, k, rep[k]});
        else
          blocks_.push_back({t, r, -1, rep.empty() ? 0 : rep[0]});
      }
    }
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Returns the row-kernel counts of the smooth objective.
   * \return Const reference to `row_kernel_counts`.
   */
  const row_kernel_counts& counts() const { return smooth_.counts(); }
  /**
   * \ingroup engine_inner_objective
   * \brief Resets the row-kernel counts of the smooth objective without clearing its cached assembly.
   */
  void reset_counts() { smooth_.reset_counts(); }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the smooth part of the composite objective.
   * \return Const reference to the `row_model_objective`.
   */
  const row_model_objective<List, curvature_type>& smooth() const { return smooth_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Returns the penalty set holding the kinked penalty terms.
   * \return Const reference to `penalty_set`.
   */
  const penalty_set& kinked() const { return kinked_; }
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the curvature of the smooth part that value_gradient_curvature() gives from now on.
   * \param curvature As for row_model_objective::set_curvature().
   */
  void set_curvature(row_curvature curvature) { smooth_.set_curvature(curvature); }
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the natural values of the outer hyperparameters in both the smooth and kinked parts.
   * \param h One value per outer hyperparameter.
   */
  void set_hyperparameters(const std::vector<double>& h) {
    smooth_.set_hyperparameters(h);
    kinked_.set_hyperparameters(h);
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the smooth part at `x`.
   * \param x Host coordinate vector of length \f$N\f$.
   * \return Value of the likelihood plus smooth penalties.
   */
  double value(const optimizers::optimizer_point& x) { return smooth_.value(x); }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the smooth part at `x` and writes its gradient into `g`.
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient.
   * \return Value of the smooth part.
   */
  double value_gradient(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g) {
    return smooth_.value_gradient(x, g);
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the smooth part at `x`, its gradient in `g`, and its curvature in `H`.
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient.
   * \param H Curvature matrix populated for the smooth part.
   * \return Value of the smooth part.
   */
  double value_gradient_curvature(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g,
                                  curvature_type& H) {
    return smooth_.value_gradient_curvature(x, g, H);
  }
  /**
   * \ingroup engine_inner_objective
   * \brief As value_gradient_curvature(), with the observed information whatever curvature was chosen.
   * \param x Host coordinate vector of length \f$N\f$.
   * \param g Writable host vector of length \f$N\f$ receiving the gradient of the smooth part.
   * \param H Curvature matrix receiving the observed Hessian of the smooth part.
   * \return Value of the smooth part.
   */
  double observed_value_gradient_curvature(const optimizers::optimizer_point& x, const optimizers::optimizer_vector& g,
                                           curvature_type& H) {
    return smooth_.observed_value_gradient_curvature(x, g, H);
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the sum of the kinked penalties at `x`.
   * \param x Host coordinate vector of length \f$N\f$.
   * \return Non-smooth penalty value.
   */
  double nonsmooth_value(const optimizers::optimizer_point& x) { return kinked_.value(x); }
  /**
   * \ingroup engine_inner_objective
   * \brief Applies the proximal operator of the kinked penalties to `v`, leaving unpenalized coordinates unchanged.
   * \param v Input host point of length \f$N\f$.
   * \param t Proximal step size.
   * \param z Writable host vector of length \f$N\f$ receiving the result.
   */
  void nonsmooth_prox(const optimizers::optimizer_point& v, double t, const optimizers::optimizer_vector& z) {
    for (std::size_t j = 0; j < v.extent(0); ++j) z(j) = v(j);
    std::vector<double> b, out;
    const auto& terms = kinked_.terms();
    for (int k = 0; k < static_cast<int>(terms.size()); ++k)
      for (const auto& rep : terms[k].replicates) {
        penalty_set::gather(v, rep, b);
        out.resize(b.size());
        kinked_.evaluator(k).prox(b.data(), t, out.data());
        for (std::size_t q = 0; q < rep.size(); ++q) z(rep[q]) = out[q];
      }
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Number of non-smooth blocks exposed to `optimizers::proximal_newton_optimizer`.
   * \return One block per coordinate for separable kinked penalties, one block per replicate otherwise.
   */
  int nonsmooth_block_count() const { return static_cast<int>(blocks_.size()); }
  /**
   * \ingroup engine_inner_objective
   * \brief Weak-convexity constant \f$\rho = \sup(-\mathrm{pen}'')\f$ of block `b`: for a block of one coordinate, the constant of that coordinate.
   * \param b Block index in \f$[0,\f$ `nonsmooth_block_count()`\f$)\f$.
   * \return Weak-convexity constant at the current hyperparameters.
   */
  double weak_convexity_constant(int b) {
    const auto& e = kinked_.evaluator(blocks_[b].term);
    return blocks_[b].position >= 0 ? e.weak_convexity_at(blocks_[b].position) : e.weak_convexity();
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Coordinate range `(start, length)` of block `b`: `(coordinate, 1)` when separable, length `0` otherwise.
   *
   * A block of a penalty that is not separable reads gathered coordinates, which a range cannot
   * name; it reports length 0, and the optimizer, which then has a non-separable block, takes the
   * route that reads no range (FISTA on the subproblem).
   * \param b Block index in \f$[0,\f$ `nonsmooth_block_count()`\f$)\f$.
   * \return Pair `(coordinate, length)`.
   */
  std::pair<int, int> nonsmooth_block_range(int b) const {
    return blocks_[b].position >= 0 ? std::pair<int, int>{blocks_[b].coordinate, 1} : std::pair<int, int>{blocks_[b].coordinate, 0};
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Reports whether block `b` is a single coordinate of a separable kinked penalty.
   * \param b Block index in \f$[0,\f$ `nonsmooth_block_count()`\f$)\f$.
   * \return `true` for a separable coordinate block, `false` for a multi-coordinate replicate block.
   */
  bool nonsmooth_block_separable(int b) const { return blocks_[b].position >= 0; }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the proximal operator of block `b` on its single coordinate.
   * \param b Separable block index.
   * \param j Coordinate offset within the block (unused, always `0`).
   * \param v Scalar input value.
   * \param t Proximal step size.
   * \return Minimizer for that coordinate.
   */
  double nonsmooth_coordinate_prox(int b, int j, double v, double t) {
    (void)j;
    const auto& bl = blocks_[b];
    return kinked_.evaluator(bl.term).prox_at(bl.position, v, t);
  }

 private:
  struct block {
    int term, replicate, position, coordinate;  // position -1: the whole replicate
  };
  row_model_objective<List, curvature_type> smooth_;
  penalty_set kinked_;
  std::vector<block> blocks_;

  static std::vector<penalty_term> split(const std::vector<penalty_term>& p, bool kinked) {
    std::vector<penalty_term> o;
    for (const auto& t : p)
      if ((t.penalty->beta_regularity() < 2) == kinked) o.push_back(t);
    return o;
  }
};

/**
 * \ingroup engine_inner_fit
 * \brief Result of an inner fit combining the optimizer's report and the kernel counts.
 *
 * \see fit_inner(), \ref engine
 */
struct inner_fit_report {
  optimizers::optimizer_report optimizer;
  std::optional<optimizers::optimizer_report> first_search;  ///< the search of a chosen optimizer that ran before (fit_inner_with())
  row_kernel_counts kernels;
  int starts = 1;      ///< starts run (4 on a recursive model without x0)
  int start_kept = 0;  ///< index of the start whose optimum was kept
  int polishing_steps = 0;  ///< 1 when the polishing step after Newton was kept, else 0
  double gradient_norm_before_polishing = std::numeric_limits<double>::quiet_NaN();  ///< ||g|| at Newton's optimum
  double gradient_norm_after_polishing = std::numeric_limits<double>::quiet_NaN();   ///< ||g|| at the trial point
};

namespace detail_inner_start {

struct model_access {
  template <class List, class Curvature>
  static const row_model& of(const row_model_objective<List, Curvature>& o) { return *o.model_; }
  template <class List, class Curvature>
  static const row_model& of(const row_model_composite_objective<List, Curvature>& o) { return of(o.smooth()); }
};

inline long long first_nonfinite_formula(const row_model_view& M,
                                         const Kokkos::View<const double*, row_model_view::mem>& x) {
  const long long sentinel = static_cast<long long>(M.n) * static_cast<long long>(M.n_nodes);
  long long best = sentinel;
  // the values of a unit, on the stack within the capacities of one response
  const Kokkos::View<double**, Kokkos::LayoutRight, row_model_view::mem> wide(
      "laplace::engine::check_formula_wide", M.has_wide_layer ? M.n_blocks : 0, M.R + M.n_nodes);
  Kokkos::parallel_reduce(
      "laplace::engine::check_formula_values", Kokkos::RangePolicy<row_model_view::exec>(0, M.n_blocks),
      LAPLACE_KERNEL_LAMBDA(const int b, long long& cur) {
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          double own[row_value_capacity];
          double* const v = M.has_wide_layer ? &wide(b, 0) : own;
          for (int r = 0; r < M.R; ++r) v[r] = M.has_offset ? M.offset(i, r) : 0.0;
          for (int e = 0; e < M.width; ++e) {
            const int s = M.design_slot(i, e);
            if (s >= 0) v[M.entry_predictor(e)] += M.design_value(i, e) * x(M.global_index(s, b));
          }
          detail_rows::walk_node_values<true, true>(M, i, v, x.data());
          for (int k = 0; k < M.n_nodes; ++k) {
            if (M.node(k).kind == pointwise_node_kind::formula && !Kokkos::isfinite(v[M.R + k])) {
              const long long idx = static_cast<long long>(i) * M.n_nodes + k;
              if (idx < cur) cur = idx;
            }
          }
        }
      },
      Kokkos::Min<long long>(best));
  return best < sentinel ? best : -1;
}

inline void check_formula_values(const row_model& m, const optimizers::optimizer_point& x0) {
  if (m.view.formulas == nullptr || m.rec.n_series > 0) return;
  const int N = m.n_coordinates();
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::check_formula_x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  if (m.chart_instances.empty()) {
    for (int j = 0; j < N; ++j) hx(j) = x0(j);
  } else {
    std::vector<double> y(static_cast<std::size_t>(N)), xx(static_cast<std::size_t>(N));
    for (int j = 0; j < N; ++j) y[static_cast<std::size_t>(j)] = x0(j);
    row_chart_values(m, y.data(), xx.data());
    for (int j = 0; j < N; ++j) hx(j) = xx[static_cast<std::size_t>(j)];
  }
  Kokkos::deep_copy(xd, hx);
  const long long found = first_nonfinite_formula(m.view, xd);
  if (found >= 0) {
    const int i = static_cast<int>(found / m.view.n_nodes);
    const int k = static_cast<int>(found % m.view.n_nodes);
    int r = m.order[static_cast<std::size_t>(i)];
    if (r >= m.n_data_units()) r = m.copied_unit[static_cast<std::size_t>(r - m.n_data_units())];
    throw std::invalid_argument("fit_inner: the log-likelihood is not finite at the start: node " +
                                std::to_string(k) + " (formula) gives a value that is not finite at row " +
                                std::to_string(r));
  }
}

}  // namespace detail_inner_start

namespace detail_inner_polish {

template <class T> struct is_row_model_objective : std::false_type {};
template <class List, class Curvature>
struct is_row_model_objective<row_model_objective<List, Curvature>> : std::true_type {};

template <class T> struct is_row_model_composite_objective : std::false_type {};
template <class List, class Curvature>
struct is_row_model_composite_objective<row_model_composite_objective<List, Curvature>> : std::true_type {};

template <class T> struct is_newton_optimizer : std::false_type {};
template <class StopRule, class LineSearch>
struct is_newton_optimizer<optimizers::newton_optimizer<StopRule, LineSearch>> : std::true_type {};

// The polishing step: one plain Newton step x1 = x - H(x)^-1 g(x) from Newton's optimum x, with no line search,
// kept when ||g(x1)|| < ||g(x)|| (Euclidean) and F(x1) is finite. Taken after every succeeded run: Newton's stop
// does not tell a stall of its line search at the resolution of F from a clean finish (both end with status
// converged and a decrement below eps |F|). A run that did not succeed is returned unchanged and nothing is
// evaluated (gradient_norm_before_polishing and gradient_norm_after_polishing stay NaN).
template <class Objective>
void polish(Objective& objective, inner_fit_report& r) {
  if (!optimizers::optimizer_succeeded(r.optimizer.status)) return;
  const int n = static_cast<int>(r.optimizer.point.extent(0));
  optimizers::optimizer_vector x("laplace::engine::polish::x", n);
  optimizers::optimizer_vector g("laplace::engine::polish::g", n);
  optimizers::optimizer_vector d("laplace::engine::polish::d", n);
  optimizers::optimizer_vector x1("laplace::engine::polish::x1", n);
  optimizers::optimizer_vector g1("laplace::engine::polish::g1", n);
  Kokkos::deep_copy(x, r.optimizer.point);
  typename Objective::curvature_type H("laplace::engine::polish::H", n, n);
  const double f0 = objective.value_gradient_curvature(x, g, H);
  if (!std::isfinite(f0)) return;
  double g0_sq = 0.0;
  for (int j = 0; j < n; ++j) g0_sq += g(j) * g(j);
  const double n0 = std::sqrt(g0_sq);
  r.gradient_norm_before_polishing = n0;
  // the factor of H that value_gradient_curvature() has just computed (row_curvature::observed_else_expected with
  // a positive definite observed information); otherwise a factorization of its own
  using solver_type = typename optimizers::curvature_solver_for<typename Objective::curvature_type>::type;
  solver_type* factor = objective.factorized_curvature();
  std::optional<solver_type> own;
  if (factor == nullptr) {
    own.emplace(n);
    if (own->factorize(H) != optimizers::curvature_factorization::positive_definite) return;
    factor = &*own;
  }
  if (!factor->newton_direction(g, d)) return;
  for (int j = 0; j < n; ++j) x1(j) = x(j) + d(j);
  // the curvature at x1 too: the objective's cache then holds the returned point to order two, which the
  // marginal criterion reads next; the evaluation at x was answered from that cache (Newton's last point)
  typename Objective::curvature_type H1("laplace::engine::polish::H1", n, n);
  const double f1 = objective.value_gradient_curvature(x1, g1, H1);
  ++r.optimizer.value_evaluations, ++r.optimizer.gradient_evaluations, ++r.optimizer.curvature_evaluations;
  double g1_sq = 0.0;
  for (int j = 0; j < n; ++j) g1_sq += g1(j) * g1(j);
  const double n1 = std::sqrt(g1_sq);
  r.gradient_norm_after_polishing = n1;
  if (!(std::isfinite(f1) && n1 < n0)) return;
  r.optimizer.point = x1;
  r.optimizer.value = f1;
  r.optimizer.gradient = g1;
  r.polishing_steps = 1;
}

}  // namespace detail_inner_polish

namespace detail_inner_search {

// Marks a search of fit_inner() on the objective: only inside it the objective leaves the expected information
// (inner_expected_information_limit). The destructor restores the objective, also after an exception.
struct search_scope {
  template <class Objective>
  static void begin(Objective& o) {
    o.in_search_ = true;
    o.keep_observed_ = false;
  }
  template <class Objective>
  static void end(Objective& o) {
    o.in_search_ = false;
    o.keep_observed_ = false;
  }
  template <class Objective>
  static void leave_expected(Objective& o) {
    o.keep_observed_ = true;
  }
  template <class Objective>
  static bool without_factor(const Objective& o) {
    return o.without_factor_;
  }
};

template <class Objective>
struct search_guard {
  Objective& objective;
  explicit search_guard(Objective& o) : objective(o) { search_scope::begin(o); }
  ~search_guard() { search_scope::end(objective); }
  search_guard(const search_guard&) = delete;
  search_guard& operator=(const search_guard&) = delete;
};

// A search that converged where the observed information has no factor has not found a minimum: the decrement was
// read from the expected information, or through the floor of the sparse certificate, 1e-8 max |H_jj|, which can
// exceed a negative eigenvalue. It goes on from there with the shifted observed information and what is left of the
// budget. The floor falls to rounding, so that the decrement counts only where H has a factor or is singular
// within rounding.
template <class Objective, class Newton>
void continue_with_observed(Objective& objective, const Newton& newton, optimizers::optimizer_report& r) {
  if (!optimizers::optimizer_succeeded(r.status) || !search_scope::without_factor(objective)) return;
  search_scope::leave_expected(objective);
  Newton next = newton;
  next.sparse_floor = std::min(newton.sparse_floor, std::numeric_limits<double>::epsilon());
  next.max_iterations = std::max(0, newton.max_iterations - r.iterations);
  next.max_value_evaluations = std::max(0L, newton.max_value_evaluations - r.value_evaluations);
  const optimizers::optimizer_report first = r;
  r = optimizers::minimize(next, objective, optimizers::optimizer_point(first.point));
  r.iterations += first.iterations;
  r.value_evaluations += first.value_evaluations;
  r.gradient_evaluations += first.gradient_evaluations;
  r.curvature_evaluations += first.curvature_evaluations;
  r.damped_coordinates += first.damped_coordinates;
  r.eigen_modified_iterations += first.eigen_modified_iterations;
  r.floored_iterations += first.floored_iterations;
  r.shifted_iterations += first.shifted_iterations;
  r.floor_certified_iterations += first.floor_certified_iterations;
  r.held_restricted_iterations += first.held_restricted_iterations;
  r.elapsed_seconds += first.elapsed_seconds;
}

}  // namespace detail_inner_search

/**
 * \ingroup engine_inner_fit
 * \brief Minimizes `objective` from starting point `x0` using Newton's method on the host.
 *
 * Calls `objective.reset_counts()`, runs `optimizers::minimize(newton, objective, x0)`, and then,
 * for a `row_model_objective` with a `newton_optimizer` whose run succeeded, takes one polishing step
 * (a plain Newton step with the curvature at the optimum, kept only when it lowers the Euclidean
 * norm of the gradient), because Newton's line search stops once the predicted decrease is below
 * the resolution of the objective. On a `row_model_objective` with a `newton_optimizer` and
 * `row_curvature::observed_else_expected`, the search leaves the expected information once
 * `expected_fallbacks` reaches `inner_expected_information_limit`, and if it converges where the
 * observed information has no factor it continues from there with the shifted observed information
 * and a rounding floor. When it continues, `iterations`, the evaluation counts, the shift counts and
 * `elapsed_seconds` in the optimizer report are the sums of both parts. The step solves with the
 * factor of the curvature that the
 * objective computed at the optimum (`row_model_objective::factorized_curvature()`) when it has
 * one, and factorizes the curvature itself otherwise. `polishing_steps`,
 * `gradient_norm_before_polishing` and `gradient_norm_after_polishing` report the step; the
 * optimizer report's `decrement`, `iterations` and `status` are those of Newton's run, and its
 * evaluation counts include the step's evaluation at the trial point, with the curvature, so that
 * the objective's cache holds the returned point. Returns the resulting report together with
 * `objective.counts()`.
 *
 * \tparam Objective Curvature objective type (typically row_model_objective).
 * \tparam Newton Newton optimizer type (defaults to `optimizers::newton_optimizer<>`).
 * \param objective Objective instance whose counts are reset and updated during the solve.
 * \param x0 Starting coordinate vector of length \f$N\f$ (left unchanged); for the engine's objectives
 *        another length throws `std::invalid_argument`.
 * \param newton Configured `newton_optimizer` options.
 * \return An inner_fit_report holding the optimizer termination report and kernel statistics.
 *
 * \see row_model_objective, inner_fit_report, \ref optimizers_second_order "Newton and trust region", \ref engine
 */
template <class Objective, class Newton = optimizers::newton_optimizer<>>
inner_fit_report fit_inner(Objective& objective, const optimizers::optimizer_point& x0, const Newton& newton = {}) {
  if constexpr (detail_inner_polish::is_row_model_objective<Objective>::value ||
                detail_inner_polish::is_row_model_composite_objective<Objective>::value) {
    const int n = detail_inner_start::model_access::of(objective).n_coordinates();
    if (static_cast<int>(x0.extent(0)) != n)
      throw std::invalid_argument("fit_inner: x0 has length " + std::to_string(x0.extent(0)) + " and the model has " +
                                  std::to_string(n) + " coordinates");
  }
  objective.reset_counts();
  inner_fit_report r;
  if constexpr (detail_inner_polish::is_row_model_objective<Objective>::value &&
                detail_inner_polish::is_newton_optimizer<Newton>::value) {
    const detail_inner_search::search_guard<Objective> guard(objective);
    r.optimizer = optimizers::minimize(newton, objective, x0);
    detail_inner_search::continue_with_observed(objective, newton, r.optimizer);
    if (!std::isfinite(r.optimizer.value))
      detail_inner_start::check_formula_values(detail_inner_start::model_access::of(objective), x0);
    detail_inner_polish::polish(objective, r);
  } else {
    r.optimizer = optimizers::minimize(newton, objective, x0);
    if constexpr (detail_inner_polish::is_row_model_objective<Objective>::value ||
                  detail_inner_polish::is_row_model_composite_objective<Objective>::value) {
      if (!std::isfinite(r.optimizer.value))
        detail_inner_start::check_formula_values(detail_inner_start::model_access::of(objective), x0);
    }
  }
  r.kernels = objective.counts();
  return r;
}

namespace detail_inner_start {

// Options of an optimizer, not a starting point: what tells the overloads without x0 from fit_inner(objective, x0)
template <class T>
concept optimizer_options = !std::is_convertible_v<T, optimizers::optimizer_point>;

template <class List, class Objective, class Newton>
inner_fit_report fit_inner_starts(Objective& objective, const Newton& newton) {
  const auto xs = row_model_start_values<List>(model_access::of(objective));
  const int n_starts = static_cast<int>(xs.size());
  inner_fit_report kept;
  bool have_success = false;
  int kept_idx = 0;
  int n_run = 0;
  row_kernel_counts total;
  for (int s = 0; s < n_starts; ++s) {
    optimizers::optimizer_vector x0("laplace::engine::fit_inner::x0", xs[s].size());
    for (std::size_t j = 0; j < xs[s].size(); ++j) x0(j) = xs[s][j];
    inner_fit_report r = laplace::engine::fit_inner(objective, optimizers::optimizer_point(x0), newton);
    const auto status = r.optimizer.status;
    if (s == 0) {
      total = r.kernels;
      kept = std::move(r);
      have_success = optimizers::optimizer_succeeded(kept.optimizer.status);
      kept_idx = 0;
    } else {
      total += r.kernels;
      const bool ok = optimizers::optimizer_succeeded(r.optimizer.status);
      if (ok && (!have_success || r.optimizer.value < kept.optimizer.value)) {
        kept = std::move(r);
        have_success = true;
        kept_idx = s;
      }
    }
    ++n_run;
    if (status == optimizers::optimizer_status::stopped_by_request) {
      kept.optimizer.status = status;
      break;
    }
  }
  kept.kernels = total;
  kept.starts = n_run;
  kept.start_kept = kept_idx;
  return kept;
}

}  // namespace detail_inner_start

/**
 * \ingroup engine_inner_fit
 * \brief As fit_inner(objective, x0, newton), from row_model_start_values() of the objective's model.
 *
 * On a model without a recursion, runs the single start of row_model_start_value(); on a recursive
 * model, runs all four starts of row_model_start_values() and keeps the succeeded optimum with the
 * lowest objective value. Held coordinates are held at their value in each start. After a stop request no
 * further start runs, `starts` counts those that ran, and the status is `stopped_by_request`.
 *
 * \tparam List distrib_list of the objective.
 * \tparam Curvature Curvature matrix of the objective.
 * \tparam Newton Newton optimizer type (defaults to `optimizers::newton_optimizer<>`).
 * \param objective Inner objective.
 * \param newton Configured `newton_optimizer` options.
 * \return As fit_inner(objective, x0, newton), with `starts`, `start_kept`, and summed kernel counts.
 * \see row_model_start_values(), \ref engine
 */
template <class List, class Curvature, detail_inner_start::optimizer_options Newton = optimizers::newton_optimizer<>>
inner_fit_report fit_inner(row_model_objective<List, Curvature>& objective, const Newton& newton = {}) {
  return detail_inner_start::fit_inner_starts<List>(objective, newton);
}

/**
 * \ingroup engine_inner_fit
 * \brief As fit_inner(objective, x0, newton) for the composite objective, from row_model_start_values() of its model.
 *
 * On a model without a recursion, runs the single start of row_model_start_value(); on a recursive
 * model, runs all four starts of row_model_start_values() and keeps the succeeded optimum with the
 * lowest objective value.
 *
 * \tparam List distrib_list of the objective.
 * \tparam Curvature Curvature matrix of the smooth part.
 * \tparam Newton Optimizer type (a proximal Newton optimizer for this objective).
 * \param objective Composite inner objective.
 * \param newton Configured optimizer options.
 * \return As fit_inner(objective, x0, newton), with `starts`, `start_kept`, and summed kernel counts.
 * \see row_model_start_values(), \ref engine
 */
template <class List, class Curvature, detail_inner_start::optimizer_options Newton>
inner_fit_report fit_inner(row_model_composite_objective<List, Curvature>& objective, const Newton& newton) {
  return detail_inner_start::fit_inner_starts<List>(objective, newton);
}

}  // namespace laplace::engine
