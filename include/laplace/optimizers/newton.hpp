#pragma once

// Newton's method with a line search (note/optimizers.md, decision 4).
//
// At each point x the objective gives f, g = grad f and the symmetric
// curvature H. When H is positive definite (its Cholesky factor exists) the
// direction is the Newton step d = -H^-1 g, and the decrement
// (1/2) g' H^-1 g = -(1/2) g' d is the stationarity measure read by the stop
// rule (decision 5). Otherwise the decrement is NaN, so that no point with
// an indefinite or singular H is declared converged by the decrement, and
// the direction comes from the eigenvalue decomposition H = V diag(w) V':
//
//   d = -sum_i (v_i' g) / max(|w_i|, floor) v_i,    floor = eigen_floor max_i |w_i|,
//
// plus, when the smallest eigenvalue w_1 is below -floor, a unit step along
// v_1 with the sign that makes g' v_1 <= 0 (a direction of negative
// curvature, which leaves a saddle where g' v_1 = 0). The length of this
// direction is set by the floor, not by the curvature of the objective, so
// it is scaled down to a largest component of at most a bound, which starts
// at max_modified_step (default 1; without a bound a line search spent 15 to
// 23 backtracks per iteration on an indefinite criterion, and Beale, helical
// valley, Wood and Rosenbrock from (0, 1) take more iterations). The bound is
// multiplied by modified_step_growth (default 4) after a step cut to it and
// accepted whole, and by the step length after a step of this branch that the
// line search shortened, never below max_modified_step: with the bound fixed
// at 1 (growth 1) a minimum far away in the units of x cost one iteration per
// unit (Brown badly scaled 184 iterations, 12 now). A Newton step, taken where H
// has a Cholesky factor, is never cut by this bound. An objective that bounds
// its own coordinates (component_step_objective) tells two kinds apart. Those
// with a finite bound have a scale of their own (logarithms): each moves by at
// most max_modified_step in a step of this branch, which does not grow. Those
// without one are in the units of the data: the direction is computed, and the
// growing bound read, in the units |H_ii|^(-1/2), so that a run does not depend
// on the units of the data. Where g' d
// is not negative (g = 0 at a saddle) the step along the negative curvature
// is accepted on f(x + s d) - f(x) <= c1 s^2 d' H d / 2, halving s.
//
// Every direction is then scaled down to a largest component of max_step
// (Dennis and Schnabel's maxstep, mgcv's maxNstep): a quadratic model can
// propose a step far beyond where it holds. A step is never lengthened.
//
// With a sparse curvature (sparse_curvature_solver.hpp) there is no eigen
// route and no negative curvature search: a matrix that is not positive
// definite steps with the scaled shift of proximal Newton (plan 7.13 step 3;
// Giovanni, 2026-12-02), H + t D, D = diag(max(|H_jj|, delta)), delta =
// sparse_floor max_j |H_jj|, t from sparse_shift_start multiplied by
// sparse_shift_growth until the factorization succeeds while t is finite
// (detail::sparse_floor_or_shift). There is no floor stage H + delta I for the
// step: from a far start (a crossed location-scale model, max |H_jj| about
// 6e13) the uniform floor damped the coordinates of small curvature to steps
// of 0.01 and 500 iterations did not converge, where the scaled shift alone
// took 50 (docs/numerics.md). The floor certifies instead: the decrement is
// read through H + delta I, factorized apart, and is NaN when that has no
// factor (counted in floor_certified_iterations), so that a minimum whose H is
// singular positive semidefinite converges and a stationary point whose
// negative curvature exceeds about delta does not, the band that proximal
// Newton's floor accepts. Only a matrix that no shift can factor (a non-finite
// entry) gives the steepest descent direction.
//
// The line search (Armijo by default) starts at s = 1. A failed search ends
// the run: "stalled" when the step fell below the rounding of x, "line
// search failed" otherwise, unless the Newton decrement at x is finite and at
// most max(tolerance, m eps |f|), m = stall_resolution_multiple (64): then x is
// converged to the resolution of f and the run ends "converged at resolution"
// (Giovanni, 2026-11-28, the rule of proximal_newton.hpp). Measured: a Poisson glm
// (n = 2000) stalled at 8 threads with the decrement at 1.46 eps |f|, its point
// within 1.7e-8 of IRLS. Otherwise success comes only from the stop rule.

#include "laplace/dense/dense.hpp"
#include "laplace/optimizers/dense_curvature_solver.hpp"
#include "laplace/optimizers/line_search.hpp"
#include "laplace/optimizers/minimize.hpp"
#include "laplace/optimizers/objective.hpp"
#include "laplace/optimizers/report.hpp"
#include "laplace/optimizers/stop_request.hpp"
#include "laplace/optimizers/sparse_curvature_solver.hpp"
#include "laplace/optimizers/stop_rules.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <limits>
#include <type_traits>

namespace laplace::optimizers {

/**
 * \ingroup optimizers
 * \brief Concept for an objective that bounds the change of its own coordinates in one step.
 *
 * The objective has a member `double max_component_step(int i) const`: a positive length, infinity for a coordinate
 * without a bound. newton_optimizer scales the whole direction so that no coordinate moves by more than its length, after
 * its own `max_step`; the other optimizers do not read it.
 *
 * An objective without the member costs nothing.
 *
 * \tparam O Objective type.
 * \see \ref optimizers, newton_optimizer
 */
template <class O>
concept component_step_objective = requires(const O& objective, int i) {
  { objective.max_component_step(i) } -> std::same_as<double>;
};

namespace detail {

// What the second-order methods give a stop rule: everything.
inline constexpr unsigned second_order_provides = stop_needs_gradient | stop_needs_decrement | stop_needs_previous;

inline optimizer_status status_from_verdict(stop_verdict v) {
  return v == stop_verdict::converged                 ? optimizer_status::converged
         : v == stop_verdict::converged_at_resolution ? optimizer_status::converged_at_resolution
                                                      : optimizer_status::stopped_on_change;
}

// d <- d * min(1, min_i L_i / |d_i|), L_i the bound of the objective on component i; never lengthens d.
template <component_step_objective O>
void cap_components(const O& objective, const optimizer_vector& d) {
  double scale = 1.0;
  for (std::size_t i = 0; i < d.extent(0); ++i) {
    const double limit = objective.max_component_step(static_cast<int>(i)), size = std::abs(d(i));
    if (std::isfinite(size) && size > limit) scale = std::min(scale, limit / size);
  }
  if (scale < 1.0)
    for (std::size_t i = 0; i < d.extent(0); ++i) d(i) *= scale;
}

// d <- d * limit / max|d_i| when max|d_i| > limit; never lengthens d.
inline void cap_largest_component(const optimizer_vector& d, double limit) {
  const double m = max_abs(d);
  if (std::isfinite(m) && m > limit)
    for (std::size_t i = 0; i < d.extent(0); ++i) d(i) *= limit / m;
}

// d' H d from the lower triangle of H.
inline double curvature_along(const dense_curvature_matrix& H, const optimizer_point& d) {
  const int n = static_cast<int>(d.extent(0));
  double s = 0.0;
  for (int j = 0; j < n; ++j) {
    s += H(j, j) * d(j) * d(j);
    for (int i = j + 1; i < n; ++i) s += 2.0 * H(i, j) * d(i) * d(j);
  }
  return s;
}

// The direction of the eigen route (header comment); false when H has no
// finite eigendecomposition.
class eigen_modified_direction {
 public:
  explicit eigen_modified_direction(int n)
      : eigenvalues_("laplace::optimizers::eigen_modified_direction::w", n),
        eigenvectors_("laplace::optimizers::eigen_modified_direction::V", n, n) {}

  bool compute(const dense_curvature_matrix& H, const optimizer_point& g, double eigen_floor, double cap,
               const optimizer_vector& d) {
    const int n = static_cast<int>(g.extent(0));
    if (!laplace::dense::symmetric_eigen_decomposition(H, eigenvalues_, eigenvectors_).success) return false;
    const double floor = std::max(eigen_floor * max_abs(eigenvalues_), std::numeric_limits<double>::min());
    for (int i = 0; i < n; ++i) d(i) = 0.0;
    for (int k = 0; k < n; ++k) {
      double gk = 0.0;
      for (int i = 0; i < n; ++i) gk += eigenvectors_(i, k) * g(i);
      const double c = -gk / std::max(std::abs(eigenvalues_(k)), floor);
      for (int i = 0; i < n; ++i) d(i) += c * eigenvectors_(i, k);
    }
    if (eigenvalues_(0) < -floor) {
      double g1 = 0.0;
      for (int i = 0; i < n; ++i) g1 += eigenvectors_(i, 0) * g(i);
      const double sign = g1 > 0.0 ? -1.0 : 1.0;
      for (int i = 0; i < n; ++i) d(i) += sign * eigenvectors_(i, 0);
    }
    cap_largest_component(d, cap);
    return max_abs(d) > 0.0 || n == 0;
  }

  // The direction in the units |H_ii|^(-1/2) of the coordinates without a bound of the objective: these move by at most
  // `cap` units, the others by at most `limited_cap`. `at_cap`: one of the first kind has cut the direction.
  template <component_step_objective O>
  bool compute_in_own_units(const O& objective, const dense_curvature_matrix& H, const optimizer_point& g, double eigen_floor,
                            double limited_cap, double cap, const optimizer_vector& d, bool& at_cap) {
    const int n = static_cast<int>(g.extent(0));
    const auto limited = [&](int i) { return std::isfinite(objective.max_component_step(i)); };
    const optimizer_vector unit("unit", n), scaled_g("scaled_g", n);
    const dense_curvature_matrix scaled_H("scaled_H", n, n);
    for (int i = 0; i < n; ++i) unit(i) = limited(i) || H(i, i) == 0.0 ? 1.0 : 1.0 / std::sqrt(std::abs(H(i, i)));
    for (int j = 0; j < n; ++j) {
      scaled_g(j) = unit(j) * g(j);
      for (int i = j; i < n; ++i) scaled_H(i, j) = scaled_H(j, i) = unit(i) * unit(j) * H(i, j);
    }
    at_cap = false;
    if (!compute(scaled_H, scaled_g, eigen_floor, std::numeric_limits<double>::infinity(), d)) return false;
    double scale = 1.0;
    for (int i = 0; i < n; ++i) {
      const double limit = limited(i) ? limited_cap : cap;
      if (std::abs(d(i)) * scale > limit) scale = limit / std::abs(d(i)), at_cap = !limited(i);
    }
    for (int i = 0; i < n; ++i) d(i) *= scale * unit(i);
    return true;
  }

 private:
  Kokkos::View<double*, Kokkos::HostSpace> eigenvalues_;
  dense_curvature_matrix eigenvectors_;
};

// Backtracking on the second-order decrease f(x + s d) - f <= c1 s^2 (d'Hd)/2
// for a direction of negative curvature along which g' d = 0.
template <value_objective O>
line_search_result negative_curvature_search(O& objective, const optimizer_point& x, double value,
                                              const optimizer_point& d, double curvature, double c1,
                                              int max_evaluations, const optimizer_vector& x_trial) {
  line_search_result r;
  double s = 1.0;
  while (r.value_evaluations < max_evaluations) {
    r.step = s;
    if (!trial_point(x, d, s, x_trial)) {
      r.outcome = line_search_outcome::step_below_rounding;
      return r;
    }
    const double ft = objective.value(optimizer_point(x_trial));
    ++r.value_evaluations;
    if (std::isfinite(ft) && ft - value <= 0.5 * c1 * s * s * curvature) {
      r.outcome = line_search_outcome::accepted;
      r.value = ft;
      return r;
    }
    if (!std::isfinite(ft)) ++r.refused_evaluations;
    s *= 0.5;
  }
  r.outcome = line_search_outcome::evaluation_budget;
  return r;
}

inline double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace detail

/**
 * \ingroup optimizers_second_order
 * \brief A curvature objective that may hand over the factor of the curvature it has just written.
 *
 * `factorized_curvature()` returns a pointer to `curvature_solver_for<curvature_type>::type` holding the
 * positive definite factor of exactly the `H` written by the last `value_gradient_curvature()`, or
 * `nullptr` when it holds none. newton_optimizer then takes its direction from that factor instead of
 * factorizing `H` again; with `nullptr` it factorizes `H` as usual. \ref laplace::engine::row_model_objective "engine::row_model_objective"
 * models this concept, since it factorizes its curvature to check it.
 *
 * \tparam O Objective type.
 * \see newton_optimizer, curvature_objective, \ref optimizers_second_order
 */
template <class O>
concept factorized_curvature_objective = curvature_objective<O> && requires(O& objective) {
  {
    objective.factorized_curvature()
  } -> std::same_as<typename curvature_solver_for<typename O::curvature_type>::type*>;
};

/**
 * \ingroup optimizers_second_order
 * \brief Newton's method with an eigenvalue floor, a maximum step, and a line search.
 *
 * Minimizes an objective modeling `curvature_objective` starting from `x0` on
 * the host. Because it calls `laplace::dense` internally through
 * `dense_curvature_solver` and the symmetric eigendecomposition, programs using
 * it link `Laplace::dense`. Runs are invoked through minimize() or `run()`. The
 * template parameter `StopRule` defaults to `decrement_stop_rule`, and
 * `stop_rule_for` admits every stopping rule requiring at most the gradient, the
 * decrement, and the previous point and value. The template parameter
 * `LineSearch` defaults to `armijo_line_search`, and any line search with its
 * signature is accepted.
 *
 * ### Search direction
 *
 * Let \f$x \in \mathbb{R}^n\f$ be the current point with value \f$f(x)\f$,
 * gradient \f$g = \nabla f(x)\f$, and symmetric curvature matrix \f$H\f$. When
 * \f$H\f$ has a Cholesky factor, the direction is the Newton step
 * \f$d = -H^{-1} g\f$.
 *
 * When \f$H\f$ has no Cholesky factor, the method forms the symmetric
 * eigendecomposition \f$H = V \operatorname{diag}(w) V^\top\f$ with
 * eigenvalues \f$w_1 \le \dots \le w_n\f$ and eigenvectors \f$v_1, \dots, v_n\f$
 * as the columns of \f$V\f$. It computes the eigenvalue-modified direction
 * \f[
 *   d = -\sum_{i=1}^n \frac{v_i^\top g}{\max(|w_i|, \omega)}\, v_i,
 *   \qquad \omega = \eta \max_i |w_i|,
 * \f]
 * where \f$\eta\f$ is `eigen_floor` (Nocedal and Wright, 2006, section 3.4).
 * When \f$w_1 < -\omega\f$, the unit vector \f$v_1\f$, with the sign chosen so
 * that \f$g^\top v_1 \le 0\f$, is added to \f$d\f$ as a direction of negative
 * curvature (Moré and Sorensen, 1979), which moves the point off a saddle even
 * when \f$g^\top v_1 = 0\f$. Because \f$\omega\f$, not the objective curvature,
 * sets the length of this modified direction, \f$d\f$ is scaled down so that
 * \f$\max_i |d_i|\f$ is at most a bound that starts at `max_modified_step` in
 * every run. A step cut to the bound and accepted at \f$s = 1\f$ multiplies the
 * bound by `modified_step_growth`; a modified step accepted at \f$s < 1\f$
 * multiplies it by \f$s\f$, never below `max_modified_step`. A Newton step is
 * not subject to this bound.
 *
 * For a component_step_objective, let \f$D\f$ be the diagonal matrix with
 * \f$D_{ii} = |H_{ii}|^{-1/2}\f$ for a coordinate without a bound of its own
 * (\f$1\f$ where \f$H_{ii} = 0\f$) and \f$D_{ii} = 1\f$ for the others. The
 * modified direction is that of \f$D H D\f$ and \f$D g\f$, multiplied by
 * \f$D\f$. It is scaled down so that \f$|d_i| / D_{ii}\f$ is at most the
 * growing bound for a coordinate without a bound of its own, and \f$|d_i|\f$ at
 * most `max_modified_step` for the others. The bound grows after a step cut by
 * a coordinate of the first kind. The points then do not depend on the units of
 * these coordinates. If the eigendecomposition
 * fails, the direction falls back to \f$-g\f$ scaled down so that
 * \f$\max_i |d_i|\f$ is at most \f$1\f$.
 *
 * Every direction is then scaled down so that \f$\max_i |d_i|\f$ is at most
 * `max_step`, a maximum step length in the sense of Dennis and Schnabel (1996).
 * A direction is never lengthened. An objective that is a component_step_objective bounds single coordinates as well: the
 * whole direction is scaled, so that it stays a direction of descent.
 *
 * ### Line search and step
 *
 * The line search starts from step \f$1\f$ along \f$d\f$. When
 * \f$g^\top d = 0\f$ (at \f$g = 0\f$ on a saddle) and \f$d^\top H d < 0\f$ on a
 * non-Newton direction, the method switches to a second-order backtracking
 * search: it halves the step \f$s\f$ starting from \f$1\f$ until
 * \f[
 *   f(x + s d) - f(x) \le \tfrac{1}{2} c_1 s^2 d^\top H d,
 * \f]
 * where \f$c_1\f$ is `line_search.sufficient_decrease`, within
 * `line_search.max_evaluations` value evaluations (Moré and Sorensen, 1979).
 * After an accepted step, one evaluation of value, gradient, and curvature is
 * performed at the new point.
 *
 * ### Stationarity and stopping
 *
 * At the start (iteration 0) and at every new point, the method computes the
 * decrement \f$\tfrac{1}{2} g^\top H^{-1} g\f$, as defined in the "Report and
 * status" section of \ref optimizers "the optimizers page". Where \f$H\f$ has
 * no Cholesky factor, the decrement is quiet NaN, so that no point with an
 * indefinite or singular \f$H\f$ is declared converged by the decrement rule.
 * The stopping rule is queried at iteration 0 (without a previous point) and at
 * every new point.
 *
 * ### Settings
 *
 * The table lists the public members, their defaults, and what they control.
 *
 * | Member | Default | Effect |
 * |---|---|---|
 * | `stop_rule` | `decrement_stop_rule{}` | Stopping rule queried at the start and at each new point |
 * | `line_search` | `armijo_line_search{}` | Line search invoked from step \f$1\f$ along each direction |
 * | `max_iterations` | \f$200\f$ | Maximum number of iterations |
 * | `max_value_evaluations` | \f$10^5\f$ | Value-evaluation budget checked before each step |
 * | `max_step` | \f$+\infty\f$ | Upper bound on \f$\max_i \lvert d_i \rvert\f$ for any search direction |
 * | `eigen_floor` | \f$10^{-8}\f$ | Relative eigenvalue floor \f$\eta\f$ when \f$H\f$ has no Cholesky factor |
 * | `max_modified_step` | \f$1\f$ | Starting and smallest bound on \f$\max_i \lvert d_i \rvert\f$ for an eigenvalue-modified direction |
 * | `modified_step_growth` | \f$4\f$ | Factor of that bound after a step cut to it and accepted whole; \f$1\f$ keeps the bound fixed |
 * | `trace` | empty | Optional `optimizer_trace` callback called at every new point with value, gradient, decrement, and accepted step length |
 *
 * Measured with gcc on one thread and the default decrement tolerance
 * \f$10^{-6}\f$, setting `max_step` to \f$5\f$ or to
 * \f$10^3 \max(1, \max_i |x_{0,i}|)\f$ ends Brown badly scaled on the budget
 * of 200 iterations, and \f$5\f$ costs Wood 58 iterations instead of 41. With
 * the default bound against no bound, Beale takes 6 iterations
 * against 14, helical valley 14 against 21, Wood 41 against 57, Rosenbrock from
 * \f$(0, 1)\f$ 2 against 22, and Brown badly scaled 12 against 5. On Brown
 * badly scaled, the first step reaches a point where \f$H\f$ is indefinite, and
 * with the bound fixed at \f$1\f$ (`modified_step_growth` equal to \f$1\f$) the run takes 184 iterations.
 *
 * ### Report and statuses
 *
 * A run ends with one of the following statuses from
 * \ref optimizers "the optimizers page":
 * - `optimizer_status::start_not_admissible` is returned when \f$f(x_0)\f$ is
 *   not finite.
 * - `optimizer_status::converged`,
 *   `optimizer_status::converged_at_resolution`, and
 *   `optimizer_status::stopped_on_change` are returned directly from `stop_rule`.
 * - `optimizer_status::iteration_budget` is returned when `max_iterations` is
 *   reached.
 * - `optimizer_status::evaluation_budget` is returned when `value_evaluations`
 *   reaches `max_value_evaluations` before a step, so a run can exceed the
 *   budget by at most the evaluations of one step.
 * - `optimizer_status::stalled` is returned when the line search fails with
 *   `line_search_outcome::step_below_rounding`, meaning the trial step no
 *   longer moves \f$x\f$.
 * - `optimizer_status::line_search_failed` is returned on any other failure of
 *   the line search, such as exhausting its evaluation budget or receiving a
 *   direction that is not a descent direction without negative curvature to
 *   follow.
 *
 * In `optimizer_report`, `final_factorization` records the Cholesky
 * factorization outcome at the last point.
 *
 * ### Cost and measured behaviour
 *
 * Each iteration performs one evaluation of value, gradient, and curvature, one
 * Cholesky factorization (\f$O(n^3)\f$), one symmetric eigendecomposition
 * (\f$O(n^3)\f$, with a larger constant) only when the factorization fails, and
 * the value evaluations of the line search. Measured with gcc on one thread and
 * the default decrement tolerance \f$10^{-6}\f$, extended Rosenbrock with
 * \f$n = 100\f$ takes 23 iterations and 1529 microseconds per run.
 *
 * In the same gcc measurements and the test suite, quadratics of dimension
 * \f$n = 10\f$ with condition number \f$\kappa\f$ from \f$10^2\f$ to
 * \f$10^{12}\f$ converge in one iteration (the tests allow at most 2). On
 * \f$x_1^2 + x_2^4 / 4 - x_2^2 / 2\f$, the method converges in one iteration
 * from \f$(1, 0)\f$ by the negative-curvature step, and also reaches a minimum
 * from the saddle \f$(0, 0)\f$ itself by the second-order search. Rosenbrock
 * from \f$(0, 1)\f$, where \f$H\f$ is indefinite, converges in 2 iterations,
 * and Brown badly scaled converges in 12 iterations under the default growing
 * bound. A refused trial value is backtracked and the run converges: on
 * \f$x - \log x\f$ from \f$10\f$, the first Newton step goes to \f$-80\f$ and
 * is shortened by the line search.
 *
 * ### Example
 *
 * The function below sets `max_step` and `line_search.max_evaluations`, calls
 * minimize() on any `curvature_objective` `f` from `x0`, checks
 * optimizer_succeeded(), and reads `decrement` and `final_factorization`. See
 * \ref optimizers_second_order for a complete objective definition.
 *
 * ```cpp
 * #include <laplace/optimizers/minimize.hpp>
 * #include <laplace/optimizers/newton.hpp>
 *
 * template <laplace::optimizers::curvature_objective O>
 * bool solve_with_newton(O& f, const laplace::optimizers::optimizer_point& x0) {
 *   laplace::optimizers::newton_optimizer<> opt;
 *   opt.max_step = 10.0;
 *   opt.line_search.max_evaluations = 40;
 *   const laplace::optimizers::optimizer_report report =
 *       laplace::optimizers::minimize(opt, f, x0);
 *   const double dec = report.decrement;
 *   const auto fact = report.final_factorization;
 *   return laplace::optimizers::optimizer_succeeded(report.status) &&
 *          fact == laplace::optimizers::curvature_factorization::positive_definite &&
 *          dec >= 0.0;
 * }
 * ```
 *
 * \tparam StopRule Stopping rule accepting the gradient, decrement, and
 *   previous point and value; `decrement_stop_rule` by default.
 * \tparam LineSearch Line search with the signature of `armijo_line_search`;
 *   `armijo_line_search` by default.
 * \see \ref optimizers_second_order, \ref optimizers, trust_region_optimizer, minimize()
 */
template <class StopRule = decrement_stop_rule, class LineSearch = armijo_line_search>
  requires stop_rule_for<StopRule, detail::second_order_provides>
struct newton_optimizer {
  /**
   * \ingroup optimizers_second_order
   * \brief Stopping rule instance queried at the start and at each new point.
   */
  StopRule stop_rule{};
  /**
   * \ingroup optimizers_second_order
   * \brief Line search instance invoked from step \f$1\f$ along each direction.
   */
  LineSearch line_search{};
  /**
   * \ingroup optimizers_second_order
   * \brief Maximum number of iterations before returning `optimizer_status::iteration_budget` (default 200).
   */
  int max_iterations = 200;
  /**
   * \ingroup optimizers_second_order
   * \brief Value-evaluation budget checked before each step, default \f$10^5\f$ (a run may exceed it by one search).
   */
  long max_value_evaluations = 100000;
  /**
   * \ingroup optimizers_second_order
   * \brief Maximum component magnitude allowed for any search direction (default \f$+\infty\f$, no bound).
   */
  // largest component of a step (max norm, in the units of x); infinity: no bound
  double max_step = std::numeric_limits<double>::infinity();
  /**
   * \ingroup optimizers_second_order
   * \brief Relative eigenvalue floor \f$\eta\f$ used when \f$H\f$ has no Cholesky factor (default \f$10^{-8}\f$).
   */
  // eigenvalues are floored at eigen_floor times the largest |eigenvalue|
  double eigen_floor = 1e-8;
  /**
   * \ingroup optimizers_second_order
   * \brief Maximum component magnitude allowed for an eigenvalue-modified direction at the start of a run, and the smallest value of that bound (default \f$1\f$).
   */
  // starting bound on the largest component of a direction from the eigen
  // route, whose length is set by the floor and not by the curvature
  double max_modified_step = 1.0;
  /**
   * \ingroup optimizers_second_order
   * \brief Factor of the bound on an eigenvalue-modified direction after a bounded step accepted whole (default \f$4\f$; \f$1\f$ keeps the bound at `max_modified_step`).
   */
  // the bound in use starts at max_modified_step in every run, is multiplied by
  // this factor after a step cut to it and accepted at s = 1, and by s after a
  // step of the eigen route accepted at s < 1, never below max_modified_step
  double modified_step_growth = 4.0;
  /**
   * \ingroup optimizers_second_order
   * \brief Sparse curvature: relative lower bound \f$\delta / \gamma\f$, \f$\gamma = \max_j |H_{jj}|\f$, of the scale \f$D = \operatorname{diag}(\max(|H_{jj}|, \delta))\f$ of the shift, and the floor \f$H + \delta I\f$ through which the decrement is read after the shift (never a step) (default \f$10^{-8}\f$).
   */
  double sparse_floor = 1e-8;
  /**
   * \ingroup optimizers_second_order
   * \brief Sparse curvature: first \f$t\f$ of the scaled shift \f$H + t D\f$, \f$D = \operatorname{diag}(\max(|H_{jj}|, \delta))\f$ (default \f$10^{-6}\f$).
   */
  double sparse_shift_start = 1e-6;
  /**
   * \ingroup optimizers_second_order
   * \brief Sparse curvature: factor between two tries of the scaled shift (default \f$10\f$).
   */
  double sparse_shift_growth = 10.0;
  /**
   * \ingroup optimizers_second_order
   * \brief Multiple \f$m\f$ of \f$\varepsilon |f|\f$: a failed line search ends as `converged_at_resolution` when the
   * Newton decrement at \f$x\f$ is finite and at most \f$\max(\tau, m \varepsilon |f|)\f$, \f$\tau\f$ the stop rule's
   * tolerance (default \f$64\f$).
   */
  double stall_resolution_multiple = 64.0;
  /**
   * \ingroup optimizers_second_order
   * \brief Optional trace callback invoked at every new point with value, gradient, decrement, and accepted step length.
   */
  optimizer_trace trace;

  /**
   * \ingroup optimizers_second_order
   * \brief Minimizes `objective` starting from `x0` by Newton's method.
   *
   * Returns `optimizer_status::start_not_admissible` if \f$f(x_0)\f$ is not finite, `stalled` if the
   * line search fails with `step_below_rounding`, `line_search_failed` on any other search failure,
   * `converged_at_resolution` instead of either when the Newton decrement at \f$x\f$ is finite and at most
   * \f$\max(\tau, m \varepsilon |f|)\f$ (\f$m =\f$ `stall_resolution_multiple`),
   * `iteration_budget` or `evaluation_budget` on budget exhaustion, or the status from `stop_rule`.
   * Sets `decrement` to quiet NaN wherever \f$H\f$ has no Cholesky factor and records the last
   * factorization outcome in `final_factorization`.
   *
   * \tparam O Objective type satisfying `curvature_objective`.
   * \param objective Objective to minimize.
   * \param x0 Starting point \f$x_0 \in \mathbb{R}^n\f$.
   * \return Summary `optimizer_report` of the run.
   * \see \ref optimizers_second_order, minimize(), optimizer_report
   */
  template <curvature_objective O>
  optimizer_report run(O& objective, const optimizer_point& x0) const {
    const auto start = std::chrono::steady_clock::now();
    const int n = static_cast<int>(x0.extent(0));
    optimizer_report report;
    optimizer_vector x("x", n), g("g", n), d("d", n), x_trial("x_trial", n), x_previous("x_previous", n);
    optimizer_vector g_previous("g_previous", stoppable_objective<O> ? n : 0);  // to go back after a stop request
    typename O::curvature_type H("H", n, n);
    typename curvature_solver_for<typename O::curvature_type>::type solver(n);
    // the eigen route and the negative curvature search need the dense matrix
    constexpr bool dense = std::is_same_v<typename O::curvature_type, dense_curvature_matrix>;
    detail::eigen_modified_direction eigen(dense ? n : 0);
    // sparse only: the factor of H + delta I that certifies a decrement after the shift (header comment), and its
    // direction
    typename curvature_solver_for<typename O::curvature_type>::type certifier(dense ? 0 : n);
    optimizer_vector certified_direction("certified_direction", dense ? 0 : n);
    Kokkos::deep_copy(x, x0);

    double f = objective.value_gradient_curvature(x, g, H);
    ++report.value_evaluations, ++report.gradient_evaluations, ++report.curvature_evaluations;
    double f_previous = f, last_step = 0.0;
    if (!std::isfinite(f)) {
      report.status = detail::final_status(objective, optimizer_status::start_not_admissible);
      report.point = x, report.value = f, report.gradient = g;
      report.elapsed_seconds = detail::seconds_since(start);
      return report;
    }

    double modified_cap = max_modified_step;  // the bound in use on a direction of the eigen route
    for (int k = 0;; ++k) {
      // the Newton step and the decrement at x
      // the factor of H: the objective's own when it hands one over (factorized_curvature_objective)
      typename curvature_solver_for<typename O::curvature_type>::type* factor = nullptr;
      if constexpr (factorized_curvature_objective<O>) factor = objective.factorized_curvature();
      if (factor) {
        report.final_factorization = factor->last_factorization();
      } else {
        factor = &solver;
        report.final_factorization = solver.factorize(H);
      }
      bool factored = report.final_factorization == curvature_factorization::positive_definite, shifted = false,
           floor_factored = false;
      if constexpr (!dense) {
        // a sparse H without a factor: the step by the scaled shift, the decrement through H + delta I (header comment)
        if (!factored && report.final_factorization == curvature_factorization::not_positive_definite) {
          double gamma = 0.0;
          for (int j = 0; j < n; ++j) gamma = std::max(gamma, std::abs(H.values[std::size_t(H.col_ptr[j])]));
          const double delta = sparse_floor * gamma;
          floor_factored = delta > 0.0 && certifier.factorize_shifted(H, delta) == curvature_factorization::positive_definite;
          const auto repair = detail::sparse_floor_or_shift(solver, H, sparse_floor, sparse_shift_start, sparse_shift_growth, false);
          if (repair == detail::sparse_curvature_repair::shifted) ++report.shifted_iterations, shifted = true;
          if (repair != detail::sparse_curvature_repair::none) factor = &solver, factored = true;
        }
      }
      bool newton_step = factored && factor->newton_direction(g, d);
      double slope = newton_step ? detail::dot(g, d) : 0.0;
      newton_step = newton_step && slope <= 0.0;  // 0 only at g = 0
      // after the scaled shift the decrement is read through H + delta I, NaN when that has no factor
      double certified_slope = slope;
      bool certified = newton_step && !shifted;
      if constexpr (!dense) {
        if (newton_step && shifted && floor_factored) {
          if (certifier.newton_direction(g, certified_direction)) {
            certified_slope = detail::dot(g, certified_direction);
            certified = certified_slope <= 0.0;
            if (certified) ++report.floor_certified_iterations;
          }
        }
      }
      report.decrement = certified ? 0.5 * std::abs(certified_slope) : std::numeric_limits<double>::quiet_NaN();
      if (k > 0 && trace &&
          trace(optimizer_trace_point{k, x, f, g, report.decrement, last_step}) == optimizer_request::stop) {
        report.status = optimizer_status::stopped_by_request;
        break;
      }

      stop_rule_input in;
      in.iteration = k, in.value = f, in.point = x, in.gradient = g, in.decrement = report.decrement;
      in.has_previous = k > 0, in.previous_value = f_previous, in.previous_point = x_previous;
      const stop_verdict verdict = stop_rule.verdict(in);
      if (verdict != stop_verdict::none) {
        report.status = detail::status_from_verdict(verdict);
        break;
      }
      if (k >= max_iterations) {
        report.status = optimizer_status::iteration_budget;
        break;
      }
      if (report.value_evaluations >= max_value_evaluations) {
        report.status = optimizer_status::evaluation_budget;
        break;
      }

      bool eigen_step = false, at_modified_cap = false;
      if constexpr (dense && component_step_objective<O>)
        eigen_step = !newton_step && eigen.compute_in_own_units(objective, H, g, eigen_floor, max_modified_step, modified_cap, d, at_modified_cap);
      else if constexpr (dense)
        eigen_step = !newton_step && eigen.compute(H, g, eigen_floor, modified_cap, d);
      if (!newton_step && !eigen_step) {
        // no usable curvature: steepest descent with a largest component of 1
        for (int i = 0; i < n; ++i) d(i) = -g(i);
        detail::cap_largest_component(d, 1.0);
      }
      const double uncut = detail::max_abs(d);
      detail::cap_largest_component(d, max_step);
      if constexpr (component_step_objective<O>) {
        detail::cap_components(objective, d);
      }
      // cut to the bound of the eigen route, and not further by another one
      if constexpr (component_step_objective<O>) at_modified_cap = at_modified_cap && detail::max_abs(d) == uncut;
      else at_modified_cap = eigen_step && detail::max_abs(d) >= modified_cap * (1.0 - 1e-12);

      line_search_result s = line_search.search(objective, x, f, g, d, 1.0, x_trial);
      if constexpr (dense) {
        if (s.outcome == line_search_outcome::not_descent_direction && !newton_step) {
          const double curvature = detail::curvature_along(H, d);
          if (curvature < 0.0) {
            report.value_evaluations += s.value_evaluations;
            s = detail::negative_curvature_search(objective, x, f, d, curvature, line_search.sufficient_decrease,
                                                  line_search.max_evaluations, x_trial);
          }
        }
      }
      report.value_evaluations += s.value_evaluations;
      report.gradient_evaluations += s.gradient_evaluations;
      if (detail::stop_requested(objective)) {
        report.status = optimizer_status::stopped_by_request;
        break;
      }
      if (!s.accepted()) {
        report.status = s.outcome == line_search_outcome::step_below_rounding ? optimizer_status::stalled
                                                                               : optimizer_status::line_search_failed;
        // a converged point whose remaining decrease f cannot show (header comment)
        if (detail::converged_at_stall(stop_rule, stall_resolution_multiple, f, report.decrement))
          report.status = optimizer_status::converged_at_resolution;
        break;
      }

      Kokkos::deep_copy(x_previous, x);
      Kokkos::deep_copy(x, x_trial);
      f_previous = f;
      if constexpr (stoppable_objective<O>) Kokkos::deep_copy(g_previous, g);
      f = objective.value_gradient_curvature(x, g, H);
      ++report.value_evaluations, ++report.gradient_evaluations, ++report.curvature_evaluations;
      if (detail::stop_requested(objective)) {  // nothing is known at the new point: back to the last one
        Kokkos::deep_copy(x, x_previous);
        Kokkos::deep_copy(g, g_previous);
        f = f_previous;
        report.status = optimizer_status::stopped_by_request;
        break;
      }
      report.iterations = k + 1;
      last_step = s.step;
      if (at_modified_cap && s.step >= 1.0) modified_cap *= modified_step_growth;
      if (eigen_step && s.step < 1.0) modified_cap = std::max(max_modified_step, modified_cap * s.step);
    }

    report.point = x, report.value = f, report.gradient = g;
    report.elapsed_seconds = detail::seconds_since(start);
    return report;
  }
};

}  // namespace laplace::optimizers
