#pragma once

// Proximal Newton (note/optimizers.md, section 12, decisions 2-5), on a
// composite objective f = s + r whose smooth part s also gives its curvature H.
//
// At x, with g = grad s(x) and H = H(x), the step d solves the subproblem
//
//   min_d  q(d) = g'd + d'Hd/2 + r(x + d),
//
// inexactly, from d = 0. The inner solver is chosen from the kink geometry of
// the penalties (decision 3):
//
// - coordinate descent on the model when every block is separable with its
//   kinks on the coordinates (coordinate_composite_objective): coordinate j
//   moves to prox_{r_j / a_j}(z_j - (g_j + [H(z - x)]_j) / a_j) with a_j = H_jj,
//   keeping u = H(z - x) up to date, O(n) per coordinate. A coordinate whose
//   H_jj <= rho_j (a weakly convex penalty with too little curvature to make
//   its scalar problem convex) is damped to a_j = rho_j / rho_safety, Levenberg
//   on the diagonal (decision 5), and an unpenalized coordinate with
//   H_jj <= 0 to a small positive value; each damped update is counted in the
//   report (damped_coordinates);
// - otherwise FISTA on the model, with the fixed step 1/L, L the Gershgorin
//   bound max_i sum_j |H_ij| on the largest eigenvalue of H (and
//   L >= rho / rho_safety), and the gradient restart of O'Donoghue and Candes.
//
// Curvature that is not positive semidefinite (Giovanni, 2026-11-25): when H has
// no Cholesky factor, its eigendecomposition H = V diag(w) V' is taken, and when
// the smallest eigenvalue is below -floor, floor = eigen_floor max_i |w_i|, H is
// replaced by V diag(max(|w_i|, floor)) V', as newton_optimizer does. With an
// indefinite H the model g'd + d'Hd/2 + r(x + d) has no minimum for a penalty of
// linear growth, and the run ended at iteration 0 (a Gaussian with its scale
// modelled and a lasso on the location, prototipi/node_dispatch). A positive
// semidefinite singular H (a lasso with p > n) is left as it is: the penalty bounds
// the model there, and the free-block route below handles it. Everything after
// reads the corrected matrix; the iteration's decrement is NaN, so that no point
// where the observed H is indefinite is declared converged, and
// eigen_modified_iterations in the report counts these iterations. An infinite
// eigen_floor turns the correction off.
//
// Coordinates held at a kink (Giovanni, 2026-12-14, route A): before the correction
// above, and on the sparse route before the scaled shift below, the held set at x is
// taken (the test of the free-set route below at z = x: coordinate j sits at a kink
// and its smooth gradient lies inside the kink's subdifferential by a relative margin
// of sqrt(eps); for a lasso of rate c at 0, |g_j| (1 + sqrt(eps)) <= c). When it is not
// empty and H restricted to the other coordinates has a Cholesky factor, H is left as
// observed: the inner solve keeps the held coordinates at x_j, the inner measure and the
// decrement (1/2) d'Hd = (1/2) d_F'H_FF d_F read the restricted factor, and the decrement
// is defined. A point where it is 0 is a strict local minimum of s + r (H_FF positive
// definite, each held gradient strictly inside its kink). Counted in
// held_restricted_iterations. The full observed H was indefinite at every point of a
// Box-Cox response model with a lasso on a slope held at 0 (smallest eigenvalue -28
// through the held slope, +6.4 on the free block), and each corrected iteration's NaN
// decrement ran the fit to its budget. Needs coordinate access (the coordinate-descent
// route); an H that the floor stage repairs, and every H with a factor, are as before.
//
// The inner solve stops when its measure at the iterate z, (1/2) G'H^-1 G with
// G the model's proximal gradient mapping at z (step 1/L), is at most
// inner_fraction (default 0.01) times the current proximal Newton decrement
// (1/2) d'Hd, or after max_inner_sweeps sweeps or iterations; in that case the
// stop rule reads max(decrement, inner measure / inner_fraction). Either way a
// convergence verdict needs the inner measure below inner_fraction times the
// outer tolerance (decision 4).
//
// Stationarity (decision 4): the proximal Newton decrement (1/2) d'Hd, in the
// objective's units; it is the Newton decrement when r = 0 and is 0 exactly at
// the stationary points of s + r, kinks included. It is NaN when H restricted
// to the free coordinates (the unpenalized ones and the penalized ones not held
// at a kink at the subproblem's solution; all of them without coordinate
// access) has no Cholesky factor; then, when H is finite, it falls back to the
// measure of proximal_gradient_optimizer at x, (1/2) max(t, gamma_max) |G_t|^2
// (t = 1/L as below, gamma_max the largest secant ratio s's/s'y over the
// accepted steps), and the report's decrement_from_prox_mapping says that the
// decrement it gives was this measure (Giovanni, 2026-11-18). NaN only when H
// is not finite.
//
// A sparse curvature (sparse_curvature_matrix, Giovanni, 2026-11-27, plan 7.13
// step 3): the same algorithm on the lower triangle in compressed columns.
// Coordinate descent and FISTA read the columns of a full symmetric index built
// from it once per pattern; the free-coordinate factor is a sparse factorization
// of the principal submatrix, analysed again only when the free set changes.
// There is no eigendecomposition: when H has no factor, the rule takes
// H + delta I, delta = sparse_floor gamma (gamma = max_j |H_jj|), and when that has
// none either H + t D, D = diag(max(|H_jj|, delta)), for t = sparse_shift_start
// multiplied by sparse_shift_growth until the factorization succeeds (a shift
// scaled by each coordinate's own curvature, as Marquardt's; an identity shift
// set by gamma was hundreds of times what the coordinates with few rows needed,
// and stalled the group lasso). The matrix taken is written into H; the
// decrement stays defined after the floor (a singular positive semidefinite H,
// which the eigenvalue correction leaves as it is) and is NaN after the scaled shift (the
// observed H was indefinite). Measured in note/engine/step3_curvature.md. The dense
// route takes the same floor when H has no factor and the eigenvalue correction
// does not apply (Giovanni, 2026-11-28): without it the decrement fell back to the
// measure of the prox mapping, 4 to 12 eps |f| at a converged point, and 21 of 1000
// CUDA runs of a group lasso stalled there (0 with the floor; section 19).
//
// The step x + s d is accepted on Armijo's condition on the full objective
// (Lee, Sun and Saunders 2014),
//
//   f(x + s d) - f(x) <= c1 s Delta,   Delta = g'd + r(x + d) - r(x) < 0,
//
// halving s from 1. A failed search ends the run: "stalled" when the step fell
// below the rounding of x, "line search failed" otherwise, unless the decrement
// of the model at x, through a factor of the curvature used (never the measure
// of the prox mapping that replaces it without one), is finite and at most
// max(tolerance, m eps |f|), m =
// stall_resolution_multiple (64): then x is converged to the resolution of f and
// the run ends "converged at resolution" (Giovanni, 2026-11-28). Near a solution
// whose H is nearly singular, whether H factors depends on the last bits of the
// sums, which change with the thread count and from run to run on a GPU; where it
// factors, the inner measure read through that factor kept a floor of 4e-14 to
// 7e-11 that missed its target inner_fraction |d'Hd / 2|, the stop rule read it
// in place of a decrement of 1e-25 to 8e-15, and the inner point was no better than
// x; elsewhere the decrement ended at 1.0 to 1.44 eps |f|, above the stop rule's
// resolution. Both stalled at a converged point: 80 of 1200 CUDA runs of two
// location-scale models with a lasso or a group lasso, 11 of 80 fits on one
// thread; 0 and 0 with m = 4 (note/engine/step3_curvature.md, section 19).
//
// Per-coordinate weak-convexity constant: when a diagonal map scales penalized
// coordinates differently (for example, columns in different units), each
// coordinate's weak-convexity constant rho_j is its own rather than the largest
// over the block, so a coordinate with a small weight is not damped to the
// curvature of the largest one.
//
// Elimination of unpenalized coordinates from the coordinate-descent model:
// when there are unpenalized coordinates F and their principal block H_FF is
// positive definite, they are eliminated from the quadratic subproblem through
// the Schur complement S = H_PP - H_PF H_FF^-1 H_FP and reduced gradient
// g_P - H_PF H_FF^-1 g_F over the active penalized coordinates P. Each sweep
// updates P using S_cc (floored at a small multiple of H_jj to guard against
// cancellation when a column is aliased with F) and solves for z_F at its end.
// Without elimination, unpenalized coordinates such as an intercept coupled to
// uncentered or differently scaled columns slowed cyclic coordinate descent to
// the 1000 sweeps limit.
//
// Per-coordinate step in the inner measure: under coordinate descent, the
// model's gradient mapping uses each coordinate's own step t_j = 1 / a_j from
// its damped diagonal curvature instead of the common Gershgorin step 1 / L,
// and any diagonal fallback sums (1/2) t_j G_j^2. With columns in different
// units, a single 1 / L is dominated by the largest column and mis-scales the
// gradient mapping of the others.
//
// Early stop of the inner solve: when H (or its free restriction) is positive
// definite and not eigenvalue-modified, the inner solve also ends when the stop
// rule already accepts x with decrement max((1/2) d'Hd, inner_measure /
// inner_fraction) and has_previous false. A run starting at a minimum has a
// decrement of the size of rounding and would otherwise spend all 1000 sweeps
// chasing a fraction of rounding; with kappa = inner_fraction, the decrement of
// the exact solution of the model is at most (1 + sqrt(kappa))^2 times the
// tolerance, the same bound as when the target is met.

#include "laplace/dense/dense.hpp"
#include "laplace/optimizers/dense_curvature_solver.hpp"
#include "laplace/optimizers/line_search.hpp"
#include "laplace/optimizers/minimize.hpp"
#include "laplace/optimizers/objective.hpp"
#include "laplace/optimizers/proximal_gradient.hpp"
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
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::optimizers {

/**
 * \ingroup optimizers_proximal
 * \brief Composite objective exposing block coordinate ranges, separability, and single-coordinate proximal maps.
 *
 * Refines `composite_objective` with `nonsmooth_block_range(b)` (returning `(offset, length)` of block \f$b\f$),
 * `nonsmooth_block_separable(b)` (reporting whether coordinate proximal operators decouple), and
 * `nonsmooth_coordinate_prox(b, j, vj, t)` (evaluating coordinate \f$j\f$ of block \f$b\f$'s proximal operator with step \f$t\f$).
 * Used by `proximal_newton_optimizer` when solving subproblems by coordinate descent.
 *
 * \tparam O Objective type.
 * \see \ref optimizers_proximal, penalized_objective, proximal_newton_optimizer
 */
template <class O>
concept coordinate_composite_objective =
    composite_objective<O> && requires(O& objective, int b, int j, double v, double t) {
      { objective.nonsmooth_block_range(b) } -> std::convertible_to<std::pair<int, int>>;
      { objective.nonsmooth_block_separable(b) } -> std::convertible_to<bool>;
      { objective.nonsmooth_coordinate_prox(b, j, v, t) } -> std::convertible_to<double>;
    };

/**
 * \ingroup optimizers_proximal
 * \brief Choice of inner solver for the proximal Newton quadratic subproblem.
 *
 * Values:
 * - `automatic`: uses coordinate descent when the objective models `coordinate_composite_objective` and every block is separable, and FISTA on the quadratic model otherwise.
 * - `coordinate_descent`: forces cyclic coordinate descent on the quadratic model (requires `coordinate_composite_objective` with separable blocks).
 * - `proximal_gradient`: forces FISTA on the quadratic model.
 *
 * \see \ref optimizers_proximal, proximal_newton_optimizer, coordinate_composite_objective
 */
enum class proximal_newton_inner_solver { automatic, coordinate_descent, proximal_gradient };

namespace detail {

// What proximal Newton gives a stop rule.
inline constexpr unsigned proximal_newton_provides = stop_needs_decrement | stop_needs_previous;

// d'Hd / 2 for d = z - x, from u = H(z - x)
inline double half_curvature(const optimizer_point& z, const optimizer_point& x, const optimizer_point& u) {
  double s = 0.0;
  for (std::size_t i = 0; i < x.extent(0); ++i) s += (z(i) - x(i)) * u(i);
  return 0.5 * s;
}

}  // namespace detail

/**
 * \ingroup optimizers_proximal
 * \brief Proximal Newton optimizer with an inexact quadratic subproblem solve and Armijo backtracking on the full objective.
 *
 * Minimizes \f$f(x) = s(x) + r(x)\f$ for an objective satisfying `composite_objective` and `curvature_objective`
 * with `dense_curvature_matrix`. At \f$x\f$ with \f$g = \nabla s(x)\f$ and \f$H = H(x)\f$, the step \f$d\f$
 * inexactly solves \f$\min_d g^\top d + \frac{1}{2} d^\top H d + r(x + d)\f$ from \f$d = 0\f$ (Lee, Sun and Saunders, 2014).
 *
 * Depending on `inner_solver` (default `automatic`), the subproblem is solved by cyclic coordinate descent
 * or by FISTA on the model with step \f$1/L\f$ (Gershgorin bound \f$L = \max_i \sum_j |H_{ij}|\f$, at least
 * \f$\rho / \f$`rho_safety`) and gradient restart. Under coordinate descent, when there are unpenalized
 * coordinates \f$F\f$ and their principal block \f$H_{FF}\f$ is positive definite, they are eliminated from the
 * subproblem via the Schur complement \f$S = H_{PP} - H_{PF} H_{FF}^{-1} H_{FP}\f$: each sweep updates the active
 * penalized coordinates \f$P\f$ using \f$S_{cc}\f$ (floored at a small multiple of \f$H_{jj}\f$, damping when at
 * most \f$\rho_j\f$ to \f$\max(\rho_j / \f$`rho_safety`, floor)) and solves for \f$z_F\f$ at the end of the sweep;
 * otherwise each sweep updates all coordinates in \f$O(n)\f$ operations per coordinate using \f$H_{jj}\f$ (damping
 * penalized coordinates with \f$H_{jj} \le \rho_j\f$ to \f$\max(\rho_j / \f$`rho_safety`, floor) and unpenalized
 * ones with \f$H_{jj} \le 0\f$ to that floor). Every damped update is counted in `optimizer_report::damped_coordinates`.
 * The inner solve stops when \f$\frac{1}{2} G^\top H^{-1} G\f$ (using the Cholesky factor of \f$H\f$, or of \f$H\f$
 * restricted to the free coordinates, or the diagonal fallback \f$\frac{1}{2}\sum_j t_j G_j^2\f$ when neither
 * exists; \f$G\f$ uses each coordinate's own step \f$t_j = 1 / a_j\f$ from its damped diagonal curvature under
 * coordinate descent and the common step \f$t_j = 1/L\f$ under FISTA) is at most `inner_fraction` (default
 * \f$0.01\f$) times \f$\frac{1}{2} d^\top H d\f$, or (when \f$H\f$ or its free restriction is positive definite and
 * not eigenvalue-modified) when `stop_rule` already accepts \f$x\f$ with decrement
 * \f$\max(\frac{1}{2} d^\top H d, \delta_{\mathrm{in}} / \kappa_{\mathrm{in}})\f$ and no previous-iterate
 * information (bounding the exact model decrement by \f$(1 + \sqrt{\kappa_{\mathrm{in}}})^2\f$ times the
 * tolerance), or after `max_inner_sweeps` (default \f$1000\f$) sweeps or iterations.
 *
 * Stationarity is the proximal Newton decrement \f$\delta = \frac{1}{2} d^\top H d\f$ in the objective's units.
 * When the Cholesky factorization of \f$H\f$ fails and its smallest eigenvalue is below \f$-\eta\max_i|w_i|\f$
 * from \f$H = V\operatorname{diag}(w)V^\top\f$ (\f$\eta =\f$ `eigen_floor`, default \f$10^{-8}\f$; infinite disables),
 * under coordinate descent `run()` first tests which penalized coordinates are held at a kink at \f$x\f$ (those whose
 * scalar proximal operator returns \f$x_j\f$ for targets \f$x_j - g_j / a_j\f$ shifted by \f$\sqrt{\varepsilon}\f$ of
 * their size to both sides, with \f$a_j = H_{jj}\f$ damped when \f$H_{jj} \le \rho_j\f$; \f$|g_j|(1 + \sqrt{\varepsilon}) \le \zeta\f$
 * for a lasso of rate \f$\zeta\f$ at \f$x_j = 0\f$). If at least one coordinate is held and either the free set \f$F\f$ is
 * empty or \f$H_{FF}\f$ has a Cholesky factor (or a sparse \f$L D L^\top\f$ factor on `sparse_curvature_matrix`, where
 * this check sits between \f$H + \delta I\f$ and the scaled shift), \f$H\f$ is left as observed: the inner sweep keeps
 * held coordinates at \f$x_j\f$, the inner measure reads \f$\frac{1}{2} G_F^\top H_{FF}^{-1} G_F\f$, `decrement` is
 * \f$\frac{1}{2} d_F^\top H_{FF} d_F\f$, `final_factorization` is `positive_definite`,
 * `optimizer_report::held_restricted_iterations` is incremented, and \f$\delta = 0\f$ certifies a strict local minimum.
 * Otherwise, \f$H\f$ is replaced by \f$V\operatorname{diag}(\max(|w_i|, \eta\max_k|w_k|))V^\top\f$ while leaving positive semidefinite
 * singular matrices untouched; corrected iterations report quiet NaN `decrement`, keep the observed `final_factorization`,
 * and increment `optimizer_report::eigen_modified_iterations`.
 * When \f$H\f$ restricted to the free coordinates (those not held at a kink) has no Cholesky factor and \f$H\f$ is finite,
 * \f$\delta\f$ falls back to the `proximal_gradient_optimizer` measure at the outer point \f$x\f$,
 * \f$\frac{1}{2}\max(t, \gamma_{\max})\lVert G_t\rVert^2\f$, where \f$G_t = (x - \operatorname{prox}_{t r}(x - t\nabla s(x)))/t\f$,
 * \f$t = 1/L\f$ is the step of the inner model (Gershgorin bound, at least \f$\rho / \f$`rho_safety`), and
 * \f$\gamma_{\max}\f$ is the largest secant ratio \f$\delta_x^\top \delta_x / (\delta_x^\top \delta_g)\f$ (with
 * \f$\delta_x^\top \delta_g > 0\f$) over accepted steps for consecutive point and gradient differences \f$\delta_x\f$ and
 * \f$\delta_g\f$. Then `optimizer_report::decrement_from_prox_mapping` is `true`; outside corrected iterations, \f$\delta\f$ is
 * quiet NaN only when \f$H\f$ is not finite.
 * If the inner solve misses its target, `stop_rule` receives \f$\max(\delta, \delta_{\mathrm{in}} / \kappa_{\mathrm{in}})\f$
 * where \f$\delta_{\mathrm{in}}\f$ is the last inner measure and \f$\kappa_{\mathrm{in}}\f$ is `inner_fraction`.
 * The step \f$x + \alpha d\f$ uses Armijo backtracking \f$f(x + \alpha d) - f(x) \le c_1 \alpha (g^\top d + r(x + d) - r(x))\f$
 * with \f$c_1 =\f$ `sufficient_decrease` (default \f$10^{-4}\f$), halving \f$\alpha\f$ from \f$1\f$ up to `max_backtracks`
 * (default \f$60\f$) times.
 *
 * Possible `optimizer_report::status` values are `converged`, `converged_at_resolution`, `stopped_on_change`,
 * `stalled` (step fell below rounding in \f$x\f$), `line_search_failed`, `iteration_budget` (`max_iterations`, default \f$200\f$),
 * `evaluation_budget` (`max_value_evaluations`, default \f$10^5\f$), and `start_not_admissible`. In `optimizer_report`,
 * `gradient` is \f$\nabla s\f$ at `point`, `final_factorization` is the last factorization of the observed \f$H\f$ or its free
 * restriction, `damped_coordinates` counts damped coordinate updates, `eigen_modified_iterations` counts
 * eigenvalue-corrected iterations, and `decrement_from_prox_mapping` marks the fallback measure.
 * See \ref optimizers_proximal for measured accuracy.
 *
 * \tparam StopRule Stopping rule requiring at most `stop_needs_decrement` and `stop_needs_previous` (`gradient_stop_rule` is rejected at compile time).
 * \see \ref optimizers_proximal, coordinate_composite_objective, proximal_newton_inner_solver, penalized_objective, proximal_gradient_optimizer
 */
template <class StopRule = decrement_stop_rule>
  requires stop_rule_for<StopRule, detail::proximal_newton_provides>
struct proximal_newton_optimizer {
  /// \brief Stopping rule (default `decrement_stop_rule{}`).
  StopRule stop_rule{};
  /// \brief Inner subproblem solver (default `proximal_newton_inner_solver::automatic`).
  proximal_newton_inner_solver inner_solver = proximal_newton_inner_solver::automatic;
  /// \brief Target ratio of the inner measure to \f$\frac{1}{2} d^\top H d\f$ (default \f$0.01\f$).
  double inner_fraction = 0.01;
  /// \brief Maximum sweeps of coordinate descent or iterations of FISTA per subproblem (default \f$1000\f$).
  int max_inner_sweeps = 1000;
  /// \brief Maximum outer iterations (default \f$200\f$).
  int max_iterations = 200;
  /// \brief Maximum evaluations of \f$s\f$ (default \f$100000\f$).
  long max_value_evaluations = 100000;
  /// \brief Armijo sufficient-decrease constant \f$c_1\f$ (default \f$10^{-4}\f$).
  double sufficient_decrease = 1e-4;
  /// \brief Maximum step halvings per Armijo line search (default \f$60\f$).
  int max_backtracks = 60;
  /// \brief Damping factor giving \f$a_j = \rho_j / \f$`rho_safety` and \f$L \ge \rho / \f$`rho_safety` (default \f$0.99\f$).
  double rho_safety = 0.99;
  /// \brief Relative eigenvalue floor \f$\eta\f$ for an indefinite \f$H\f$ (default \f$10^{-8}\f$; infinite turns the correction off).
  double eigen_floor = 1e-8;
  /// \brief Relative floor \f$\delta / \gamma\f$, \f$\gamma = \max_j |H_{jj}|\f$: on the sparse curvature the first stage of the rule for an \f$H\f$ without a factor, on the dense one the stage for an \f$H\f$ without a factor that the eigenvalue correction leaves (default \f$10^{-8}\f$; \f$0\f$ skips the stage).
  double sparse_floor = 1e-8;
  /// \brief Sparse curvature: first \f$t\f$ of the scaled shift \f$H + t D\f$, \f$D = \operatorname{diag}(\max(|H_{jj}|, \delta))\f$ (default \f$10^{-6}\f$).
  double sparse_shift_start = 1e-6;
  /// \brief Sparse curvature: factor between two tries of the scaled shift (default \f$10\f$).
  double sparse_shift_growth = 10.0;
  /// \brief Multiple \f$m\f$ of \f$\varepsilon |f|\f$: a line search that cannot move \f$x\f$ ends as `converged_at_resolution` when the
  /// model's decrement at \f$x\f$ is finite and at most \f$\max(\tau, m \varepsilon |f|)\f$, \f$\tau\f$ the stop rule's tolerance (default \f$64\f$).
  double stall_resolution_multiple = 64.0;
  /// \brief Optional per-iteration trace callback (default empty).
  optimizer_trace trace;

  /**
   * \brief Runs proximal Newton from `x0`.
   *
   * When the Cholesky factorization of \f$H\f$ fails and its smallest eigenvalue is below \f$-\eta\max_i|w_i|\f$
   * (\f$\eta =\f$ `eigen_floor`, infinite disables), under coordinate descent `run()` first checks for coordinates held at
   * a kink at \f$x\f$ (\ref optimizers_proximal_held): if at least one coordinate is held and the free block \f$H_{FF}\f$
   * is empty or has a factor, \f$H\f$ is left as observed, the held coordinates stay at \f$x_j\f$, `decrement` and the
   * inner measure read the restricted factor (`final_factorization` is `positive_definite`), and
   * `held_restricted_iterations` is incremented. Otherwise \f$H\f$ is replaced by its eigenvalue-corrected form
   * (on `sparse_curvature_matrix`, this restriction sits between \f$H + \delta I\f$ and the scaled shift); an \f$H\f$
   * without a factor that the correction leaves (positive semidefinite and singular, or without a decomposition) is
   * replaced by \f$H + \delta I\f$ (\f$\delta =\f$ `sparse_floor` \f$\max_j |H_{jj}|\f$) when that has a factor, counted in
   * `floored_iterations`. Corrected iterations report quiet NaN `decrement` and increment
   * `eigen_modified_iterations`.
   *
   * With a `sparse_curvature_matrix` curvature the same algorithm reads compressed columns, and an \f$H\f$ without a
   * factor is replaced by \f$H + \delta I\f$ (\f$\delta =\f$ `sparse_floor` \f$\gamma\f$), else by \f$H + t D\f$ with
   * \f$D = \operatorname{diag}(\max(|H_{jj}|, \delta))\f$ and \f$t\f$ from `sparse_shift_start` multiplied by
   * `sparse_shift_growth` until the factorization succeeds (header comment); the report counts these iterations in
   * `floored_iterations` and `shifted_iterations`, and `decrement` is quiet NaN after the scaled shift.
   *
   * A line search that finds no acceptable step ends the run as `stalled` or `line_search_failed`, unless the
   * decrement of the model at \f$x\f$, through a factor of the curvature used (not the measure of the prox mapping
   * that replaces it without one, `decrement_from_prox_mapping`), is finite and at most
   * \f$\max(\tau, m \varepsilon |f|)\f$ (\f$\tau\f$ the stop
   * rule's tolerance when it has one, \f$m =\f$ `stall_resolution_multiple`, \f$\varepsilon = 2^{-52}\f$): \f$x\f$ is then
   * converged to the resolution of \f$f\f$ and the status is `converged_at_resolution`.
   *
   * \tparam O Composite objective type satisfying `composite_objective` and `curvature_objective`, with a
   * `dense_curvature_matrix` or `sparse_curvature_matrix` curvature.
   * \param objective Composite objective \f$f = s + r\f$.
   * \param x0 Starting point \f$x_0\f$; \f$f(x_0)\f$ must be finite.
   * \return An `optimizer_report` with `decrement` equal to \f$\frac{1}{2} d^\top H d\f$ (quiet NaN on an eigenvalue-corrected iteration or when \f$H\f$ is not finite, and falling back to the `proximal_gradient_optimizer` measure at `point` when \f$H\f$ is finite, uncorrected, and the free curvature block lacks a Cholesky factor), `decrement_from_prox_mapping`, `gradient` equal to \f$\nabla s\f$ at `point`, `final_factorization`, `damped_coordinates`, and `eigen_modified_iterations`.
   *
   * Measured accuracy is documented on \ref optimizers_proximal.
   */
  template <class O>
    requires composite_objective<O> && curvature_objective<O> &&
             (std::same_as<typename O::curvature_type, dense_curvature_matrix> ||
              std::same_as<typename O::curvature_type, sparse_curvature_matrix>)
  optimizer_report run(O& objective, const optimizer_point& x0) const {
    using matrix_type = typename O::curvature_type;
    constexpr bool sparse = std::same_as<matrix_type, sparse_curvature_matrix>;
    const auto start = std::chrono::steady_clock::now();
    const int n = static_cast<int>(x0.extent(0));
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    optimizer_report report;
    optimizer_vector x("x", n), g("g", n), z("z", n), u("u", n), x_trial("x_trial", n), x_previous("x_previous", n),
        w("w", n), w_old("w_old", n), v("v", n), h("h", n), g_previous("g_previous", n), y("y", n);
    matrix_type H("H", n, n);
    typename curvature_solver_for<matrix_type>::type solver(n);
    Kokkos::View<double*, Kokkos::HostSpace> eigenvalues("eigenvalues", sparse ? 0 : n);
    dense_curvature_matrix eigenvectors("eigenvectors", sparse ? 0 : n, sparse ? 0 : n);
    Kokkos::deep_copy(x, x0);

    // A sparse H: the full symmetric columns, as positions in H.values (both triangles), built from the
    // lower triangle once per pattern (the pattern of the last index is kept and compared entry by entry,
    // O(nnz) per curvature); full_col_ptr is empty until the first curvature.
    std::vector<int> full_col_ptr, full_row, full_position, pattern_col_ptr, pattern_row;
    auto index_columns = [&]() {
      if constexpr (sparse) {
        if (pattern_col_ptr == H.col_ptr && pattern_row == H.row_idx) return;
        pattern_col_ptr = H.col_ptr, pattern_row = H.row_idx;
        std::vector<int> count(static_cast<std::size_t>(n) + 1, 0);
        for (int c = 0; c < n; ++c)
          for (int q = H.col_ptr[c]; q < H.col_ptr[c + 1]; ++q) {
            ++count[std::size_t(c) + 1];
            if (H.row_idx[q] != c) ++count[std::size_t(H.row_idx[q]) + 1];
          }
        for (int c = 0; c < n; ++c) count[std::size_t(c) + 1] += count[std::size_t(c)];
        full_col_ptr = count;
        full_row.assign(std::size_t(count[std::size_t(n)]), 0);
        full_position.assign(std::size_t(count[std::size_t(n)]), 0);
        for (int c = 0; c < n; ++c)
          for (int q = H.col_ptr[c]; q < H.col_ptr[c + 1]; ++q) {
            const int r = H.row_idx[q];
            full_row[std::size_t(count[std::size_t(c)])] = r, full_position[std::size_t(count[std::size_t(c)]++)] = q;
            if (r != c) full_row[std::size_t(count[std::size_t(r)])] = c, full_position[std::size_t(count[std::size_t(r)]++)] = q;
          }
      }
    };
    // H_jj, and f(i, H_ij) over the entries of column j (all n rows for a dense H)
    auto diagonal = [&](int j) {
      if constexpr (sparse) return H.values[std::size_t(H.col_ptr[j])];
      else return H(j, j);
    };
    auto for_column = [&](int j, auto&& f) {
      if constexpr (sparse) {
        for (int q = full_col_ptr[std::size_t(j)]; q < full_col_ptr[std::size_t(j) + 1]; ++q)
          f(full_row[std::size_t(q)], H.values[std::size_t(full_position[std::size_t(q)])]);
      } else {
        for (int i = 0; i < n; ++i) f(i, H(i, j));
      }
    };
    // out = H (a - x)
    auto product = [&](const optimizer_point& a, const optimizer_vector& out) {
      if constexpr (sparse) {
        for (int i = 0; i < n; ++i) out(i) = 0.0;
        for (int j = 0; j < n; ++j) {
          const double aj = a(j) - x(j);
          if (aj != 0.0) for_column(j, [&](int i, double hij) { out(i) += hij * aj; });
        }
      } else {
        for (int i = 0; i < n; ++i) {
          double s = 0.0;
          for (int j = 0; j < n; ++j) s += H(i, j) * (a(j) - x(j));
          out(i) = s;
        }
      }
    };

    // block of each coordinate (-1: unpenalized), its offset in the block, its rho
    std::vector<int> block(static_cast<std::size_t>(n), -1), local(static_cast<std::size_t>(n), 0);
    std::vector<double> rho_of(static_cast<std::size_t>(n), 0.0), a_of(static_cast<std::size_t>(n), 1.0);
    bool separable = false;
    if constexpr (coordinate_composite_objective<O>) {
      separable = true;
      for (int b = 0; b < objective.nonsmooth_block_count(); ++b) {
        const auto [offset, length] = objective.nonsmooth_block_range(b);
        const double rho_b = objective.weak_convexity_constant(b);
        separable = separable && objective.nonsmooth_block_separable(b);
        for (int j = offset; j < offset + length; ++j)
          block[std::size_t(j)] = b, local[std::size_t(j)] = j - offset, rho_of[std::size_t(j)] = rho_b;
      }
    }
    const bool use_cd = inner_solver == proximal_newton_inner_solver::coordinate_descent ||
                        (inner_solver == proximal_newton_inner_solver::automatic && separable);
    const double rho = detail::largest_weak_convexity(objective);

    // unpenalized coordinates (block < 0, increasing; fixed for the run) and their solver,
    // built once with its size so that any symbolic analysis is done once
    std::vector<int> unpenalized, unpenalized_pos(static_cast<std::size_t>(n), -1);
    for (int j = 0; j < n; ++j)
      if (block[std::size_t(j)] < 0) {
        unpenalized_pos[std::size_t(j)] = static_cast<int>(unpenalized.size());
        unpenalized.push_back(j);
      }
    std::optional<typename curvature_solver_for<matrix_type>::type> unpenalized_solver;
    if (use_cd && !unpenalized.empty()) unpenalized_solver.emplace(static_cast<int>(unpenalized.size()));
    // principal submatrix H_{set, set} (set increasing; lower triangle in CSC when sparse)
    auto principal_block = [&](const std::vector<int>& set, matrix_type& B) {
      const int m = static_cast<int>(set.size());
      if constexpr (sparse) {
        std::vector<int> position(static_cast<std::size_t>(n), -1);
        for (int r = 0; r < m; ++r) position[std::size_t(set[std::size_t(r)])] = r;
        B.n = m;
        B.col_ptr.assign(std::size_t(m) + 1, 0);
        B.row_idx.clear(), B.values.clear();
        for (int c = 0; c < m; ++c) {
          const int j = set[std::size_t(c)];
          for (int q = H.col_ptr[j]; q < H.col_ptr[j + 1]; ++q)
            if (position[std::size_t(H.row_idx[q])] >= 0) {
              B.row_idx.push_back(position[std::size_t(H.row_idx[q])]);
              B.values.push_back(H.values[std::size_t(q)]);
            }
          B.col_ptr[std::size_t(c) + 1] = static_cast<int>(B.row_idx.size());
        }
      } else {
        for (int c = 0; c < m; ++c)
          for (int r = 0; r < m; ++r) B(r, c) = H(set[std::size_t(r)], set[std::size_t(c)]);
      }
    };

    double s_x = objective.value_gradient_curvature(x, g, H);
    ++report.value_evaluations, ++report.gradient_evaluations, ++report.curvature_evaluations;
    index_columns();
    double r_x = objective.nonsmooth_value(x);
    double f = s_x + r_x, f_previous = f, last_step = 0.0;
    // a sparse H: the factor of the free block, kept while the free set does not change (on a dense H
    // these are placeholders, so that a dense run does not need Laplace::sparse)
    std::vector<int> free_previous;
    std::conditional_t<sparse, std::optional<sparse_curvature_solver>, int> sparse_free_solver{};
    std::conditional_t<sparse, sparse_curvature_matrix, int> H_free_sparse{};
    // the largest secant ratio s's / s'y over the accepted steps, for the fallback measure
    double gamma_max = 0.0;
    auto finish = [&](optimizer_status status) {
      report.status = detail::final_status(objective, status);
      report.point = x, report.value = f, report.gradient = g;
      report.elapsed_seconds = detail::proximal_seconds_since(start);
      return report;
    };
    if (!std::isfinite(f)) return finish(optimizer_status::start_not_admissible);

    for (int k = 0;; ++k) {
      // Without a Cholesky factor of H, the factor of H restricted to the free
      // coordinates at z: the unpenalized ones and the penalized ones not held at
      // a kink (Giovanni, 2026-11-18). Coordinate j is held when its scalar prox
      // returns z_j for targets on both sides of z_j - (g_j + u_j) / a_j,
      // perturbed by sqrt(eps) of their size: it lies inside the set that the prox
      // maps to the kink. A lasso with p > n has a singular X'X but a positive
      // definite block on its support. Needs coordinate access and a sweep of
      // coordinate descent (a_j); otherwise every coordinate is free.
      std::vector<int> free;
      std::optional<typename curvature_solver_for<dense_curvature_matrix>::type> free_solver;
      auto compute_free = [&]() {
        free.clear();
        for (int j = 0; j < n; ++j) {
          bool held = false;
          if constexpr (coordinate_composite_objective<O>) {
            const int b = block[std::size_t(j)];
            if (use_cd && b >= 0) {
              const double a = a_of[std::size_t(j)], target = z(j) - (g(j) + u(j)) / a;
              const double delta = std::sqrt(std::numeric_limits<double>::epsilon()) * (std::abs(target) + std::abs(z(j))) +
                                   std::numeric_limits<double>::min();
              const int jl = local[std::size_t(j)];
              held = objective.nonsmooth_coordinate_prox(b, jl, target + delta, 1.0 / a) == z(j) &&
                     objective.nonsmooth_coordinate_prox(b, jl, target - delta, 1.0 / a) == z(j);
            }
          }
          if (!held) free.push_back(j);
        }
      };
      auto factor_free = [&]() {
        const int m = static_cast<int>(free.size());
        if constexpr (sparse) {
          // the principal submatrix in the lower-triangle layout (diagonal first, rows sorted, as in H);
          // a new solver, and so a new symbolic analysis, only when the free set changed
          principal_block(free, H_free_sparse);
          if (!sparse_free_solver || free != free_previous) sparse_free_solver.emplace(m), free_previous = free;
          return sparse_free_solver->factorize(H_free_sparse);
        } else {
          dense_curvature_matrix H_free("H_free", m, m);
          principal_block(free, H_free);
          free_solver.emplace(m);
          return free_solver->factorize(H_free);
        }
      };
      auto factorize_free = [&]() {
        compute_free();
        return factor_free();
      };
      // the floor and the curvature of coordinate j in a sweep: a, unless the coordinate alone is not strongly convex with it
      double curvature_floor = std::numeric_limits<double>::min();
      auto set_floor = [&]() {
        double diag_max = 0.0;
        for (int j = 0; j < n; ++j) diag_max = std::max(diag_max, std::abs(diagonal(j)));
        curvature_floor = std::max(1e-8 * diag_max, std::numeric_limits<double>::min());
      };
      auto damped = [&](int j, double a) {
        if (block[std::size_t(j)] >= 0 && a <= rho_of[std::size_t(j)])
          return std::max(rho_of[std::size_t(j)] / rho_safety, curvature_floor);
        if (block[std::size_t(j)] < 0 && !(a > 0.0)) return curvature_floor;
        return a;
      };
      // An indefinite H whose restriction to the coordinates not held at x has a factor (route A,
      // Giovanni, 2026-12-14): the held set is the one above at z = x, u = 0, with each coordinate's
      // curvature a_j as the sweep damps it; the step then keeps the held coordinates and its model, the
      // decrement and the inner measure read the restricted factor. Tried only where the rule below would
      // correct an indefinite H (the eigenvalue correction, the scaled shift), so every other iteration
      // is as before (header comment).
      bool restricted = false;
      std::vector<char> held_mask;
      auto try_restrict = [&]() {
        if (!use_cd) return false;
        set_floor();
        Kokkos::deep_copy(z, x);
        for (int i = 0; i < n; ++i) u(i) = 0.0;
        for (int j = 0; j < n; ++j) a_of[std::size_t(j)] = damped(j, diagonal(j));
        compute_free();
        if (static_cast<int>(free.size()) == n) return false;
        if (!free.empty() && factor_free() != curvature_factorization::positive_definite) return false;
        held_mask.assign(static_cast<std::size_t>(n), 1);
        for (int j : free) held_mask[std::size_t(j)] = 0;
        ++report.held_restricted_iterations;
        return true;
      };
      report.final_factorization = solver.factorize(H);
      // an indefinite H gets its eigenvalues corrected (header comment); the report
      // keeps the factorization of the observed H
      bool eigen_modified = false;  // dense: eigenvalues corrected; sparse: the scaled shift
      bool floored = false;         // sparse: H + delta I
      if constexpr (!sparse) {
        if (report.final_factorization == curvature_factorization::not_positive_definite && std::isfinite(eigen_floor) &&
            laplace::dense::symmetric_eigen_decomposition(H, eigenvalues, eigenvectors).success) {
          const double w_abs = std::max(std::abs(eigenvalues(0)), std::abs(eigenvalues(n - 1)));
          const double floor = std::max(eigen_floor * w_abs, std::numeric_limits<double>::min());
          if (eigenvalues(0) < -floor && !(restricted = try_restrict())) {
            eigen_modified = true;
            ++report.eigen_modified_iterations;
            for (int c = 0; c < n; ++c)
              for (int r = c; r < n; ++r) {
                double s = 0.0;
                for (int k = 0; k < n; ++k)
                  s += eigenvectors(r, k) * std::max(std::abs(eigenvalues(k)), floor) * eigenvectors(c, k);
                H(r, c) = H(c, r) = s;
              }
          }
        }
      } else if (report.final_factorization == curvature_factorization::not_positive_definite) {
        // the rule for a sparse H without a factor (header comment)
        auto repair = detail::sparse_floor_or_shift(solver, H, sparse_floor, sparse_shift_start, sparse_shift_growth, true, false);
        if (repair == detail::sparse_curvature_repair::none && !(restricted = try_restrict()))
          repair = detail::sparse_floor_or_shift(solver, H, sparse_floor, sparse_shift_start, sparse_shift_growth, false);
        if (repair == detail::sparse_curvature_repair::floored) {
          floored = true;
          ++report.floored_iterations;
        } else if (repair == detail::sparse_curvature_repair::shifted) {
          ++report.shifted_iterations;  // the factor is of the scaled H already
          eigen_modified = true;
        }
      }
      if constexpr (!sparse) {
        // a dense H without a factor that the eigenvalue correction leaves (its smallest eigenvalue not
        // below the floor, or no decomposition): H + delta I as on the sparse route (header comment)
        if (!eigen_modified && !restricted && report.final_factorization == curvature_factorization::not_positive_definite) {
          double gamma = 0.0;
          for (int j = 0; j < n; ++j) gamma = std::max(gamma, std::abs(H(j, j)));
          const double delta = sparse_floor * gamma;
          if (delta > 0.0) {
            std::vector<double> d0(static_cast<std::size_t>(n));
            for (int j = 0; j < n; ++j) d0[std::size_t(j)] = H(j, j), H(j, j) += delta;
            if (solver.factorize(H) == curvature_factorization::positive_definite) {
              floored = true;
              ++report.floored_iterations;
            } else {
              for (int j = 0; j < n; ++j) H(j, j) = d0[std::size_t(j)];
            }
          }
        }
        if (eigen_modified) (void)solver.factorize(H);
      }
      const bool positive_definite =
          eigen_modified || floored ? solver.last_factorization() == curvature_factorization::positive_definite
                                    : report.final_factorization == curvature_factorization::positive_definite;

      // the inner solve, from z = x; u = H(z - x) is kept up to date, so the
      // model's gradient at z is g + u
      Kokkos::deep_copy(z, x);
      for (int i = 0; i < n; ++i) u(i) = 0.0;
      bool inner_met = false;
      double last_inner_measure = std::numeric_limits<double>::infinity();
      // the step 1/L of the model's gradient mapping, L the Gershgorin bound
      // max_i sum_j |H_ij| on the largest eigenvalue of H, and L >= rho / rho_safety
      double L = 0.0;
      for (int i = 0; i < n; ++i) {
        double row = 0.0;
        for_column(i, [&](int, double hji) { row += std::abs(hji); });  // H symmetric: row i is column i
        L = std::max(L, row);
      }
      if (rho > 0.0) L = std::max(L, rho / rho_safety);
      const double t = L > 0.0 ? 1.0 / L : 1.0;
      set_floor();
      std::vector<double> step_of(static_cast<std::size_t>(n), t);
      if constexpr (coordinate_composite_objective<O>) {
        if (use_cd) {
          for (int j = 0; j < n; ++j) step_of[std::size_t(j)] = 1.0 / damped(j, diagonal(j));
        }
      }
      // The inner measure at z: with G the model's gradient mapping (step 1 / a_j per
      // coordinate under coordinate descent, common step t = 1/L otherwise), (1/2) G'H^-1 G
      // when H has a Cholesky factor (the suboptimality of z in the model, to first order);
      // without one, the same on the free coordinates with the restricted factor, plus
      // (1/2) sum_j step_of[j] G_j^2 on the held ones (0 when they are held);
      // (1/2) sum_j step_of[j] G_j^2 when neither factor exists. Measured: the cheaper
      // diagonal measure, or the last sweep's decrease, is smaller by up to the condition
      // number of H, and stopped the inner solve so early that proximal Newton ran 200 outer
      // iterations without converging (columns equicorrelated at 0.99; and glmnet's d2,
      // p > n, at the smallest lambda).
      auto inner_measure = [&]() {
        bool own_steps = false;
        if constexpr (coordinate_composite_objective<O>) {
          if (use_cd) {
            own_steps = true;
            for (int j = 0; j < n; ++j) {
              const int b = block[std::size_t(j)];
              if (b >= 0) {
                const double tj = step_of[std::size_t(j)];
                v(j) =
                    (z(j) - objective.nonsmooth_coordinate_prox(b, local[std::size_t(j)], z(j) - tj * (g(j) + u(j)), tj)) / tj;
              } else {
                v(j) = g(j) + u(j);
              }
            }
          }
        }
        if (!own_steps) {
          for (int i = 0; i < n; ++i) v(i) = z(i) - t * (g(i) + u(i));
          objective.nonsmooth_prox(v, t, h);
          for (int i = 0; i < n; ++i) v(i) = (z(i) - h(i)) / t;
        }
        if (positive_definite && solver.newton_direction(v, h)) return -0.5 * detail::dot(v, h);
        if (restricted) {
          // the model of a restricted iteration is on the free coordinates only
          const int m = static_cast<int>(free.size());
          if (m == 0) return 0.0;
          optimizer_vector gf("gf", m), hf("hf", m);
          for (int r = 0; r < m; ++r) gf(r) = v(free[std::size_t(r)]);
          bool solved = false;
          if constexpr (sparse) solved = sparse_free_solver->newton_direction(gf, hf);
          else solved = free_solver->newton_direction(gf, hf);
          if (solved) return -0.5 * detail::dot(gf, hf);
          double s = 0.0;
          for (int r = 0; r < m; ++r) s += step_of[std::size_t(free[std::size_t(r)])] * gf(r) * gf(r);
          return 0.5 * s;
        }
        if (!positive_definite && use_cd && factorize_free() == curvature_factorization::positive_definite) {
          const int m = static_cast<int>(free.size());
          optimizer_vector gf("gf", m), hf("hf", m);
          double rest = 0.0;
          for (int j = 0; j < n; ++j) rest += 0.5 * step_of[std::size_t(j)] * v(j) * v(j);
          for (int r = 0; r < m; ++r) {
            const int j = free[std::size_t(r)];
            gf(r) = v(j);
            rest -= 0.5 * step_of[std::size_t(j)] * gf(r) * gf(r);
          }
          bool solved = false;
          if constexpr (sparse) solved = sparse_free_solver->newton_direction(gf, hf);
          else solved = free_solver->newton_direction(gf, hf);
          if (solved) return -0.5 * detail::dot(gf, hf) + rest;
        }
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += step_of[std::size_t(j)] * v(j) * v(j);
        return 0.5 * s;
      };
      auto inner_done = [&]() {
        last_inner_measure = inner_measure();
        const double half = detail::half_curvature(z, x, u);
        if (last_inner_measure <= inner_fraction * std::abs(half)) return true;
        // A run that starts at its minimum has a decrement of the size of rounding, and the inner solve,
        // asked for a fraction of it, used all its sweeps. When the stop rule already accepts x here,
        // the run ends at x whatever the sweeps left would add: with kappa = inner_fraction, the
        // decrement of the exact solution of the model is at most (1 + sqrt(kappa))^2 times the
        // tolerance, the same bound as when the target is met (to first order, as the measure is).
        // has_previous stays false on purpose: only the decrement can end the inner solve.
        if (!(positive_definite || restricted) || eigen_modified) return false;
        stop_rule_input now;
        now.iteration = k, now.value = f, now.point = x, now.decrement = std::max(half, last_inner_measure / inner_fraction);
        return stop_rule.verdict(now) != stop_verdict::none;
      };
      if constexpr (coordinate_composite_objective<O>) {
        if (use_cd) {
          bool eliminated = false;
          std::vector<int> P;
          optimizer_vector rhs, d_f, gs, us;
          dense_curvature_matrix S;
          if (!unpenalized.empty()) {
            const int nf = static_cast<int>(unpenalized.size());
            matrix_type H_ff("H_ff", nf, nf);
            principal_block(unpenalized, H_ff);
            if (unpenalized_solver->factorize(H_ff) == curvature_factorization::positive_definite) {
              for (int j = 0; j < n; ++j)
                if (block[std::size_t(j)] >= 0 && !(restricted && held_mask[std::size_t(j)])) P.push_back(j);
              const int np = static_cast<int>(P.size());
              rhs = optimizer_vector("rhs", nf);
              d_f = optimizer_vector("d_f", nf);
              gs = optimizer_vector("gs", np);
              us = optimizer_vector("us", np);
              S = dense_curvature_matrix("S", np, np);
              optimizer_vector full("full", n);
              auto spread = [&]() {
                for (int i = 0; i < n; ++i) full(i) = 0.0;
                for (int r = 0; r < nf; ++r)
                  if (d_f(r) != 0.0)
                    for_column(unpenalized[std::size_t(r)], [&](int i, double hij) { full(i) += hij * d_f(r); });
              };
              bool good = true;
              if (np > 0) {
                for (int r = 0; r < nf; ++r) rhs(r) = g(unpenalized[std::size_t(r)]);
                good = unpenalized_solver->newton_direction(rhs, d_f);
                if (good) {
                  spread();
                  for (int c = 0; c < np; ++c) gs(c) = g(P[std::size_t(c)]) + full(P[std::size_t(c)]);
                }
                for (int c = 0; c < np && good; ++c) {
                  for (int r = 0; r < nf; ++r) rhs(r) = 0.0;
                  for_column(P[std::size_t(c)], [&](int i, double hij) {
                    if (unpenalized_pos[std::size_t(i)] >= 0) rhs(unpenalized_pos[std::size_t(i)]) = hij;
                  });
                  good = unpenalized_solver->newton_direction(rhs, d_f);
                  if (!good) break;
                  spread();
                  for_column(P[std::size_t(c)], [&](int i, double hij) { full(i) += hij; });
                  for (int r = 0; r < np; ++r) S(r, c) = full(P[std::size_t(r)]);
                }
              }
              eliminated = good;
            }
          }
          auto sweep_all = [&]() {
            for (int j = 0; j < n; ++j) {
              if (restricted && held_mask[std::size_t(j)]) continue;
              const int b = block[std::size_t(j)];
              const double a0 = diagonal(j), a = damped(j, a0);
              if (a != a0) ++report.damped_coordinates;
              a_of[std::size_t(j)] = a;
              const double target = z(j) - (g(j) + u(j)) / a;
              const double zj = b >= 0 ? objective.nonsmooth_coordinate_prox(b, local[std::size_t(j)], target, 1.0 / a)
                                       : target;
              const double delta = zj - z(j);
              if (delta != 0.0) {
                z(j) = zj;
                for_column(j, [&](int i, double hij) { u(i) += hij * delta; });
              }
            }
          };
          auto sweep_reduced = [&]() {
            const int nf = static_cast<int>(unpenalized.size()), np = static_cast<int>(P.size());
            for (int c = 0; c < np; ++c) {
              const int j = P[std::size_t(c)], b = block[std::size_t(j)];
              // the lower bound: S_cc is a difference, and for a column aliased with those in F it is rounding
              const double a0 = std::max(S(c, c), 1e-12 * diagonal(j)), a = damped(j, a0);
              if (a != a0) ++report.damped_coordinates;
              a_of[std::size_t(j)] = a;
              const double zj =
                  objective.nonsmooth_coordinate_prox(b, local[std::size_t(j)], z(j) - (gs(c) + us(c)) / a, 1.0 / a);
              const double delta = zj - z(j);
              if (delta != 0.0) {
                z(j) = zj;
                for (int r = 0; r < np; ++r) us(r) += S(r, c) * delta;
              }
            }
            for (int r = 0; r < nf; ++r) rhs(r) = g(unpenalized[std::size_t(r)]);
            for (int c = 0; c < np; ++c) {
              const int j = P[std::size_t(c)];
              const double dj = z(j) - x(j);
              if (dj != 0.0)
                for_column(j, [&](int i, double hij) {
                  if (unpenalized_pos[std::size_t(i)] >= 0) rhs(unpenalized_pos[std::size_t(i)]) += hij * dj;
                });
            }
            if (!unpenalized_solver->newton_direction(rhs, d_f)) return false;
            for (int r = 0; r < nf; ++r) z(unpenalized[std::size_t(r)]) = x(unpenalized[std::size_t(r)]) + d_f(r);
            product(z, u);
            return true;
          };
          for (int sweep = 0; sweep < max_inner_sweeps && !inner_met; ++sweep) {
            if (eliminated && !sweep_reduced()) {
              eliminated = false;
              product(z, u);
              sweep_all();
            } else if (!eliminated) {
              sweep_all();
            }
            inner_met = inner_done();
          }
        }
      }
      if (!use_cd) {
        // FISTA on the model q(w) = g'(w - x) + (w - x)'H(w - x)/2 + r(w), fixed
        // step t, gradient restart; w is the momentum point, z the iterate
        Kokkos::deep_copy(w, x);
        double theta = 1.0;
        for (int it = 0; it < max_inner_sweeps && !inner_met; ++it) {
          product(w, y);
          for (int i = 0; i < n; ++i) v(i) = w(i) - t * (g(i) + y(i));
          Kokkos::deep_copy(w_old, z);
          objective.nonsmooth_prox(v, t, z);
          double restart = 0.0;
          for (int i = 0; i < n; ++i) restart += (w(i) - z(i)) * (z(i) - w_old(i));
          product(z, u);
          inner_met = inner_done();
          const double theta_next = restart > 0.0 ? 1.0 : 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * theta * theta));
          for (int i = 0; i < n; ++i)
            w(i) = restart > 0.0 ? z(i) : z(i) + (theta - 1.0) / theta_next * (z(i) - w_old(i));
          theta = theta_next;
        }
      }

      // the factor that decides whether the decrement is defined
      bool factor_ok = positive_definite || restricted;
      if (restricted) report.final_factorization = curvature_factorization::positive_definite;
      else if (!positive_definite && report.final_factorization != curvature_factorization::non_finite) {
        report.final_factorization = factorize_free();
        factor_ok = report.final_factorization == curvature_factorization::positive_definite;
      }

      // the decrement and the predicted decrease
      const double half_dHd = detail::half_curvature(z, x, u);
      report.decrement = factor_ok ? half_dHd : nan;
      report.decrement_from_prox_mapping = false;
      // Fallback (Giovanni, 2026-11-18): without a factor of the free block but with
      // a finite H, the measure of proximal_gradient_optimizer at x (decision 12),
      // (1/2) max(t, gamma_max) |G_t|^2, G_t = (x - prox_{t r}(x - t g)) / t with the
      // step t = 1/L above, flagged by decrement_from_prox_mapping. A stationary point whose
      // free coordinates outnumber the rows (nonzeros in the flat tails of SCAD or MCP
      // with p > n) stalled at NaN before.
      if (!factor_ok && report.final_factorization != curvature_factorization::non_finite) {
        for (int i = 0; i < n; ++i) v(i) = x(i) - t * g(i);
        objective.nonsmooth_prox(v, t, h);
        double gg = 0.0;
        for (int i = 0; i < n; ++i) gg += (x(i) - h(i)) * (x(i) - h(i));
        report.decrement = 0.5 * std::max(t, gamma_max) * gg / (t * t);
        report.decrement_from_prox_mapping = true;
      }
      // no convergence where the observed H is indefinite (header comment)
      if (eigen_modified) report.decrement = nan;
      const double r_z = objective.nonsmooth_value(z);
      double delta_pred = r_z - r_x;
      for (int i = 0; i < n; ++i) delta_pred += g(i) * (z(i) - x(i));

      if (k > 0 && trace &&
          trace(optimizer_trace_point{k, x, f, g, report.decrement, last_step}) == optimizer_request::stop)
        return finish(optimizer_status::stopped_by_request);
      stop_rule_input in;
      in.iteration = k, in.value = f, in.point = x, in.decrement = report.decrement;
      in.has_previous = k > 0, in.previous_value = f_previous, in.previous_point = x_previous;
      // An inner solve that missed its target inner_fraction (1/2) d'Hd gives the
      // rule max(decrement, inner measure / inner_fraction): a convergence verdict
      // then still needs the inner measure at most inner_fraction times the outer
      // tolerance (decision 4). Discarding the verdict instead never converged on
      // glmnet's d2 at 0.01 of lambda_max: the decrement fell to 5.7e-17, while the
      // inner measure, read through the factor of an ill-conditioned block (90
      // coordinates, n = 100), kept a rounding floor above 0.01 times it.
      if (!inner_met) in.decrement = std::max(report.decrement, last_inner_measure / inner_fraction);
      const stop_verdict verdict = stop_rule.verdict(in);
      if (verdict != stop_verdict::none) return finish(detail::proximal_status_from_verdict(verdict));
      if (k >= max_iterations) return finish(optimizer_status::iteration_budget);
      if (report.value_evaluations >= max_value_evaluations) return finish(optimizer_status::evaluation_budget);

      // Armijo on the full objective along d = z - x
      double step = 1.0, f_trial = nan, s_trial = nan, r_trial = nan;
      bool accepted = false, moved = true;
      for (int bt = 0; bt <= max_backtracks; ++bt, step *= 0.5) {
        moved = false;
        for (int i = 0; i < n; ++i) {
          x_trial(i) = x(i) + step * (z(i) - x(i));
          moved = moved || x_trial(i) != x(i);
        }
        if (!moved) break;
        s_trial = objective.value(x_trial);
        ++report.value_evaluations;
        r_trial = step == 1.0 ? r_z : objective.nonsmooth_value(x_trial);
        f_trial = s_trial + r_trial;
        if (std::isfinite(f_trial) && delta_pred < 0.0 && f_trial - f <= sufficient_decrease * step * delta_pred) {
          accepted = true;
          break;
        }
      }
      if (!accepted) {
        // a converged point whose remaining decrease f cannot show (header comment): the decrement of the
        // model through a factor of the curvature used, never the measure of the prox mapping
        if (!report.decrement_from_prox_mapping &&
            detail::converged_at_stall(stop_rule, stall_resolution_multiple, f, report.decrement))
          return finish(optimizer_status::converged_at_resolution);
        return finish(moved ? optimizer_status::line_search_failed : optimizer_status::stalled);
      }

      Kokkos::deep_copy(x_previous, x);
      Kokkos::deep_copy(x, x_trial);
      f_previous = f;
      Kokkos::deep_copy(g_previous, g);
      s_x = objective.value_gradient_curvature(x, g, H);
      ++report.value_evaluations, ++report.gradient_evaluations, ++report.curvature_evaluations;
      if (detail::stop_requested(objective)) {  // nothing is known at the new point: back to the last one
        Kokkos::deep_copy(x, x_previous);
        Kokkos::deep_copy(g, g_previous);
        f = f_previous;
        return finish(optimizer_status::stopped_by_request);
      }
      index_columns();
      r_x = objective.nonsmooth_value(x);
      f = s_x + r_x;
      {
        double ss = 0.0, sy = 0.0;
        for (int i = 0; i < n; ++i) {
          const double si = x(i) - x_previous(i);
          ss += si * si, sy += si * (g(i) - g_previous(i));
        }
        if (sy > 0.0 && std::isfinite(ss / sy)) gamma_max = std::max(gamma_max, ss / sy);
      }
      report.iterations = k + 1;
      last_step = step;
    }
  }
};

}  // namespace laplace::optimizers
