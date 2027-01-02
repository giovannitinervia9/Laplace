#pragma once

// The Laplace marginal criterion of a smooth model (laplace::engine; plan,
// sections 7.3, 7.11 and 7.12), with its exact gradient and Hessian.
//
// The inner objective (inner_fit.hpp) is
//
//   F(x; u) = -sum_i w_i l_i(x) + sum_t sum_r pen_t(x[C_tr]; theta_t(u)),
//
// each penalty minus the log of a prior with its normalizing constant (proper,
// or intrinsic with the pseudo-determinant over its range). The outer vector
// is u = (u_0, ..., u_{K-1}, psi): u_a is the free value of an outer
// hyperparameter, whose natural value phi_a(u_a) (the inverse of the bijector
// of penalty_hyperparameter) every hyperparameter of a penalty that reads a
// reads; psi are coordinates of x estimated on the criterion (held in the
// inner fit). Every other coordinate is free, except those the caller fixes,
// and is integrated by the Laplace approximation. With x^ the inner minimum at
// u, H the Hessian of F in the free coordinates at x^ and q their number,
//
//   V(u) = F(x^; u) + (1/2) log|H| - (q/2) log 2 pi,
//
// minus the logarithm of the Laplace approximation of the marginal likelihood
// (an intrinsic penalty is flat along its null space, so those directions are
// integrated against Lebesgue measure).
//
// Its derivatives. Write P_a = dF/du_a at fixed x, P_ab = d2F/du_a du_b at
// fixed x (both zero for psi), s_a = grad_x P_a, s_ab = grad_x P_ab,
// E_a = Hess_x P_a, E_ab = Hess_x P_ab, and tau^(a)_c = sum_rs Hi_rs
// d3 P_a/dx_r dx_s dx_c: through the bijectors, P_a = sum_{j: a} phi'_a
// dpen/dtheta_j and P_ab = sum_{j: a, k: b} phi'_a phi'_b d2pen/dtheta_j
// dtheta_k + delta_ab phi''_a sum_{j: a} dpen/dtheta_j, summed over the terms
// and their replicates. T and Q are the third and fourth derivatives of F in
// x, the likelihood's from the passes of outer_rows.hpp and the penalties' on
// the host; tau_c = sum_rs Hi_rs T_rsc. Let v_a = dx^/du_a: v_a = -Hi s_a for
// a hyperparameter; v_a = e_c - Hi H_full e_c for psi at coordinate c, where
// Hi is the inverse of H padded with zeros on held rows and columns and
// H_full the Hessian of F in all coordinates. Then
//
//   dH_a = E_a + T[v_a]
//   g_a  = P_a + grad_x F . e_c [psi] + (1/2) (tr(Hi E_a) + tau' v_a)
//   H_ab = F2_ab + (1/2) (-tr(Hi dH_a Hi dH_b) + tr(Hi E_ab) + tau^(a)' v_b
//                         + tau^(b)' v_a + Q[Hi; v_a, v_b] + tau' x^_ab)
//
// with F2_ab = P_ab + s_a' v_b + s_b' v_a + v_a' H_full v_b and
// x^_ab = -Hi (T[v_a, v_b] + E_b v_a + E_a v_b + s_ab).
//
// When a penalty carries a criterion term C(x; u) (added to the marginal
// criterion at the inner minimum, not to the inner objective F),
//
//   V(u) = F(x^; u) + (1/2) log|H| - (q/2) log 2 pi + C(x^; u),
//
// the gradient adds C_a + C_x' v_a and the Hessian adds
// C_ab + C_xa' v_b + C_xb' v_a + v_a' C_xx v_b + C_x' x^_ab.
//
// The Hessian H in log|H| is the observed one by default (decision E1 of
// 2026-11-25): where it is not positive definite at the inner minimum the
// criterion is +inf and the evaluation is counted.
//
// With marginal_determinant_information::expected (set_determinant_information())
// the determinant reads the expected information instead,
//
//   V_E(u) = F(x^; u) + (1/2) log|I_E| - (q/2) log 2 pi,
//   I_E = sum_i w_i J_i' I(theta_i) J_i + Hess_x pen,   J_i = d theta_i / d x,
//
// in the free coordinates at the same x^. The derivatives are those above with
// Hi the inverse of I_E in tr(Hi E_a), tau, tau^(a), Q[Hi; ., .], tr(Hi E_ab)
// and tr(Hi dH_a Hi dH_b), and with the likelihood's T and Q replaced by the
// first and second derivatives of I_E in x (the expected pass of
// outer_rows.hpp) in tau, dH_a and q_ab. The directions v_a, x^_ab and the
// vectors T[v_a, v_b] stay those of the observed H, the implicit function of
// grad_x F = 0: H must be positive definite too (otherwise +inf, counted as
// above), and I_E where it is not positive definite or has an entry that is
// not finite gives +inf, counted apart. The polishing step is the observed
// Newton step either way. At the Hessian level the expected route runs two
// order-four passes: the expected one, and the observed one for T[v_a, v_b].
//
// Hi is formed by one of two routes, at the user's choice
// (latent_inverse_route). Dense: the N x N matrix, one solve with the factor
// of H for every free coordinate. Selected: Hi only on the pattern of the
// factor of H (Takahashi's recursion, sparse_ldlt::compute_selected_inverse),
// which holds every pair of coordinates that meet in one unit or in one
// replicate of a penalty; these are all the entries that the value, the
// gradient and the passes read, and every product Hi w is a solve. On the
// selected route the term tr(Hi dH_a Hi dH_b) of the Hessian is
// -sum_ij (dZ_a)_ij (dH_b)_ij, with dZ_a = -Hi dH_a Hi the derivative of the
// selected inverse along dH_a (sparse_ldlt::compute_selected_inverse_derivative),
// so nothing dense is formed. The default (automatic) is the selected route at
// every level; the dense one is the user's explicit choice.
// The full Hessian H_full is a list of entries.
//
// Refused at construction: an unnormalizable penalty (SCAD, MCP), whose
// exp(-pen) has no integral, and a penalty whose beta_regularity is below 2
// (the value asks order 2 in beta). The gradient asks order 3 in beta of every
// penalty and the Hessian order 4, refused below with the order named. The
// Hessian also needs every estimated hyperparameter of a penalty to be at
// least C2 in theta.
//
// With a kinked penalty of finite slope the criterion is V_B under
// marginal_kink_correction::none and V_B + C3 under cubic, each with its
// exact gradient and Hessian. The expected information with a kinked penalty
// is refused.
//
// Route (ii), where H is not positive definite at a strict local minimum with
// one index z held at its kink (a kink per coordinate): the block H_FF of the
// other coordinates is positive definite and the negative curvature is the
// Schur complement S = H_zz - h' H_FF^-1 h < 0. Then H^-1 = P + v v' / S
// (P = H_FF^-1, v = e_z - H_FF^-1 h), log|H| = log|H_FF| + log|S|, and the
// one-dimensional integral of the held index is continued to the variance
// 1/S < 0 by its basin (each side up to the saddle of the quadratic model,
// math/gaussian_laplace_basin.hpp), whose cumulants are the m-derivatives of
// its log. That continuation satisfies the same heat equation as the integral
// for S > 0, so V_B and C3, value, gradient and Hessian, keep their formulas
// and join those of S > 0 with all their derivatives at S = 0. Such a point
// takes the dense inverse. Refused (+inf, counted): two or more indices at
// their kink, one through a linear map, a near index off its kink that is not
// far, a slack not positive, and the route of Expectation Propagation. With a
// kinked penalty, a mode whose off-kink decrement exceeds
// 10 max(tolerance, eps |F(x^)|) (or is NaN) is also refused (+inf, counted in
// kink_mode_not_resolved).

#include <laplace/core/config.hpp>
#include <laplace/dense/dense.hpp>
#include <laplace/engine/chosen_inner_fit.hpp>
#include <laplace/engine/exponential_end.hpp>
#include <laplace/engine/inner_curvature.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/gaussian_laplace_basin.hpp>
#include <laplace/math/gaussian_laplace_ep.hpp>
#include <laplace/optimizers/trust_region.hpp>
#include <laplace/sparse/sparse_ldlt.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::engine {

namespace detail_marginal {

// X_a = Hi dH_a (N x N, dense) for the A matrices dH_a given in compressed columns (cp: A blocks of
// N + 1 offsets into rows and vals), then tr(X_a X_b) = tr(Hi dH_a Hi dH_b) for the pairs a <= b in
// lexicographic order, as Kokkos kernels (free functions: nvcc refuses an extended lambda in a private
// member function)
inline void trace_products(const Kokkos::View<double**, Kokkos::LayoutLeft, row_model_view::mem>& Hi, int N, int A,
                           const std::vector<int>& cp, const std::vector<int>& rows, const std::vector<double>& vals,
                           std::vector<double>& out) {
  using mem = row_model_view::mem;
  using exec = row_model_view::exec;
  auto to_dev = [](const auto& v, const char* name) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h(v.data(), v.size());
    Kokkos::View<T*, mem> d(name, v.size());
    Kokkos::deep_copy(d, h);
    return d;
  };
  const auto dcp = to_dev(cp, "laplace::engine::dH_cols");
  const auto drow = to_dev(rows, "laplace::engine::dH_rows");
  const auto dval = to_dev(vals, "laplace::engine::dH_vals");
  Kokkos::View<double***, Kokkos::LayoutLeft, mem> X("laplace::engine::X", N, N, A);
  Kokkos::parallel_for(
      "laplace::engine::hi_times_dH", Kokkos::MDRangePolicy<exec, Kokkos::Rank<3>>({0, 0, 0}, {N, N, A}),
      LAPLACE_KERNEL_LAMBDA(const int i, const int j, const int a) {
        const int* c = &dcp(a * (N + 1));
        double s = 0.0;
        for (int q = c[j]; q < c[j + 1]; ++q) s += Hi(i, drow(q)) * dval(q);
        X(i, j, a) = s;
      });
  out.assign(A * (A + 1) / 2, 0.0);
  int ab = 0;
  for (int a = 0; a < A; ++a)
    for (int b = a; b < A; ++b, ++ab) {
      double t = 0.0;
      Kokkos::parallel_reduce(
          "laplace::engine::trace_XX", Kokkos::MDRangePolicy<exec, Kokkos::Rank<2>>({0, 0}, {N, N}),
          LAPLACE_KERNEL_LAMBDA(const int i, const int j, double& acc) { acc += X(i, j, a) * X(j, i, b); }, t);
      out[ab] = t;
    }
}

}  // namespace detail_marginal

/**
 * \ingroup engine_marginal_laplace
 * \brief How laplace_marginal_criterion forms \f$H^{-1}\f$, at the user's choice; the route used is reported in marginal_criterion_counts.
 * \see laplace_marginal_criterion::set_latent_inverse_route(), \ref engine
 */
enum class latent_inverse_route : int {
  automatic,  ///< The default: the selected route for the value, the gradient and the outer Hessian.
  dense,      ///< The dense \f$N \times N\f$ inverse from one solve per free coordinate (memory \f$8N^2\f$ bytes).
  selected,   ///< \f$H^{-1}\f$ on the pattern of the factor of \f$H\f$ only (Takahashi's recursion), and for the outer Hessian its derivative along each \f$\dot H_a\f$; nothing dense.
};

/**
 * \ingroup engine_kinked
 * \brief Which criterion laplace_marginal_criterion computes with a penalty whose kinks have a finite slope.
 *
 * Without a kinked penalty the switch has no effect. Under `none`, the criterion is \f$V_B\f$ and `value()` asks
 * order 2 in \f$\beta\f$ (`value_gradient()` asks order 3). Under `cubic`, the criterion is \f$V_B + C_3\f$ and
 * `value()` asks order 3 in \f$\beta\f$ (`value_gradient()` asks order 4). Under `automatic` (the default), the
 * correction is `cubic` on the route marginal_kink_integral::orthant_sum and `none` on the route
 * marginal_kink_integral::expectation_propagation.
 * \see laplace_marginal_criterion::set_kink_correction(), laplace_marginal_criterion::kink_correction_in_use(),
 *      \ref engine
 */
enum class marginal_kink_correction : int {
  automatic,  ///< The default: `cubic` on the orthant route, `none` on the route of Expectation Propagation.
  none,       ///< \f$V_B\f$.
  cubic,      ///< \f$V_B + C_3\f$, \f$C_3\f$ the expectation of the cubic term under the tilted law, or under EP's Gaussian near law on `marginal_kink_integral::expectation_propagation` (where `value_gradient_curvature()` computes its exact Hessian).
};

/**
 * \ingroup engine_kinked
 * \brief How laplace_marginal_criterion computes the Gaussian-lasso integral \f$L\f$ of a penalty whose kinks have a
 *        finite slope.
 *
 * The route is fixed for a criterion by the number \f$K\f$ of kink indices of its kinked penalties and by the
 * orthant limit, never by the point, so that it does not change during an optimization. Under `automatic` (the
 * default) it is `orthant_sum` when \f$K\f$ is at most the limit of
 * laplace_marginal_criterion::set_kink_orthant_limit() and `expectation_propagation` above. Without a kinked
 * penalty the switch has no effect.
 * \see laplace_marginal_criterion::set_kink_integral(), laplace_marginal_criterion::kink_integral_in_use(),
 *      \ref engine
 */
enum class marginal_kink_integral : int {
  automatic,                ///< The default: `orthant_sum` when \f$K\f$ is at most the orthant limit, `expectation_propagation` above.
  orthant_sum,              ///< The exact sum over the \f$2^k\f$ orthants (math::gaussian_laplace_cumulants()); \f$+\infty\f$ where \f$k\f$ exceeds the orthant limit.
  expectation_propagation,  ///< Expectation Propagation (math::gaussian_laplace_ep_cumulants()), for any \f$k\f$.
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Counts of a laplace_marginal_criterion: evaluations, inner fits, refusals, outer passes and time.
 * \see laplace_marginal_criterion, \ref engine
 */
struct marginal_criterion_counts {
  long evaluations[3] = {0, 0, 0};  ///< value, value and gradient, value gradient and Hessian
  long inner_fits = 0;
  long inner_failures = 0;           ///< inner fits that did not converge, stalled ones included: the criterion is +inf there
  long inner_stalls = 0;             ///< inner fits that ended `stalled` (also counted in `inner_failures`)
  optimizers::optimizer_status last_inner_failure = optimizers::optimizer_status::converged;  ///< why the last one failed
  long inner_stops = 0;              ///< inner fits that a stop request ended (not counted in `inner_failures`)
  long start_solves = 0;             ///< solves with the factor of \f$H\f$ for the derivative of the mode, from which the next inner fits start
  long start_value_passes = 0;       ///< evaluations of the inner objective that chose the start of an inner fit: two per evaluation
  long predicted_starts = 0;         ///< inner fits that started from the predicted mode, the others from the kept one
  long refused_trials = 0;           ///< points of a search refused without an inner fit (set_trial_refusal())
  long not_positive_definite = 0;    ///< points where the observed H was not positive definite: +inf
  long expected_not_positive_definite = 0;  ///< under marginal_determinant_information::expected, points where the expected information \f$I_E\f$ was not positive definite or had an entry that is not finite: +inf
  long polishing_steps = 0;          ///< Newton steps taken with the factor of H after an inner fit
  long outer_passes[2] = {0, 0};     ///< order 3, order 4
  row_kernel_counts inner_kernels;   ///< the inner objective's kernels, summed over every inner fit
  double seconds_inner = 0.0, seconds_algebra = 0.0, seconds_passes = 0.0, seconds_penalties = 0.0;  ///< wall-clock seconds per phase (inner fits, algebra, passes, host penalties)
  double seconds_observed = 0.0;        ///< assembling the observed \f$H\f$ at \f$\hat x\f$ after each inner fit, and under marginal_determinant_information::expected the expected information \f$I_E\f$ (outside the four phases)
  double seconds_factorization = 0.0;   ///< factorizations of \f$H\f$ at \f$\hat x\f$ (part of `seconds_algebra`)
  double seconds_inverse = 0.0;         ///< forming \f$H^{-1}\f$: the dense solves or the selected inverse (part of `seconds_algebra`)
  double seconds_to_device = 0.0;       ///< copying \f$H^{-1}\f$ on the information layout to the device (part of `seconds_passes`)
  double seconds_trace_products = 0.0;  ///< the traces \f$\operatorname{tr}(H^{-1} \dot H_a H^{-1} \dot H_b)\f$: dense products on the device, or derivatives of the selected inverse (part of `seconds_algebra`)
  long dense_trace_evaluations = 0;     ///< outer Hessians whose traces formed the dense \f$H^{-1}\f$: the dense route, or the selected route's fallback when an entry of \f$\dot H_a\f$ falls outside the pattern of \f$H\f$
  long factor_nonzeros = 0;             ///< entries of the factor of \f$H\f$ below its diagonal, at the last factorization
  latent_inverse_route latent_inverse_used = latent_inverse_route::dense;  ///< the route of the last evaluation of the derivatives (dense or selected)
  row_accumulator_route outer_accumulator_route_used = row_accumulator_route::stack;  ///< where the last outer pass kept a block's sums
  long kink_coordinates_near = 0;       ///< kink indices in the near set \f$N\f$ (at their kink or within 7.5 standard deviations), summed over the evaluations of the value
  long kink_coordinates_pruned = 0;     ///< kink indices outside \f$N\f$, taken as linear on their side, summed over the evaluations of the value
  long kink_orthants = 0;               ///< orthants \f$2^k\f$ of each Gaussian-lasso integral, summed
  long kink_limit_exceeded = 0;         ///< on the orthant route, points where \f$k\f$ or the number of indices at their kink exceeded the limit of set_kink_orthant_limit(): \f$+\infty\f$
  long kink_ep_calls = 0;               ///< on the route of Expectation Propagation, Gaussian-lasso integrals computed (points with \f$k \ge 1\f$)
  long kink_ep_sweeps = 0;              ///< sweeps of the damping level that ended each of those calls, summed
  long kink_ep_damped = 0;              ///< those calls that converged only with damping below 1
  long kink_ep_not_converged = 0;       ///< those calls that did not converge: \f$+\infty\f$
  long kink_indefinite_points = 0;      ///< evaluations of the value at a mode where \f$H\f$ is indefinite only through the Schur complement \f$S < 0\f$ of one index at its kink: the continued integral (route (ii))
  long kink_indefinite_refused = 0;     ///< points where \f$H\f$ is not positive definite and route (ii) does not apply: two or more indices at their kink, one through a linear map, a near index off its kink that is not far, a slack not positive, or (where \f$H\f$ is not taken as singular) \f$S \ge 0\f$ or the route of Expectation Propagation: \f$+\infty\f$
  long kink_shifted_points = 0;         ///< evaluations at a mode where \f$H\f$ is singular, with its curvature increased at the coefficients at their kink and the increase taken back in the integral
  double seconds_kink_integration = 0.0;  ///< the Gaussian-lasso integral and the \f$k\f$-dimensional algebra around it (also part of `seconds_algebra`)
  long branch_switches = 0;  ///< evaluations on a recursive model whose kept inner optimum came from one of the four cold starts, lower than the warm start's by more than 1e-6: V is not smooth in u there
  // what the inner fits' optimizers reported, summed over every inner fit
  long inner_iterations = 0;                  ///< iterations of the inner optimizer (of the Newton fit, where another optimizer runs first)
  long first_searches = 0;                    ///< searches of the optimizer of set_inner_optimizer() before those Newton fits
  long first_search_iterations = 0;           ///< iterations of those searches
  long first_searches_not_converged = 0;      ///< of those searches, the ones that ended without converging: the Newton fit went on from there
  long inner_shifted_iterations = 0;          ///< inner iterations that stepped with a curvature without a factor, shifted by a multiple of its scaled diagonal
  long inner_floored_iterations = 0;          ///< inner iterations of a kinked penalty that stepped with the curvature plus the floor \f$\delta I\f$
  long inner_floor_certified_iterations = 0;  ///< of the shifted iterations of a model without kinks, those whose decrement was read through the curvature plus \f$\delta I\f$
  long inner_held_restricted_iterations = 0;  ///< inner iterations of a kinked penalty whose curvature had a factor only without the coordinates held at a kink
  long inner_damped_coordinates = 0;          ///< coordinate updates damped by the proximal Newton of a kinked penalty
  long inner_converged_at_resolution = 0;     ///< inner fits that ended `converged_at_resolution`: a success, at the rounding of the objective
  long inner_decrement_from_prox_mapping = 0; ///< inner fits of a kinked penalty whose decrement is the fallback measure of the proximal gradient mapping
  long polishing_steps_across_kink = 0;       ///< polishing steps not taken because they carry an index across its kink
  long kink_integral_not_finite = 0;          ///< of `not_positive_definite`, the points where \f$H\f$ had a factor and the integral over the orthants was not finite
  long kink_mode_not_resolved = 0;            ///< with a kinked penalty, points whose mode is off by more than the inner tolerance and the rounding of the objective allow: \f$+\infty\f$
  long dense_trace_fallbacks = 0;             ///< of `dense_trace_evaluations`, those of the selected route: an entry of \f$\dot H_a\f$ outside the pattern of \f$H\f$
};

/**
 * \ingroup engine_marginal_laplace
 * \brief The outer Hessian of a laplace_marginal_criterion with the point where it was computed.
 *
 * An optimizer that ends in a failed line search leaves the criterion at a refused trial point; the record stays that
 * of the last Hessian, which for \ref laplace::optimizers::newton_optimizer "newton_optimizer" is at the point it returns.
 * \see laplace_marginal_criterion::last_outer_hessian(), marginal_fit_report, \ref engine
 */
struct outer_hessian_record {
  std::vector<double> outer_point;  ///< \f$u\f$; empty before the first Hessian
  std::vector<double> hessian;      ///< \f$\nabla^2 V(u)\f$, \f$A \times A\f$ by columns, \f$A\f$ the length of \f$u\f$
  std::vector<double> inner_point;  ///< the mode \f$\hat x(u)\f$
  double inner_value = std::numeric_limits<double>::quiet_NaN();  ///< the inner objective there, kinked penalties included
  long inner_iterations = 0;        ///< iterations of the inner fits that the evaluation at \f$u\f$ ran
  curvature_pivots inner_pivots;        ///< of the observed curvature of the inner objective at the mode
  curvature_pivots determinant_pivots;  ///< of the matrix whose determinant the criterion reads: the same one, or \f$I_E\f$
};

/**
 * \ingroup engine_marginal_laplace
 * \brief The Laplace marginal criterion \f$V(u)\f$ of a smooth model, with exact gradient and Hessian.
 *
 * A `curvature_objective` (dense) over the outer vector \f$u\f$ (the free values of the outer
 * hyperparameters, then the coordinates \f$\psi\f$ estimated on the criterion) for the library's
 * optimizers; each new \f$u\f$ runs an inner fit, from the previous inner minimum before the first
 * derivatives, afterwards from the better of the mode at the last point with derivatives and its
 * first-order prediction at \f$u\f$ (with a recursion or a kinked penalty always from the previous minimum). On a model with
 * a recursion, every evaluation runs the warm start and the four starts of row_model_start_values(),
 * unless set_recursion_starts() turned them off. A model that row_model_start_values() refuses (a parameter fed by a
 * formula, for example) runs the warm start alone, from the `x0` given, with no protection against a local optimum of
 * the inner problem; n_recursion_starts() is then 0 and recursion_start_refusal() gives the reason.
 *
 * After a fit the criterion can be evaluated at any \f$u\f$. The value does not depend on the points evaluated before,
 * except through the start of the inner fit, which comes from the mode of an evaluation before it: where the inner
 * objective has several minima, another path can reach another one. An evaluation replaces the point that the
 * accessors read, and one of the Hessian replaces last_outer_hessian().
 *
 * \f$u\f$ may be empty, when every hyperparameter is held and no coordinate is estimated on the criterion: value()
 * then gives \f$V\f$ and inner_point() the mode, and the calls for the derivatives return the value and write nothing.
 *
 * \tparam List distrib_list of the distribs the model may name.
 * \see fit_marginal(), marginal_criterion_counts, penalty_term, penalty_hyperparameter, \ref engine
 */
template <class List>
class laplace_marginal_criterion {
 public:
  /**
   * \ingroup engine_marginal_laplace
   * \brief Outer curvature matrix type exposed to `optimizers::curvature_objective`.
   */
  using curvature_type = optimizers::dense_curvature_matrix;
  /**
   * \ingroup engine_marginal_laplace
   * \brief Sparse inner objective type minimized at each outer vector \f$u\f$.
   */
  using inner_objective = row_model_objective<List, optimizers::sparse_curvature_matrix>;

  /**
   * \ingroup engine_marginal_laplace
   * \brief Deleted: the criterion keeps the address of the model, so a temporary model does not compile.
   */
  laplace_marginal_criterion(const row_model&&, std::vector<penalty_term>, std::vector<penalty_hyperparameter>, std::vector<int>,
                             std::vector<int>, std::vector<double>, optimizers::newton_optimizer<> = {}) = delete;
  /** \brief Deleted, as above. */
  laplace_marginal_criterion(const row_model&&, std::vector<penalty_term>, std::vector<penalty_hyperparameter>, std::vector<int>,
                             std::vector<int>, optimizers::newton_optimizer<> = {}) = delete;

  /**
   * \ingroup engine_marginal_laplace
   * \brief Builds the criterion.
   *
   * Throws `std::invalid_argument` if any penalty is unnormalizable or has `beta_regularity()`
   * below \f$2\f$, the order asked by the inner fit and the criterion's value.
   *
   * \param m Built model (must outlive the criterion).
   * \param penalties Penalty terms; a hyperparameter with source \f$a \ge 0\f$ reads outer coordinate \f$a\f$.
   * \param hyperparameters One per outer hyperparameter: the bijector from its natural value to \f$u_a\f$.
   * \param outer_coordinates Coordinates estimated on the criterion (\f$\psi\f$), held in the inner fit.
   * \param fixed Coordinates held at their value in `x0` and not estimated.
   * \param x0 Start of the first inner fit, length \f$N\f$.
   * \param inner_newton Options of the inner Newton fits. With kinked penalties the inner fits run
   *        `proximal_newton_optimizer`, which takes the tolerance, the iteration budget and the `trace` from here.
   */
  laplace_marginal_criterion(const row_model& m, std::vector<penalty_term> penalties,
                             std::vector<penalty_hyperparameter> hyperparameters, std::vector<int> outer_coordinates,
                             std::vector<int> fixed, std::vector<double> x0, optimizers::newton_optimizer<> inner_newton = {})
      : model_(&m), n_(m.n_coordinates()), hyper_(std::move(hyperparameters)), psi_(std::move(outer_coordinates)),
        inner_(m, inner_terms(penalties), natural_at_zero(hyper_), row_curvature::observed_else_expected,
               held_list(psi_, fixed)),
        newton_(inner_newton), xhat_(std::move(x0)), held_(n_, 0), penalties_(std::move(penalties)),
        held_list_(held_list(psi_, fixed)) {
    if (static_cast<int>(xhat_.size()) != n_) throw std::invalid_argument("laplace_marginal_criterion: x0 must have N entries");
    for (const auto& t : penalties_)
      if (t.penalty->kinks() != penalty::penalty_kink_geometry::none) kinked_terms_.push_back(t);
    for (int c : psi_) held_[c] = 1;
    for (int c : fixed) held_[c] = 1;
    q_ = 0;
    for (int j = 0; j < n_; ++j) q_ += held_[j] ? 0 : 1;
    outside_det_.assign(held_.begin(), held_.end());
    build_left_out();
    const auto& pen = inner_.penalties();
    std::vector<int> seen(K(), 0);
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& e = pen.evaluator(t);
      if (e.normalization() == penalty::penalty_normalization::unnormalizable)
        throw std::invalid_argument("laplace_marginal_criterion: an unnormalizable penalty has no marginal likelihood");
      if (e.beta_regularity() < 2)
        throw std::invalid_argument("laplace_marginal_criterion: a penalty of beta_regularity " +
                                    std::to_string(e.beta_regularity()) +
                                    " (the value asks order 2 in beta; penalties with kinks are not in this version)");
      beta_regularity_ = std::min(beta_regularity_, e.beta_regularity());
      if (e.has_criterion_term()) criterion_terms_ = true;
      for (int a : pen.terms()[t].theta_source)
        if (a >= 0) seen[a] = 1;
    }
    if (criterion_terms_ && !kinked_terms_.empty())
      throw std::invalid_argument(
          "laplace_marginal_criterion: a penalty with a criterion term together with a penalty with kinks is not in this version");
    for (int a = 0; a < K(); ++a)
      if (!seen[a]) throw std::invalid_argument("laplace_marginal_criterion: an outer hyperparameter that no penalty reads");
    max_outer_step_.assign(static_cast<std::size_t>(K()), 5.0);
    for (const penalty_term& t : penalties_)
      for (int a : t.design_coefficients) {  // the model layer lists held coefficients too, from K on
        if (a < 0) throw std::invalid_argument("laplace_marginal_criterion: a negative outer index in design_coefficients");
        if (a < K()) max_outer_step_[static_cast<std::size_t>(a)] = std::numeric_limits<double>::infinity();
      }
    for (std::size_t a = 0; a < hyper_.size(); ++a) {
      if (!hyper_[a].max_outer_step) continue;
      if (!(*hyper_[a].max_outer_step > 0.0))
        throw std::invalid_argument("laplace_marginal_criterion: the max_outer_step of a hyperparameter must be positive");
      max_outer_step_[a] = *hyper_[a].max_outer_step;
    }
    // the order-four pass on the scratch route must fit the device; the vector pass checks its own buffer
    if (!detail_rows::model_distrib_is_vector<List>(m))
      detail_outer::check_outer_scratch("laplace_marginal_criterion", m, n_outer());
    if (!kinked_terms_.empty()) {
      composite_.emplace(m, penalties_, natural_at_zero(hyper_), row_curvature::observed_else_expected, held_list_);
      prox_.stop_rule.tolerance = inner_newton.stop_rule.tolerance;
      prox_.max_iterations = std::max(prox_.max_iterations, inner_newton.max_iterations);
      prox_.trace = inner_newton.trace;
      build_kinks();
    }
    if constexpr (distrib_list_compiles_recursion_v<List>) {
      // regime2 and regime have no start of their own (row_model_start_values refuses them): the given x0 only
      // nor has a model with a parameter fed by a formula, for example: with x0 given, that refusal is recorded
      if (m.rec.n_series > 0 && m.rec.step != 3 && m.rec.step != 4) {
        try {
          cold_ = row_model_start_values<List>(m);
        } catch (const row_model_start_refused& refused) {
          start_refusal_ = refused.what();
        }
      }
    }
    for (auto& c : cold_) effect_starts(c);
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Builds the criterion with the first inner fit started from row_model_start_value() of the model.
   *
   * As the constructor with `x0`, which is here row_model_start_value(m), updated on every replicate of a
   * penalty whose evaluator supplies a `start_value()`: the `fixed` coordinates are held at their value in
   * that start. Throws `std::invalid_argument` also when the model has no start without `x0`
   * (row_model_start_value() gives the reason).
   *
   * \param m Built model (must outlive the criterion).
   * \param penalties Penalty terms.
   * \param hyperparameters One per outer hyperparameter.
   * \param outer_coordinates Coordinates estimated on the criterion (\f$\psi\f$).
   * \param fixed Coordinates held at their value in the start and not estimated.
   * \param inner_newton Options of the inner Newton fits. With kinked penalties the inner fits run
   *        `proximal_newton_optimizer`, which takes the tolerance, the iteration budget and the `trace` from here.
   */
  laplace_marginal_criterion(const row_model& m, std::vector<penalty_term> penalties,
                             std::vector<penalty_hyperparameter> hyperparameters, std::vector<int> outer_coordinates,
                             std::vector<int> fixed, optimizers::newton_optimizer<> inner_newton = {})
      : laplace_marginal_criterion(m, std::move(penalties), std::move(hyperparameters), std::move(outer_coordinates),
                                   std::move(fixed), row_model_start_value<List>(m), inner_newton) {
    effect_starts(xhat_);
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Length \f$K + |\psi|\f$ of the outer vector \f$u\f$.
   * \return Number of outer coordinates.
   */
  int n_outer() const { return K() + static_cast<int>(psi_.size()); }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The largest change of an outer coordinate in one step of the outer Newton optimizer, which reads it
   *        (\ref laplace::optimizers::component_step_objective "component_step_objective").
   * \param a Outer coordinate, 0 to n_outer() - 1.
   * \return For a hyperparameter `penalty_hyperparameter::max_outer_step` where given, else 5, or infinity when it is a
   *         coefficient of an explanatory variable (`penalty_term::design_coefficients`); infinity for a coordinate of the model.
   */
  double max_component_step(int a) const {
    return a < K() ? max_outer_step_[static_cast<std::size_t>(a)] : std::numeric_limits<double>::infinity();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Lowers the bounds of max_component_step() that are finite to at most `limit`, which must be positive. The coordinates
   *        in the units of the data keep none.
   * \param limit The largest change of a hyperparameter in one step.
   */
  void limit_component_steps(double limit) {
    if (!(limit > 0.0)) throw std::invalid_argument("laplace_marginal_criterion: the limit of a step must be positive");
    for (double& s : max_outer_step_)
      if (std::isfinite(s)) s = std::min(s, limit);
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Number \f$K\f$ of outer hyperparameters.
   * \return Number of hyperparameters.
   */
  int n_hyperparameters() const { return K(); }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Last inner minimum \f$\hat x\f$ computed by the criterion.
   * \return Const reference to the inner coordinate vector of length \f$N\f$.
   */
  const std::vector<double>& inner_point() const { return xhat_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Accumulated evaluation, inner-fit, refusal, outer-pass, and timing counters.
   * \return Const reference to `marginal_criterion_counts`.
   */
  const marginal_criterion_counts& counts() const { return counts_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the `trace` of an inner fit asked to stop (`optimizers::optimizer_request::stop`).
   *
   * The evaluation during which the request arrives, and every later one, returns \f$+\infty\f$ and runs no
   * further inner fit, until clear_stop_request(). The optimizers read this member
   * (`optimizers::stoppable_objective`) and end with `stopped_by_request` at their last accepted point.
   * fit_marginal() clears the request when it starts and before it returns.
   * \return `true` from the request until clear_stop_request().
   */
  bool stop_requested() const { return stop_requested_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Clears a stop request, so that the criterion can be evaluated again.
   */
  void clear_stop_request() { stop_requested_ = false; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether a point whose inner fit would start too far is refused.
   *
   * When on, a new \f$u\f$ where the better start has an inner objective more than 10 per observation unit above that of
   * the kept mode returns \f$+\infty\f$ without an inner fit; such a point is not cached. Off by default, so value() is
   * the criterion whatever was evaluated before. fit_marginal() turns it on during its searches. Turning it on forgets
   * the kept mode, so that the first point of a search is never refused.
   * \param on `true` to refuse trials that start too far.
   */
  void set_trial_refusal(bool on) {
    refuse_trials_ = on;
    if (on) kept_ = {};
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief \f$V(u)\f$ at a mode already found, without an inner fit.
   *
   * The inner problem can have several minima at one \f$u\f$, and value() takes the one that its start leads to, which depends
   * on the points evaluated before. Along a direction in which a coefficient goes to infinity every inner fit goes a little
   * further. With the point and the mode of last_outer_hessian() the accessors answer again for that evaluation.
   * \param u Outer vector.
   * \param mode The inner minimum at `u`, of length \f$N\f$; its coordinates estimated on the criterion are taken from `u`.
   * \return \f$V(u)\f$ with this mode.
   */
  double value_at_mode(const optimizers::optimizer_point& u, const std::vector<double>& mode) {
    if (static_cast<int>(mode.size()) != n_)
      throw std::invalid_argument("laplace_marginal_criterion: the mode has length " + std::to_string(mode.size()) +
                                  " and the model has " + std::to_string(n_) + " coordinates");
    struct restore {
      laplace_marginal_criterion& c;
      const bool starts = c.starts_, polish = c.polish_;
      ~restore() { c.starts_ = starts, c.polish_ = polish, c.at_mode_ = false; }
    } const after{*this};
    set_recursion_starts(false);  // drops the evaluation held too
    polish_ = false, at_mode_ = true;
    kept_ = {};
    xhat_ = mode;
    return value(u);
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the last evaluation of the value kept a cold start's optimum.
   * \return `true` when the last evaluation replaced the warm start with one of the cold starts.
   */
  bool last_branch_switch() const { return switched_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether every evaluation of the value on a model with a recursion also runs the inner
   *        fit from the four starts of row_model_start_values() and keeps the lowest optimum (default `true`).
   *
   * With `false` only the warm start runs, and V is smooth in u along a path. fit_marginal() turns it
   * off during its iterations and checks the starts once at the end. Drops the cached evaluation. No
   * effect without a recursion.
   * \param on `false` to run only the warm start.
   */
  void set_recursion_starts(bool on) {
    starts_ = on;
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the starts run at every evaluation (set_recursion_starts()).
   * \return `true` when the starts run at every evaluation of the value.
   */
  bool recursion_starts() const { return starts_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the inner fits of a model with a recursion start from the kept or the predicted mode, as those of every
   *        other model do (default `false`: from the previous mode).
   *
   * The previous mode can be that of a refused trial. search_stalled_recursion() turns it on. Forgets the kept mode.
   * No effect without a recursion.
   * \param on `true` to start from the mode at the last point with derivatives, or from the mode predicted from it.
   */
  void set_recursion_mode_kept(bool on) {
    recursion_mode_kept_ = on;
    kept_ = {};
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Number of starts run beside the warm one: 4 on a model with a recursion that has a start from the data, else 0.
   * \return Number of cold starts.
   */
  int n_recursion_starts() const { return static_cast<int>(cold_.size()); }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Why a model with a recursion has no starts from its data (row_model_start_refused).
   * \return The reason; empty when the starts exist, and on a model without a recursion.
   */
  const std::string& recursion_start_refusal() const { return start_refusal_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Inner value F of the warm fit at the last evaluation that ran the starts (+inf if that fit failed); NaN when the last evaluation did not run them.
   * \return Inner value F of the warm fit, or NaN.
   */
  double last_warm_inner_value() const { return last_warm_inner_value_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Lowest inner value F of the starts at the last evaluation that ran them (+inf if none succeeded); NaN when the last evaluation did not run them.
   * \return Lowest inner value F of the starts, or NaN.
   */
  double last_start_inner_value() const { return last_start_inner_value_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Inner sparse objective holding the penalty terms at the last hyperparameters, and the last assembly.
   * \return Const reference to `inner_objective`.
   */
  const inner_objective& inner() const { return inner_; }

  // ---------------------------------------------------------------- read after a fit
  //
  // At the last point evaluated, with I the observed information of the log-likelihood, S the second derivative of
  // the penalties, H = I + S and P = H^-1 on the free coordinates, zero on the held ones. Everything comes from the factor
  // that the evaluation left: no inner fit and no factorization runs, and the next evaluation is not changed.
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the accessors that read the last point can answer: a point was evaluated and \f$V\f$ is finite there.
   *
   * A setter that drops the cached evaluation also makes it `false`.
   * \return `true` when an evaluation with a finite value is held.
   */
  bool has_point() const { return point_ready_ && level_ >= 0 && std::isfinite(V_); }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The outer vector of the last evaluation, the point that the accessors read.
   * \return \f$u\f$; empty when no evaluation is held.
   */
  const std::vector<double>& last_outer_point() const { return u_last_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The last outer Hessian computed, with its point.
   * \return The record; its vectors are empty before the first Hessian.
   */
  const outer_hessian_record& last_outer_hessian() const { return record_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Pivots of the factor of \f$H\f$ at the mode.
   *
   * At a point where \f$H\f$ is indefinite through one index at its kink they are those of the block without that index.
   * Where \f$H\f$ is singular they are those of the matrix with the increase.
   * \return The pivots. Throws `std::logic_error` when has_point() is `false`, as every accessor below.
   */
  curvature_pivots inner_curvature_pivots() const {
    require_point("inner_curvature_pivots");
    return detail_inner_curvature::pivots_of(ldlt_);
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Pivots of the matrix whose determinant the criterion reads: \f$H\f$, or \f$I_E\f$ under marginal_determinant_information::expected, with the rows of the counted coordinates
   *        (count_held_coordinates()). Where \f$H\f$ is singular they are those of the matrix with the increase.
   * \return The pivots.
   */
  curvature_pivots determinant_pivots() const {
    require_point("determinant_pivots");
    return detail_inner_curvature::pivots_of(det());
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The product \f$P w\f$, one solve with the factor of \f$H\f$.
   *
   * With inner_curvature_directions::off_kinks \f$P\f$ is the inverse restricted to the directions that leave the indices
   * at their kink where they are: \f$P - Z \Sigma^{-1} Z^\top\f$, with \f$A\f$ the rows of the kink map at those indices,
   * \f$Z = P A^\top\f$ and \f$\Sigma = A P A^\top\f$. The observed information is used under
   * marginal_determinant_information::expected too.
   * \param w Vector of length \f$N\f$; its held entries are not read.
   * \param directions The directions that are free.
   * \return \f$P w\f$, zero on held coordinates.
   * \throws std::invalid_argument when \f$H\f$ is indefinite at the mode (one index at its kink) and `directions` is
   *         inner_curvature_directions::all_free, since \f$P\f$ is then no covariance.
   */
  std::vector<double> inverse_curvature_times(
      std::vector<double> w, inner_curvature_directions directions = inner_curvature_directions::all_free) const {
    require_point("inverse_curvature_times");
    require_length(w, n_, "inverse_curvature_times");
    require_directions(directions, "inverse_curvature_times");
    w = hi_times(std::move(w));
    if (directions == inner_curvature_directions::off_kinks) restrict_off_kinks(w);
    return w;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The entry \f$P_{ij}\f$, from the selected inverse (computed by the first call when the derivatives have not).
   *
   * Every pair of coordinates that meet in a unit or in a replicate of a penalty is on the pattern of the factor. A
   * whole column is inverse_curvature_times() of a unit vector.
   * \param i Row.
   * \param j Column.
   * \param directions As in inverse_curvature_times(), with the same refusal.
   * \return \f$P_{ij}\f$; throws `std::out_of_range` outside the pattern of the factor.
   */
  double inverse_curvature_entry(int i, int j,
                                 inner_curvature_directions directions = inner_curvature_directions::all_free) {
    require_point("inverse_curvature_entry");
    require_directions(directions, "inverse_curvature_entry");
    if (i < 0 || i >= n_ || j < 0 || j >= n_)
      throw std::out_of_range("laplace_marginal_criterion::inverse_curvature_entry: a coordinate outside [0, N)");
    if (held_[i] || held_[j]) return 0.0;
    const bool off = directions == inner_curvature_directions::off_kinks && !at_kink_.empty();
    if (off && (fixed_by_kink(i) || fixed_by_kink(j))) return 0.0;
    ensure_observed_selected();
    double p = ldlt_.selected_inverse_entry(i, j);
    if (!off || indefinite_) return p;  // where H is indefinite the factor is that of the block off the kink
    ensure_kink_projection();
    const int z = static_cast<int>(at_kink_.size());
    for (int l = 0; l < z; ++l) p -= kink_projection_[l][i] * zcol_[near_position(at_kink_[l])][j];
    return p;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The observed information \f$\mathcal I\f$ of the log-likelihood at the mode, apart from the penalties.
   * \return Its entries, held coordinates included.
   */
  symmetric_entries log_likelihood_information() const {
    require_point("log_likelihood_information");
    return laplace::engine::log_likelihood_information(inner_);
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The second derivative \f$S\f$ of the penalties at the mode, for a kinked penalty that of its smooth remainder.
   *
   * A term that a penalty adds to the criterion and not to the inner objective is not part of it.
   * \return Its entries, held coordinates included.
   */
  symmetric_entries penalty_curvature() const {
    require_point("penalty_curvature");
    return laplace::engine::penalty_curvature(inner_.penalties(), [&](int j) { return xhat_[j]; }, n_);
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The diagonal of \f$P \mathcal I\f$, with \f$P\f$ on inner_curvature_directions::off_kinks: its sum over the coordinates of a term is the term's effective degrees of freedom.
   *
   * Zero on held coordinates, the ones estimated on the criterion included, and on a coordinate at its kink.
   * \return One number per coordinate.
   */
  std::vector<double> degrees_of_freedom() {
    return degrees_of_freedom_by_coordinate(log_likelihood_information(), [&](int i, int j) {
      return inverse_curvature_entry(i, j, inner_curvature_directions::off_kinks);
    });
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The product \f$J d\f$, with \f$J = \partial \hat x / \partial u\f$ the derivative of the mode in the outer vector: one solve.
   *
   * With \f$s_a = \partial_{u_a} \nabla_x F\f$, \f$J e_a = -P s_a\f$ for a hyperparameter and \f$J e_a = e_c - P H e_c\f$
   * for coordinate \f$c\f$ estimated on the criterion, \f$P\f$ on inner_curvature_directions::off_kinks: an index at its kink
   * does not move, which is the derivative as long as the same indices stay at their kink. Where one is about to
   * leave or to reach its kink the mode has one-sided derivatives only, and this is not detected.
   * \param d Vector of length n_outer().
   * \return \f$J d\f$, of length \f$N\f$.
   */
  std::vector<double> mode_derivative_times(const std::vector<double>& d) const {
    require_point("mode_derivative_times");
    require_length(d, n_outer(), "mode_derivative_times");
    vec r(n_, 0.0);
    for_each_cross_entry([&](int a, int i, double v) { r[i] -= d[a] * v; });
    r = hi_times(std::move(r));
    restrict_off_kinks(r);
    for (std::size_t k = 0; k < psi_.size(); ++k) r[psi_[k]] += d[K() + k];
    return r;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The product \f$J^\top w\f$: one solve, whatever the length of the outer vector.
   * \param w Vector of length \f$N\f$.
   * \return \f$J^\top w\f$, of length n_outer(): for \f$w\f$ the gradient of a function of the coordinates, its derivative in \f$u\f$ through the mode.
   * \see mode_derivative_times()
   */
  std::vector<double> mode_derivative_transpose_times(const std::vector<double>& w) const {
    require_point("mode_derivative_transpose_times");
    require_length(w, n_, "mode_derivative_transpose_times");
    vec y = hi_times(w);
    restrict_off_kinks(y);
    vec o(n_outer(), 0.0);
    for_each_cross_entry([&](int a, int i, double v) { o[a] -= v * y[i]; });
    for (std::size_t k = 0; k < psi_.size(); ++k) o[K() + k] += w[psi_[k]];
    return o;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The whole \f$J\f$, one solve per outer coordinate.
   * \return \f$N \times\f$ n_outer() numbers by columns.
   * \see mode_derivative_times()
   */
  std::vector<double> mode_derivative_matrix() const {
    require_point("mode_derivative_matrix");
    vec J, d(n_outer(), 0.0);
    J.reserve(static_cast<std::size_t>(n_) * d.size());
    for (std::size_t a = 0; a < d.size(); ++a) {
      d[a] = 1.0;
      const vec c = mode_derivative_times(d);
      J.insert(J.end(), c.begin(), c.end());
      d[a] = 0.0;
    }
    return J;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The derivative of the curvature \f$H(\hat x(u), u)\f$ in each outer coordinate, the motion of the mode included.
   *
   * \f$\dot H_a = \partial_{u_a} S + T[v_a]\f$, with \f$\partial_{u_a} S\f$ the derivative of the penalties' curvature at a fixed
   * \f$x\f$ (zero for a coordinate estimated on the criterion), \f$T\f$ the third derivative of the inner objective in \f$x\f$
   * and \f$v_a = J e_a\f$ (mode_derivative_times()). \f$H\f$ is the sum of log_likelihood_information() and
   * penalty_curvature(), with the observed information under marginal_determinant_information::expected too, because
   * it is the matrix whose inverse is \f$P\f$.
   *
   * With a kinked penalty \f$v_a\f$ leaves the indices at their kink where they are. The product \f$y = P w\f$ given to
   * curvature_derivative_entries::quadratic_forms() must then be that of inner_curvature_directions::off_kinks, also
   * where \f$H\f$ is indefinite through an index at its kink and the other inverse is refused.
   *
   * Computed at each call and not kept: one solve per outer coordinate and one outer pass of order 4, which `counts()`
   * includes. No other result of the criterion changes.
   * \param largest The most numbers that the result may hold, n_outer() times the number of positions.
   * \return The entries, held coordinates included. A coordinate without effect on \f$H\f$ has a matrix of zeros.
   * \throws std::length_error above `largest`, before the pass.
   * \throws std::invalid_argument when a penalty has less than three derivatives in the coordinates.
   */
  curvature_derivative_entries curvature_derivative(std::size_t largest = 10'000'000) {
    require_point("curvature_derivative");
    require_beta_order(3, "the derivative of the curvature");
    const int A = n_outer();
    const auto& pen = inner_.penalties();
    // the pairs within a block of a penalty, as column * N + row
    std::vector<long long> pairs;
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& e = pen.evaluator(t);
      for (const auto& rep : pen.terms()[t].replicates)
        for (int g = 0; g < e.n_blocks(); ++g)
          for (int i = e.block_start(g); i < e.block_start(g + 1); ++i)
            for (int j = e.block_start(g); j <= i; ++j)
              pairs.push_back(static_cast<long long>(std::min(rep[i], rep[j])) * n_ + std::max(rep[i], rep[j]));
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    const std::size_t information = model_->information_row.size(), entries = information + pairs.size();
    if (A > 0 && entries > largest / static_cast<std::size_t>(A))
      throw std::length_error("laplace_marginal_criterion::curvature_derivative: " + std::to_string(A) + " matrices of " +
                              std::to_string(entries) + " entries are " + std::to_string(entries * A) +
                              " numbers, above the limit of " + std::to_string(largest));
    curvature_derivative_entries o;
    o.n = n_, o.n_outer = A;
    o.row = model_->information_row, o.column = model_->information_column;
    for (const long long p : pairs) o.row.push_back(static_cast<int>(p % n_)), o.column.push_back(static_cast<int>(p / n_));
    o.value.assign(entries * static_cast<std::size_t>(A), 0.0);
    if (A == 0) return o;

    const vec J = mode_derivative_matrix();
    dev_matrix Vd("laplace::engine::V", n_, A);
    row_model_view::dview xd("laplace::engine::xhat", n_);
    {
      auto hv = Kokkos::create_mirror_view(Vd);
      auto hx = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < n_; ++j) {
        hx(j) = xhat_[j];
        for (int a = 0; a < A; ++a) hv(j, a) = J[j + static_cast<std::size_t>(n_) * a];
      }
      Kokkos::deep_copy(Vd, hv);
      Kokkos::deep_copy(xd, hx);
    }
    // T[v_a] does not read the inverse, which only the outputs left unused here do
    // ponytail: the pass also computes T[v_a, v_b] for every pair; blocks of directions if that shows
    const row_model_view::dview no_inverse("laplace::engine::no_inverse", information);
    vec pass;
    assemble_outer_row_model<List>(*model_, 4, xd, no_inverse, Vd, A, pass);
    ++counts_.outer_passes[1];
    const outer_pass_layout lo{n_, A, static_cast<int>(information)};
    for (int a = 0; a < A; ++a)
      std::copy_n(pass.begin() + lo.third_direction(a), information, o.value.begin() + static_cast<std::size_t>(a) * entries);

    auto at = [&](int a, int r, int c) -> double& {
      const long long p = static_cast<long long>(std::min(r, c)) * n_ + std::max(r, c);
      return o.value[static_cast<std::size_t>(a) * entries + information +
                     static_cast<std::size_t>(std::lower_bound(pairs.begin(), pairs.end(), p) - pairs.begin())];
    };
    vec b, buf;
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& term = pen.terms()[t];
      auto& e = pen.evaluator(t);
      buf.resize(std::max({e.tensor_size(3), e.tensor_size(2), 1}));
      for (const auto& rep : term.replicates) {
        pen.gather([&](int j) { return xhat_[j]; }, t, rep, b);
        if (e.derivative(3, 0, nullptr, b.data(), buf.data()))
          for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double w) {
            const double h = c[0] == c[1] ? w : 0.5 * w;  // w counts both orders of a pair
            for (int a = 0; a < A; ++a) at(a, rep[c[0]], rep[c[1]]) += h * J[rep[c[2]] + static_cast<std::size_t>(n_) * a];
          });
        for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
          const int a = term.theta_source[j];
          if (a < 0 || !e.derivative(2, 1, &j, b.data(), buf.data())) continue;
          const double d1 = hyper_[a].map.inverse_d1(u_last_[a]);
          for_each_penalty_entry(e, 2, buf.data(), [&](const int* c, double v) {
            if (c[0] >= c[1]) at(a, rep[c[0]], rep[c[1]]) += d1 * v;
          });
        }
      }
    }
    return o;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The inner objective \f$F(\hat x)\f$ at the mode, minus the log-likelihood plus every penalty, kinked ones included.
   * \return The value; one evaluation of the penalties, no kernel.
   */
  double inner_value() const {
    require_point("inner_value");
    return value_at_mode();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Iterations of the inner fits that the last evaluation of the value ran, those of the recursion's starts included.
   *
   * With a kinked penalty a Hessian asked after a value fits the same point again, from its mode, and the count is that fit's.
   * \return Number of iterations.
   */
  long inner_iterations() const {
    require_point("inner_iterations");
    return point_iterations_;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The decrement \f$\tfrac12 g^\top P g\f$ of the inner objective at the mode, \f$g\f$ its gradient: the decrease that one more Newton step would predict.
   *
   * With kinks, \f$g\f$ includes the slope of every index off its kink and \f$P\f$ is on inner_curvature_directions::off_kinks;
   * whether the indices at their kink should stay there is not part of it.
   * \return The decrement, in the units of the criterion.
   */
  double inner_decrement() const {
    require_point("inner_decrement");
    return decrement_at_mode();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The kinks that hold the mode: for each index at its kink, the coordinates it reads.
   *
   * One coordinate for a kink per coordinate, those of a row of the map for a penalty through a linear map.
   * \return One list of coordinates per index at its kink; empty without a kinked penalty.
   */
  std::vector<std::vector<int>> coordinates_at_kinks() const {
    require_point("coordinates_at_kinks");
    std::vector<std::vector<int>> o;
    for (int j : at_kink_) o.push_back(kinks_[j].col);
    return o;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether each inner fit ends with one Newton step taken with the factor of \f$H\f$ (default `true`).
   *
   * The inner residual \f$d\f$ enters \f$\tfrac12\log|H|\f$ at first order; the step leaves a
   * residual of the order of \f$\lVert d\rVert^2\f$, at the cost of one more assembly and factorization.
   * \param on `false` to skip the step.
   */
  void set_polishing(bool on) { polish_ = on; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Sets the iteration budget of every inner fit, with kinked penalties too, and drops the cached evaluation.
   *
   * The constructor gives the inner fits of a kinked penalty the larger of `inner_newton.max_iterations` and the default
   * of `proximal_newton_optimizer`; this setter takes the number as it is.
   * \param iterations The budget, at least 1; `std::invalid_argument` otherwise.
   */
  void set_inner_iteration_budget(int iterations) {
    if (iterations < 1)
      throw std::invalid_argument("laplace_marginal_criterion: the budget of the inner fits must be at least 1");
    newton_.max_iterations = prox_.max_iterations = iterations;
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Chooses the optimizer of every inner fit, and drops the cached evaluation.
   *
   * Newton (proximal Newton with kinked penalties) takes its settings from `options`. Any other optimizer runs first, and the
   * Newton fit starts where it ended (fit_inner_with()): the criterion and its derivatives hold at the exact mode only.
   * Without this call the inner fits are those of Newton alone.
   *
   * Throws `std::invalid_argument` when the optimizer does not fit the penalties: with kinks only proximal Newton and the
   * proximal gradient, without kinks neither of them.
   * \param options The optimizer, its settings, and the limits where it leaves them unset.
   */
  void set_inner_optimizer(const inner_optimizer_options& options) {
    const std::string name(optimizers::optimizer_name(options.choice));
    if (optimizers::smooth_choice_of(options.choice).has_value() != kinked_terms_.empty())
      throw std::invalid_argument("laplace_marginal_criterion: the optimizer " + name +
                                  (kinked_terms_.empty() ? " is for an objective with a penalty with kinks"
                                                         : " would leave out the penalty with kinks; proximal_newton and "
                                                           "proximal_gradient can be used"));
    first_.reset();
    if (const auto* newton = std::get_if<optimizers::newton_settings>(&options.choice)) {
      const auto trace = newton_.trace;
      newton_ = optimizers::make_optimizer(*newton, options.limits);
      newton_.trace = trace;
    } else if (const auto* prox = std::get_if<optimizers::proximal_newton_settings>(&options.choice)) {
      const auto trace = prox_.trace;
      prox_ = optimizers::make_optimizer(*prox, options.limits);
      prox_.trace = trace;
    } else {
      first_ = options;
    }
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Sets the curvature of the steps of every inner fit (`row_curvature::observed_else_expected` at first), and drops
   * the cached evaluation.
   *
   * The criterion itself reads the observed curvature at the mode, whatever the steps were.
   * Throws `std::invalid_argument` for `row_curvature::expected` on a model without an expected information.
   * \param curvature Curvature of the steps.
   */
  void set_inner_curvature(row_curvature curvature) {
    inner_.set_curvature(curvature);
    if (composite_) composite_->set_curvature(curvature);
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief How \f$H^{-1}\f$ is formed for the gradient, the passes and the Hessian (default latent_inverse_route::automatic).
   *
   * Both routes give the same criterion and derivatives up to rounding; they differ in memory and time.
   * \param route The route; the one used is reported in marginal_criterion_counts::latent_inverse_used.
   */
  void set_latent_inverse_route(latent_inverse_route route) { route_ = route; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Which information enters \f$\tfrac12\log|\cdot|\f$ (default marginal_determinant_information::observed).
   *
   * With marginal_determinant_information::expected the criterion is \f$V_E(u) = F(\hat x; u) +
   * \tfrac12\log|I_E| - \tfrac q2\log 2\pi\f$, with \f$I_E\f$ the expected information of the units plus the
   * penalties' Hessian at the same inner minimum \f$\hat x\f$, and its exact gradient and Hessian. The
   * observed \f$H\f$ must still be positive definite at \f$\hat x\f$ (the derivatives of \f$\hat x\f$ solve
   * with it); where \f$I_E\f$ is not positive definite or has an entry that is not finite the criterion is
   * \f$+\infty\f$ and marginal_criterion_counts::expected_not_positive_definite counts the point. The passes then
   * need the distrib's expected information to order 2 in its parameters, and the Hessian level runs two
   * order-four passes. Throws `std::invalid_argument` on a model with a recursion (`row_reduction_kind::recursion`),
   * whose expected information is not in this version, and with a distrib that has none (row_curvature). Drops the
   * cached evaluation.
   * \param information The information of the determinant.
   */
  void set_determinant_information(marginal_determinant_information information) {
    if (information == marginal_determinant_information::expected && model_->rec.n_series > 0)
      throw std::invalid_argument(
          "laplace_marginal_criterion: the expected information of a model with a recursion is not in this version");
    if (information == marginal_determinant_information::expected && model_->latent.n_classes > 0)
      throw std::invalid_argument("laplace_marginal_criterion: the expected information of a model with a latent class "
                                  "per group is not in this version");
    if (information == marginal_determinant_information::expected && !kinked_terms_.empty())
      throw std::invalid_argument(
          "laplace_marginal_criterion: the expected information with a penalty with kinks is not in this version");
    if (information == marginal_determinant_information::expected && criterion_terms_)
      throw std::invalid_argument(
          "laplace_marginal_criterion: the expected information with a penalty that has a criterion term is not in this version");
    if (information == marginal_determinant_information::expected)
      detail_rows::check_expected_information<List>(*model_, "laplace_marginal_criterion");
    info_ = information;
    level_ = -1;
    u_last_.clear();
    build_det_inner();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Counts coordinates held at their value in the determinant of the criterion.
   *
   * With a list \f$C\f$ of `fixed` coordinates the criterion is \f$F(\hat x) + \tfrac12\log|H_{DD}| -
   * \tfrac{|D|}2\log 2\pi\f$, where \f$D\f$ joins \f$C\f$ to the \f$q\f$ coordinates that the inner fit estimates.
   * The coordinates of \f$C\f$ keep their value: \f$\hat x\f$ and its derivatives in \f$u\f$ do not change, and only
   * the determinant and its derivatives read the larger matrix. Gradient and Hessian are exact. Under
   * marginal_determinant_information::expected \f$H_{DD}\f$ is the block of \f$I_E\f$. A counted coordinate stands for a
   * parameter that was estimated outside the inner fit and whose column in the predictor is known, such as the place of a
   * jump (\ref engine_common_break_points). Where \f$H_{DD}\f$ is not positive definite the criterion is \f$+\infty\f$.
   * Each value needs one more assembly and one more factorization. Drops the cached evaluation.
   * \param coordinates The list \f$C\f$, which replaces the one before; empty (the default) counts none.
   * \throws std::invalid_argument when a coordinate is outside \f$[0, N)\f$, given twice or not one of the `fixed` ones,
   *         and, for a list that is not empty, with a penalty that has kinks or a criterion term.
   */
  void count_held_coordinates(std::vector<int> coordinates) {
    std::vector<char> outside(held_.begin(), held_.end());
    for (int c : coordinates) {
      if (c < 0 || c >= n_)
        throw std::invalid_argument("laplace_marginal_criterion: a counted coordinate outside [0, N)");
      if (held_[c] && !outside[c])
        throw std::invalid_argument("laplace_marginal_criterion: a counted coordinate given twice");
      if (!held_[c] || std::find(psi_.begin(), psi_.end(), c) != psi_.end())
        throw std::invalid_argument("laplace_marginal_criterion: a counted coordinate must be one of the fixed coordinates");
      outside[c] = 0;
    }
    if (!coordinates.empty() && !kinked_terms_.empty())
      throw std::invalid_argument(
          "laplace_marginal_criterion: a counted coordinate with a penalty with kinks is not in this version");
    if (!coordinates.empty() && criterion_terms_)
      throw std::invalid_argument(
          "laplace_marginal_criterion: a counted coordinate with a penalty that has a criterion term is not in this version");
    counted_ = std::move(coordinates);
    outside_det_ = std::move(outside);
    build_left_out();
    level_ = -1;
    u_last_.clear();
    build_det_inner();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Largest number \f$k\f$ of near kink indices admitted for orthant integration (default 3, admitted 0 to 4).
   *
   * On the orthant route, at a point where \f$k\f$ or the number of indices at their kink exceeds `limit`, the
   * criterion returns \f$+\infty\f$ and increments marginal_criterion_counts::kink_limit_exceeded; the
   * Gaussian-lasso integral sums over \f$2^k\f$ orthants. Under marginal_kink_integral::automatic the limit also
   * chooses the route (see kink_integral_in_use()). On the route of Expectation Propagation the limit does not
   * bound \f$k\f$. Drops the cached evaluation.
   * \param limit The limit, admitted from 0 to 4.
   * \throws std::invalid_argument when `limit` is outside 0 to 4.
   * \see marginal_criterion_counts::kink_limit_exceeded, marginal_criterion_counts::kink_orthants, \ref engine
   */
  void set_kink_orthant_limit(int limit) {
    if (limit < 0 || limit > 4)
      throw std::invalid_argument("laplace_marginal_criterion: the kink orthant limit is admitted from 0 to 4");
    kink_limit_ = limit;
    singular_route_ = evaluated_ = false;
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether the criterion with a kinked penalty carries the cubic correction \f$C_3\f$ (default
   *        marginal_kink_correction::automatic).
   *
   * With `marginal_kink_correction::none`, the criterion is \f$V_B\f$ (`value()` asks order 2 in \f$\beta\f$ and
   * `value_gradient()` asks order 3). With `marginal_kink_correction::cubic`, the criterion is \f$V_B + C_3\f$
   * (`value()` asks order 3 in \f$\beta\f$ and `value_gradient()` asks order 4). With
   * `marginal_kink_correction::automatic`, the correction is `cubic` on the orthant route and `none` on the route
   * of Expectation Propagation (see kink_correction_in_use()). On the route of Expectation Propagation, `cubic`
   * evaluates \f$V_B^{\mathrm{EP}} + C_3^{\mathrm{EP}}\f$ and its exact gradient and Hessian using EP's Gaussian
   * near law in `value()`, `value_gradient()`, and `value_gradient_curvature()`. Without a kinked penalty the switch has no effect,
   * and when no kink index is near its kink (\f$k = 0\f$) \f$C_3 = 0\f$. With a multivariate distrib `cubic` needs
   * distrib::mv_unit_has_triples and parameters that read a linear predictor directly or through a link: for any other
   * vector model the first evaluation throws `std::invalid_argument`, and `none` is to be set. Drops the cached evaluation.
   * \param correction The correction.
   * \see marginal_kink_correction, \ref engine
   */
  void set_kink_correction(marginal_kink_correction correction) {
    correction_ = correction;
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief How the Gaussian-lasso integral is computed (default marginal_kink_integral::automatic).
   *
   * The route of each evaluation is kink_integral_in_use(). Without a kinked penalty the switch has no effect.
   * Drops the cached evaluation.
   * \param integral The route.
   * \see marginal_kink_integral, \ref engine
   */
  void set_kink_integral(marginal_kink_integral integral) {
    integral_ = integral;
    singular_route_ = evaluated_ = false;
    level_ = -1;
    u_last_.clear();
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The route of the Gaussian-lasso integral in use: marginal_kink_integral::orthant_sum or
   *        marginal_kink_integral::expectation_propagation, never `automatic`.
   *
   * An explicit choice of set_kink_integral() is returned as it is. Under marginal_kink_integral::automatic the
   * route is `orthant_sum` when the number \f$K\f$ of kink indices is at most the orthant limit and
   * `expectation_propagation` above; a curvature that is singular at the first evaluation takes
   * `expectation_propagation` for every evaluation after it. Without a kinked penalty (\f$K = 0\f$) it is
   * `orthant_sum`.
   * \see set_kink_integral(), set_kink_orthant_limit(), \ref engine
   */
  marginal_kink_integral kink_integral_in_use() const {
    if (integral_ != marginal_kink_integral::automatic) return integral_;
    if (singular_route_) return marginal_kink_integral::expectation_propagation;
    return static_cast<int>(kinks_.size()) <= kink_limit_ ? marginal_kink_integral::orthant_sum
                                                           : marginal_kink_integral::expectation_propagation;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The correction in use: marginal_kink_correction::none or marginal_kink_correction::cubic, never
   *        `automatic`.
   *
   * `none` without a kinked penalty. Otherwise an explicit choice of set_kink_correction() is returned as it is, and
   * marginal_kink_correction::automatic gives `cubic` on the orthant route and `none` on the route of
   * Expectation Propagation. On a model with a recursion (row_reduction_kind::recursion) with a kinked penalty, an
   * evaluation throws `std::invalid_argument` when this is `cubic` (the cubic correction reads fifth derivatives,
   * which the recursion's outer passes do not give): set marginal_kink_correction::none there.
   * \see set_kink_correction(), kink_integral_in_use(), \ref engine
   */
  marginal_kink_correction kink_correction_in_use() const {
    if (kinked_terms_.empty()) return marginal_kink_correction::none;
    if (correction_ != marginal_kink_correction::automatic) return correction_;
    return ep_on() ? marginal_kink_correction::none : marginal_kink_correction::cubic;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief The natural values \f$\phi_a(u_a)\f$ of the outer hyperparameters at `u`.
   * \param u Outer vector (its first `n_hyperparameters()` entries are read).
   * \return One natural value per outer hyperparameter.
   */
  std::vector<double> natural_hyperparameters(const optimizers::optimizer_point& u) const {
    std::vector<double> h(K());
    for (int a = 0; a < K(); ++a) h[a] = hyper_[a].map.inverse(u(a));
    return h;
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$, returning \f$+\infty\f$ if the inner fit fails or \f$H\f$ is not positive definite
   *        (or, under marginal_determinant_information::expected, \f$I_E\f$ either).
   *
   * Under marginal_kink_correction::cubic with a kinked penalty, asks order 3 in \f$\beta\f$ of every
   * penalty and evaluates \f$V_B + C_3\f$; on the route of Expectation Propagation
   * (`marginal_kink_integral::expectation_propagation`), evaluates \f$V_B^{\mathrm{EP}} + C_3^{\mathrm{EP}}\f$
   * using EP's Gaussian near law.
   *
   * \param u Outer coordinate vector of length `n_outer()`.
   * \return Marginal criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value(const optimizers::optimizer_point& u) {
    if (cubic_on()) require_beta_order(3, "the cubic correction of the value");
    ++counts_.evaluations[0];
    evaluate(u, 0);
    return V_;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$ and writes its exact gradient into `g`.
   *
   * Throws `std::invalid_argument` if any penalty has `beta_regularity()` below \f$3\f$, the order
   * asked by the gradient (\f$4\f$ under marginal_kink_correction::cubic with a kinked penalty). On the route
   * of Expectation Propagation (`marginal_kink_integral::expectation_propagation`) under
   * marginal_kink_correction::cubic, evaluates \f$V_B^{\mathrm{EP}} + C_3^{\mathrm{EP}}\f$ and its exact
   * gradient using EP's Gaussian near law and one adjoint solve of the EP fixed point. If \f$V(u) = +\infty\f$, fills `g` with quiet NaN. Reuses cached results
   * when called at the same `u` as the previous evaluation.
   *
   * \param u Outer coordinate vector of length `n_outer()`.
   * \param g Writable host vector of length `n_outer()` receiving \f$\nabla V(u)\f$.
   * \return Marginal criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value_gradient(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g) {
    if (n_outer() == 0) return value(u);
    require_beta_order(cubic_on() ? 4 : 3, cubic_on() ? "the gradient of the cubic correction" : "the gradient");
    ++counts_.evaluations[1];
    evaluate(u, 1);
    for (int a = 0; a < n_outer(); ++a) g(a) = std::isfinite(V_) ? grad_[a] : std::numeric_limits<double>::quiet_NaN();
    return V_;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$, its exact gradient `g`, and its exact dense Hessian `H`.
   *
   * Under marginal_kink_correction::none with a kinked penalty, computes the exact Hessian of \f$V_B\f$
   * (refitting the cumulants at order 4 if the point was evaluated only at a lower level). Under
   * marginal_kink_correction::cubic, computes the exact Hessian of \f$V_B + C_3\f$ (refitting the cumulants
   * at order 7 when \f$k \ge 1\f$ if the point was evaluated only at a lower level). On the route of
   * Expectation Propagation (`marginal_kink_integral::expectation_propagation`), computes the exact Hessian
   * of \f$V_B^{\mathrm{EP}}\f$ under `none` and of \f$V_B^{\mathrm{EP}} + C_3^{\mathrm{EP}}\f$ under `cubic`. Also throws
   * `std::invalid_argument` if any smooth penalty has `beta_regularity()` below \f$4\f$, the order asked by
   * the Hessian, or if a penalty with an estimated hyperparameter is not \f$C^2\f$ in \f$\theta\f$. If
   * \f$V(u) = +\infty\f$, fills `g` and `H` with quiet NaN. Reuses cached results when called at the same
   * `u` as the previous evaluation (unless a kinked point needs refitting at a higher cumulant order).
   *
   * \param u Outer coordinate vector of length `n_outer()`.
   * \param g Writable host vector of length `n_outer()` receiving \f$\nabla V(u)\f$.
   * \param H Dense outer curvature matrix of size `n_outer()` by `n_outer()` receiving \f$\nabla^2 V(u)\f$.
   * \return Marginal criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value_gradient_curvature(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g,
                                  curvature_type& H) {
    if (n_outer() == 0) return value(u);
    require_beta_order(4, "the Hessian");
    ++counts_.evaluations[2];
    evaluate(u, 2);
    const int A = n_outer();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int a = 0; a < A; ++a) {
      g(a) = std::isfinite(V_) ? grad_[a] : nan;
      for (int b = 0; b < A; ++b) H(a, b) = std::isfinite(V_) ? hess_[a + A * b] : nan;
    }
    return V_;
  }

 private:
  using clock = std::chrono::steady_clock;
  using dev_matrix = Kokkos::View<double**, Kokkos::LayoutLeft, row_model_view::mem>;
  using vec = std::vector<double>;

  const row_model* model_;
  int n_;
  std::vector<penalty_hyperparameter> hyper_;
  std::vector<double> max_outer_step_;  // per hyperparameter, resolved: max_component_step()
  std::vector<int> psi_;
  inner_objective inner_;
  optimizers::newton_optimizer<> newton_;
  std::vector<double> xhat_;
  std::vector<std::vector<double>> cold_;
  std::string start_refusal_;  // why cold_ is empty on a model with a recursion
  bool switched_ = false;
  bool starts_ = true;  // run cold_ at every evaluation of the value (set_recursion_starts)
  bool recursion_mode_kept_ = false;  // set_recursion_mode_kept()
  double last_warm_inner_value_ = std::numeric_limits<double>::quiet_NaN();
  double last_start_inner_value_ = std::numeric_limits<double>::quiet_NaN();
  std::vector<int> held_;
  int q_ = 0;  // integrated coordinates
  bool polish_ = true;
  bool at_mode_ = false;  // value_at_mode(): x0 is the inner minimum
  marginal_criterion_counts counts_;
  std::vector<penalty_term> penalties_;  // for the expected objective, built on demand
  std::vector<int> held_list_;
  Kokkos::View<const int*, row_model_view::mem> left_out_;  // outside_det_ on the device; empty when it has no 1
  std::vector<penalty_term> kinked_terms_;  // the penalties with kinks, in their order among the terms
  bool criterion_terms_ = false;
  int kink_limit_ = 3;
  marginal_kink_correction correction_ = marginal_kink_correction::automatic;
  marginal_kink_integral integral_ = marginal_kink_integral::automatic;
  bool cubic_on() const {
    if (kink_correction_in_use() != marginal_kink_correction::cubic) return false;
    if (model_->rec.n_series > 0 || model_->latent.n_classes > 0)
      throw std::invalid_argument("laplace_marginal_criterion: the cubic correction on a model with a recursion or a "
                                  "latent class per group is not in this version; set marginal_kink_correction::none");
    detail_vector::check_cumulant_model<List>(*model_, "laplace_marginal_criterion");
    return true;
  }
  bool ep_on() const {
    return !kinked_terms_.empty() && kink_integral_in_use() == marginal_kink_integral::expectation_propagation;
  }
  // route B: each kink index j is a functional s_j = a_j' x of the model coordinates (a_j sparse), with
  // its location c_j and rate lambda_j (fixed: a kinked penalty's hyperparameters are fixed)
  using kink_functional = detail_inner_curvature::kink_functional;
  std::vector<kink_functional> kinks_;
  std::optional<row_model_composite_objective<List, optimizers::sparse_curvature_matrix>> composite_;
  optimizers::proximal_newton_optimizer<> prox_{};
  std::optional<inner_optimizer_options> first_;  // the optimizer that runs before newton_ or prox_ (set_inner_optimizer)
  const inner_optimizer_options* first_search() const { return first_ ? &*first_ : nullptr; }
  // at the last point: the near set N and the indices at their kink Z (Z within N), the columns z_j = Hi a_j
  // over N, Sigma_NN (k x k, column-major), and for the gradient the tilted mean of delta and
  // Amat = Sigma^-1 (C - Sigma) Sigma^-1
  std::vector<int> near_, at_kink_;
  std::vector<std::vector<double>> zcol_;
  std::vector<double> sig_, mu_delta_, amat_;
  bool near_active_ = false;
  // route (ii) at the current point (observe_indefinite): ldlt_ holds H_FF, H^-1 = P + ind_sigma_ ind_v_ ind_v_'
  bool indefinite_ = false, ind_near_refused_ = false;
  bool shifted_ = false;
  std::vector<double> kink_shift_;  // one for each kink, 0 when not shifted
  bool singular_route_ = false;     // kept for the life of the object
  bool evaluated_ = false;
  int ind_z_ = -1;
  double ind_sigma_ = 0.0, ind_log_s_ = 0.0;
  std::vector<double> ind_v_;
  marginal_determinant_information info_ = marginal_determinant_information::observed;
  std::vector<int> counted_;       // held coordinates that the determinant contains (count_held_coordinates)
  std::vector<char> outside_det_;  // 1 for a coordinate that the matrix of the determinant leaves out
  // the matrix of the determinant when it is not the H of the inner fit: I_E, or H with the counted coordinates free
  std::optional<row_model_objective<List, optimizers::sparse_curvature_matrix>> det_inner_;
  sparse::sparse_ldlt ldlt_det_;               // the factor of det_inner_'s matrix
  optimizers::sparse_curvature_matrix Hs_det_;  // that matrix at x^
  bool expected() const { return info_ == marginal_determinant_information::expected; }
  bool own_det_matrix() const { return expected() || !counted_.empty(); }
  void build_left_out() {
    left_out_ = {};
    if (std::find(outside_det_.begin(), outside_det_.end(), 1) == outside_det_.end()) return;
    Kokkos::View<int*, row_model_view::mem> lo("laplace::engine::left_out", n_);
    auto h = Kokkos::create_mirror_view(lo);
    for (int j = 0; j < n_; ++j) h(j) = outside_det_[j];
    Kokkos::deep_copy(lo, h);
    left_out_ = lo;
  }
  void build_det_inner() {
    det_inner_.reset();
    if (!own_det_matrix()) return;
    std::vector<int> held;
    for (int c : held_list_)
      if (outside_det_[c]) held.push_back(c);
    det_inner_.emplace(*model_, penalties_, natural_at_zero(hyper_),
                       expected() ? row_curvature::expected : row_curvature::observed_else_expected, held);
  }
  // the factor and the matrix of the determinant: those of the inner fit's H by default, else det_inner_'s
  sparse::sparse_ldlt& det() { return own_det_matrix() ? ldlt_det_ : ldlt_; }
  const sparse::sparse_ldlt& det() const { return own_det_matrix() ? ldlt_det_ : ldlt_; }
  const optimizers::sparse_curvature_matrix& det_matrix() const { return own_det_matrix() ? Hs_det_ : Hs_; }
  // the state at the last point
  std::vector<double> u_last_;
  int level_ = -1;  // -1 nothing, 0 value, 1 gradient, 2 Hessian
  double V_ = 0.0;
  std::vector<double> grad_, hess_;
  sparse::sparse_ldlt ldlt_;
  optimizers::sparse_curvature_matrix Hs_;
  latent_inverse_route route_ = latent_inverse_route::automatic;
  bool selected_ = false;   // the route of the current point
  std::vector<double> Hi_;  // the dense Hi, N x N, column-major
  bool have_hi_ = false, have_selected_ = false, hid_current_ = false, hinfo_current_ = false;
  dev_matrix Hid_;                // the dense Hi on the device (the trace products)
  row_model_view::dview Hinfo_;  // Hi on the information layout, on the device (the passes)

  // what the accessors after a fit keep (their section above)
  outer_hessian_record record_;           // written by hessian()
  bool point_ready_ = false;              // fit_value() returned at u_last_
  bool stop_requested_ = false;           // the trace of an inner fit asked to stop
  long point_iterations_ = 0;             // inner iterations of that call
  // the last point with derivatives, from which the next inner fits start: an optimizer asks for derivatives where it
  // accepts a point, so a refused or failed trial does not replace it. Empty: the start is the previous mode.
  struct kept_mode {
    vec u, x, J;     // x is the mode at u, J its derivative in u, N x A by columns
    double F = 0.0;  // the inner objective at x
  };
  kept_mode kept_;
  bool refuse_trials_ = false;
  bool trial_refused_ = false;  // the last evaluation was refused
  bool have_observed_selected_ = false;   // under own_det_matrix(): ldlt_ holds its selected inverse
  std::vector<vec> kink_projection_;      // Z_Z Sigma_ZZ^-1 by columns, one per index at its kink; empty until asked

  void require_point(const char* who) const {
    if (!has_point())
      throw std::logic_error(std::string("laplace_marginal_criterion::") + who +
                             ": no evaluation with a finite value is held; evaluate the criterion first");
  }
  static void require_length(const vec& w, int n, const char* who) {
    if (static_cast<int>(w.size()) != n)
      throw std::invalid_argument(std::string("laplace_marginal_criterion::") + who + ": a vector of " + std::to_string(n) +
                                  " entries is needed");
  }
  void require_directions(inner_curvature_directions d, const char* who) const {
    if (indefinite_ && d == inner_curvature_directions::all_free)
      throw std::invalid_argument(std::string("laplace_marginal_criterion::") + who +
                                  ": the curvature at the mode is indefinite through coordinate " + std::to_string(ind_z_) +
                                  ", which sits at its kink, so its inverse is no covariance; ask for "
                                  "inner_curvature_directions::off_kinks");
    if (shifted_ && d == inner_curvature_directions::all_free)
      throw std::invalid_argument(std::string("laplace_marginal_criterion::") + who +
                                  ": the curvature at the mode is singular, so it has no inverse; ask for "
                                  "inner_curvature_directions::off_kinks");
  }
  int near_position(int j) const { return static_cast<int>(std::find(near_.begin(), near_.end(), j) - near_.begin()); }
  // coordinate i is one whose own kink holds it
  bool fixed_by_kink(int i) const {
    for (int j : at_kink_)
      if (kinks_[j].unit && kinks_[j].col[0] == i) return true;
    return false;
  }
  // project_off_kinks(), with an exact zero at the coordinates that their own kink holds
  void restrict_off_kinks(vec& w) const {
    project_off_kinks(w);
    for (int j : at_kink_)
      if (kinks_[j].unit) w[kinks_[j].col[0]] = 0.0;
  }
  double value_at_mode() const {
    double f = inner_.last_assembly().value + inner_.penalties().value([&](int j) { return xhat_[j]; });
    const auto zeta = kink_offsets();
    for (std::size_t j = 0; j < kinks_.size(); ++j) f += kinks_[j].rate * std::abs(zeta[j]);
    return f;
  }
  double decrement_at_mode() const {
    vec g = inner_.last_assembly().gradient;
    inner_.penalties().add_gradient([&](int j) { return xhat_[j]; }, [&](int j, double v) { g[j] += v; });
    const auto zeta = kink_offsets();
    for (std::size_t j = 0; j < kinks_.size(); ++j) {
      if (std::find(at_kink_.begin(), at_kink_.end(), static_cast<int>(j)) != at_kink_.end()) continue;
      const double slope = zeta[j] > 0.0 ? kinks_[j].rate : -kinks_[j].rate;
      for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) g[kinks_[j].col[q]] += slope * kinks_[j].val[q];
    }
    for (int j : at_kink_)
      if (kinks_[j].unit) g[kinks_[j].col[0]] = 0.0;  // as in the polishing step
    vec d = hi_times(g);
    restrict_off_kinks(d);
    double s = 0.0;
    for (int j = 0; j < n_; ++j) s += g[j] * d[j];
    return 0.5 * s;
  }
  // the selected inverse of the observed H: det()'s own when that is the matrix, else one of ldlt_
  void ensure_observed_selected() {
    bool& have = own_det_matrix() ? have_observed_selected_ : have_selected_;
    if (!have) have = ldlt_.compute_selected_inverse();
  }
  void ensure_kink_projection() {
    if (!kink_projection_.empty()) return;
    const int z = static_cast<int>(at_kink_.size()), k = static_cast<int>(near_.size());
    vec S(static_cast<std::size_t>(z) * z);
    for (int i = 0; i < z; ++i)
      for (int l = 0; l < z; ++l) S[i + z * l] = sig_[near_position(at_kink_[i]) + k * near_position(at_kink_[l])];
    kink_projection_.assign(z, vec(n_, 0.0));
    for (int l = 0; l < z; ++l) {
      vec e(z, 0.0);
      e[l] = 1.0;
      const auto y = small_solve(z, S, e);
      for (int i = 0; i < z; ++i) {
        const auto& col = zcol_[near_position(at_kink_[i])];
        for (int r = 0; r < n_; ++r) kink_projection_[l][r] += col[r] * y[i];
      }
    }
  }
  // f(a, i, v) for the entries of s_a = d(grad_x F)/du_a: phi'_a d2pen/(dx_i dtheta_j) for a hyperparameter, column c of
  // H (held rows included) for a coordinate c estimated on the criterion
  template <class F>
  void for_each_cross_entry(F&& f) const {
    const auto& pen = inner_.penalties();
    auto x = [&](int j) { return xhat_[j]; };
    vec b, buf;
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& term = pen.terms()[t];
      auto& e = pen.evaluator(t);
      buf.resize(std::max(e.tensor_size(1), 1));
      for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
        const int a = term.theta_source[j];
        if (a < 0) continue;
        const double d1 = hyper_[a].map.inverse_d1(u_last_[a]);
        for (const auto& rep : term.replicates) {
          pen.gather(x, t, rep, b);
          if (e.derivative(1, 1, &j, b.data(), buf.data()))
            for_each_penalty_entry(e, 1, buf.data(), [&](const int* c, double v) { f(a, rep[c[0]], d1 * v); });
        }
      }
    }
    if (psi_.empty()) return;
    std::vector<int> outer(n_, -1);
    for (std::size_t k = 0; k < psi_.size(); ++k) outer[psi_[k]] = K() + static_cast<int>(k);
    const auto& info = inner_.last_assembly().information;
    for (std::size_t q = 0; q < info.size(); ++q) {
      const int r = model_->information_row[q], c = model_->information_column[q];
      if (outer[c] >= 0) f(outer[c], r, info[q]);
      if (r != c && outer[r] >= 0) f(outer[r], c, info[q]);
    }
    pen.for_each_hessian_entry(x, [&](int r, int c, double v) {
      if (outer[c] >= 0) f(outer[c], r, v);
    });
  }

  int K() const { return static_cast<int>(hyper_.size()); }

  // the least beta_regularity of the penalties; each evaluation level asks one order in beta of them
  int beta_regularity_ = distrib::infinitely_smooth;
  void require_beta_order(int order, const char* level) const {
    if (beta_regularity_ < order)
      throw std::invalid_argument(std::string("laplace_marginal_criterion: ") + level + " asks order " +
                                  std::to_string(order) + " in beta of every penalty, and a penalty has beta_regularity " +
                                  std::to_string(beta_regularity_));
  }

  // the penalties of the inner objective: every term when none has kinks (today's path, the same vector);
  // otherwise the smooth terms, after the refusals of the kinked ones
  static std::vector<penalty_term> inner_terms(const std::vector<penalty_term>& p) {
    std::vector<penalty_term> smooth;
    bool kinked = false;
    for (const auto& t : p) {
      if (!t.penalty) throw std::invalid_argument("laplace_marginal_criterion: a term without a penalty");
      const auto& e = *t.penalty;
      if (e.kinks() == penalty::penalty_kink_geometry::none) {
        smooth.push_back(t);
        continue;
      }
      kinked = true;
      check_kinked_term(t);
      penalty_term r = t;
      r.penalty = std::make_shared<detail_inner_curvature::kink_remainder_evaluator>(t.penalty->clone());
      smooth.push_back(std::move(r));
    }
    return kinked ? smooth : p;
  }
  static void check_kinked_term(const penalty_term& t) {
    const auto& e = *t.penalty;
    const std::string who = "laplace_marginal_criterion: ";
    if (e.normalization() == penalty::penalty_normalization::unnormalizable)
      throw std::invalid_argument(who + "an unnormalizable penalty has no marginal likelihood");
    if (e.kinks() == penalty::penalty_kink_geometry::radial)
      throw std::invalid_argument(who + "a penalty with radial kinks (group lasso) has no integral by orthants; give it a "
                                        "smooth penalty or hold its coordinates");
    if (e.kink_slope_kind() != penalty::penalty_kink_slope_kind::finite)
      throw std::invalid_argument(who + "a kink of infinite slope (a cusp, such as powerexp of shape below 1) has no "
                                        "integral by orthants");
    for (int a : t.theta_source)
      if (a >= 0) throw std::invalid_argument(who + "a hyperparameter of a penalty with kinks must be fixed in this version");
    if (e.kinks() == penalty::penalty_kink_geometry::linear_map && kink_map_rank(e) < e.kink_map_rows())
      throw std::invalid_argument(who + "a linear map with kinks of rank below its number of rows");
  }
  // the rank of the kink map D (rows x dim) from its columns D e_j, by elimination with partial pivoting
  static int kink_map_rank(const penalty_evaluator& e) {
    const int r = e.kink_map_rows(), d = e.dim();
    std::vector<double> D(static_cast<std::size_t>(r) * d), u(d, 0.0), s(r);
    double scale = 0.0;
    for (int j = 0; j < d; ++j) {
      u[j] = 1.0;
      e.kink_map_apply(u.data(), s.data());
      u[j] = 0.0;
      for (int i = 0; i < r; ++i) D[i * d + j] = s[i], scale = std::max(scale, std::abs(s[i]));
    }
    int rank = 0;
    for (int j = 0; j < d && rank < r; ++j) {
      int p = rank;
      for (int i = rank + 1; i < r; ++i)
        if (std::abs(D[i * d + j]) > std::abs(D[p * d + j])) p = i;
      if (std::abs(D[p * d + j]) <= 1e-12 * scale) continue;
      for (int k = 0; k < d; ++k) std::swap(D[p * d + k], D[rank * d + k]);
      for (int i = rank + 1; i < r; ++i) {
        const double f = D[i * d + j] / D[rank * d + j];
        for (int k = j; k < d; ++k) D[i * d + k] -= f * D[rank * d + k];
      }
      ++rank;
    }
    return rank;
  }

  static std::vector<int> held_list(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> h = a;
    h.insert(h.end(), b.begin(), b.end());
    return h;
  }
  static std::vector<double> natural_at_zero(const std::vector<penalty_hyperparameter>& h) {
    std::vector<double> v;
    for (const auto& p : h) v.push_back(p.map.inverse(0.0));
    return v;
  }

  // after a stop request or a refused trial: no value, and nothing kept that a later evaluation at the same u could answer from
  void drop_stopped_point() {
    V_ = std::numeric_limits<double>::infinity();
    level_ = -1;
    u_last_.clear();
    point_ready_ = false;
  }
  // whether a stop request ended this inner fit; if so the request is recorded
  bool take_stop(const inner_fit_report& r) {
    if (r.optimizer.status != optimizers::optimizer_status::stopped_by_request) return false;
    ++counts_.inner_stops;
    stop_requested_ = true;
    return true;
  }

  void evaluate(const optimizers::optimizer_point& u, int level) {
    if (stop_requested_) {
      drop_stopped_point();
      return;
    }
    const int A = n_outer();
    bool same = level_ >= 0 && static_cast<int>(u_last_.size()) == A;
    for (int a = 0; same && a < A; ++a) same = u(a) == u_last_[a];
    // the Hessian of V_B reads the cumulants to order 4 (and under the cubic correction to order 7), from one
    // call that also gives log L, the mean and the covariance: a point fitted at a lower order is fitted again
    const bool want4 = level == 2 && !kinked_terms_.empty();
    const bool refit = same && want4 && near_active_ && kink_order_ < (cubic_on() ? 7 : 4);
    if (same && level_ >= level && !refit) return;
    if (!same || refit) {
      u_last_.assign(u.data(), u.data() + A);
      have_hi_ = false, have_selected_ = false, hid_current_ = false, hinfo_current_ = false;
      level_ = 0;
      want_order4_ = want4;
      point_ready_ = false, have_observed_selected_ = false, kink_projection_.clear();
      const long iterations = counts_.inner_iterations;
      fit_value(u);
      if (stop_requested_ || trial_refused_) {
        drop_stopped_point();
        return;
      }
      point_iterations_ = counts_.inner_iterations - iterations;
      point_ready_ = true;
    }
    if (level >= 1 && std::isfinite(V_)) {
      derivatives(level);
      if (level_ < 1) keep_mode();
    }
    level_ = std::max(level_, level);
  }

  void add_inner_counts(const inner_fit_report& r) {
    ++counts_.inner_fits;
    counts_.inner_kernels += r.kernels;
    counts_.inner_kernels.accumulator_route_used = detail_scratch::rows_route(*model_);  // the model's, whether or not this fit launched
    counts_.inner_iterations += r.optimizer.iterations;
    if (r.first_search) {
      ++counts_.first_searches;
      counts_.first_search_iterations += r.first_search->iterations;
      if (!optimizers::optimizer_succeeded(r.first_search->status)) ++counts_.first_searches_not_converged;
    }
    counts_.inner_shifted_iterations += r.optimizer.shifted_iterations;
    counts_.inner_floored_iterations += r.optimizer.floored_iterations;
    counts_.inner_floor_certified_iterations += r.optimizer.floor_certified_iterations;
    counts_.inner_held_restricted_iterations += r.optimizer.held_restricted_iterations;
    counts_.inner_damped_coordinates += r.optimizer.damped_coordinates;
    if (r.optimizer.status == optimizers::optimizer_status::converged_at_resolution) ++counts_.inner_converged_at_resolution;
    if (r.optimizer.decrement_from_prox_mapping) ++counts_.inner_decrement_from_prox_mapping;
  }

  void keep_mode() {
    // With kinks the route is another; with nothing integrated the start is exact. The inner problem of a recursion has
    // several optima, and another start can follow another of them: with it a search of tests/engine/test_recursion_starts.cpp
    // (weak kappa, seed 22) ends without converging. So there only search_stalled_recursion() keeps the mode.
    if (!kinked_terms_.empty() || q_ == 0 || (model_->rec.n_series > 0 && !recursion_mode_kept_)) return;
    const auto t0 = clock::now();
    kept_ = {u_last_, xhat_, mode_derivative_matrix(), inner_value()};
    counts_.start_solves += n_outer();
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
  }
  // the start of the inner fit at u_last_: of the kept mode and the mode predicted from it, x + J (u - u_kept), both with
  // psi at its new value, the one with the lower inner objective. False when a search refuses the point.
  // The limit is 10 per observation unit: on the models tried 1, 10 and 100 end at the same criterion, and without a limit
  // the search on a logistic curve with a smooth of its value does not end, in inner fits that start far away.
  bool start_from_kept(const optimizers::optimizer_vector& x0) {
    if (kept_.u.empty()) return true;
    const auto t0 = clock::now();
    const std::size_t N = static_cast<std::size_t>(n_);
    optimizers::optimizer_vector predicted("predicted mode", n_);
    for (int j = 0; j < n_; ++j) x0(j) = predicted(j) = kept_.x[j];
    for (std::size_t a = 0; a < kept_.u.size(); ++a) {
      const double step = u_last_[a] - kept_.u[a];
      for (int j = 0; j < n_; ++j) predicted(j) += kept_.J[a * N + j] * step;
    }
    for (std::size_t k = 0; k < psi_.size(); ++k) x0(psi_[k]) = predicted(psi_[k]) = u_last_[K() + k];
    const auto objective_at = [&](const optimizers::optimizer_vector& x) {
      const double f = inner_.value(x);
      return std::isfinite(f) ? f : std::numeric_limits<double>::infinity();
    };
    const double kept_value = objective_at(x0), predicted_value = objective_at(predicted);
    counts_.start_value_passes += 2;
    const bool use_predicted = predicted_value < kept_value;
    if (use_predicted) Kokkos::deep_copy(x0, predicted);
    counts_.seconds_inner += std::chrono::duration<double>(clock::now() - t0).count();
    if (refuse_trials_ && !(std::min(kept_value, predicted_value) - kept_.F <= 10.0 * model_->view.n)) {
      ++counts_.refused_trials;
      return false;
    }
    if (use_predicted) ++counts_.predicted_starts;
    return true;
  }

  // the inner fit from x0, or x0 itself where it is the mode
  template <class Objective, class Newton>
  inner_fit_report first_fit(Objective& objective, const optimizers::optimizer_vector& x0, const Newton& newton) {
    if (!at_mode_) return fit_inner_with(objective, x0, newton, first_search());
    inner_fit_report r;
    r.optimizer.point = x0;
    r.optimizer.status = optimizers::optimizer_status::converged;
    return r;
  }

  void fit_value(const optimizers::optimizer_point& u) {
    trial_refused_ = false;
    switched_ = false;
    last_warm_inner_value_ = last_start_inner_value_ = std::numeric_limits<double>::quiet_NaN();
    const auto theta = natural_hyperparameters(u);
    for (double t : theta)
      if (!std::isfinite(t)) {
        V_ = std::numeric_limits<double>::infinity();
        return;
      }
    if (!kinked_terms_.empty()) {
      fit_value_kinked(theta);
      return;
    }
    inner_.set_hyperparameters(theta);
    optimizers::optimizer_vector x0("x0", n_);
    for (int j = 0; j < n_; ++j) x0(j) = xhat_[j];
    for (std::size_t k = 0; k < psi_.size(); ++k) x0(psi_[k]) = u_last_[K() + k];
    if (!start_from_kept(x0)) {
      trial_refused_ = true;
      V_ = std::numeric_limits<double>::infinity();
      return;
    }
    auto t0 = clock::now();
    inner_fit_report r = first_fit(inner_, x0, newton_);
    counts_.seconds_inner += std::chrono::duration<double>(clock::now() - t0).count();
    add_inner_counts(r);
    if (take_stop(r)) return;
    if (starts_ && !cold_.empty()) {
      const double inf = std::numeric_limits<double>::infinity();
      const double warm_val = optimizers::optimizer_succeeded(r.optimizer.status) ? r.optimizer.value : inf;
      double best_cold_val = inf;
      inner_fit_report best_cold;
      bool have_cold = false;
      for (const auto& cs : cold_) {
        for (int j = 0; j < n_; ++j) x0(j) = held_[j] ? xhat_[j] : cs[j];
        for (std::size_t k = 0; k < psi_.size(); ++k) x0(psi_[k]) = u_last_[K() + k];
        t0 = clock::now();
        inner_fit_report rc = fit_inner_with(inner_, x0, newton_, first_search());
        counts_.seconds_inner += std::chrono::duration<double>(clock::now() - t0).count();
        add_inner_counts(rc);
        if (take_stop(rc)) return;
        if (optimizers::optimizer_succeeded(rc.optimizer.status) && rc.optimizer.value < best_cold_val) {
          best_cold_val = rc.optimizer.value;
          best_cold = std::move(rc);
          have_cold = true;
        }
      }
      last_warm_inner_value_ = warm_val;
      last_start_inner_value_ = best_cold_val;
      if (have_cold && best_cold_val < warm_val - 1e-6) {
        r = std::move(best_cold);
        switched_ = true;
        ++counts_.branch_switches;
      }
    }
    // a stall at the resolution of f ends as converged_at_resolution, a success; a status of stalled
    // is a point the optimizer could not certify, a failure like the others
    if (r.optimizer.status == optimizers::optimizer_status::stalled) ++counts_.inner_stalls;
    if (!optimizers::optimizer_succeeded(r.optimizer.status)) {
      ++counts_.inner_failures;
      counts_.last_inner_failure = r.optimizer.status;
      V_ = std::numeric_limits<double>::infinity();
      return;
    }
    for (int j = 0; j < n_; ++j) xhat_[j] = r.optimizer.point(j);
    optimizers::optimizer_vector g("g", n_);
    double F = 0.0;
    // the observed H at x^, then one Newton step with its factor (the polishing step): the inner
    // residual d enters (1/2) log|H| at first order, through tau' d, and the step leaves its square
    for (int step = 0; step < 2; ++step) {
      const auto xv = point_view();
      t0 = clock::now();
      F = inner_.observed_value_gradient_curvature(xv, g, Hs_);
      counts_.seconds_observed += std::chrono::duration<double>(clock::now() - t0).count();
      t0 = clock::now();
      const auto out = ldlt_.factorize(n_, Hs_.col_ptr.data(), Hs_.row_idx.data(), Hs_.values.data());
      const double tf = std::chrono::duration<double>(clock::now() - t0).count();
      counts_.seconds_algebra += tf, counts_.seconds_factorization += tf;
      counts_.factor_nonzeros = ldlt_.factor_nonzeros();
      if (out != sparse::sparse_ldlt_outcome::positive_definite) {
        ++counts_.not_positive_definite;
        V_ = std::numeric_limits<double>::infinity();
        return;
      }
      if (step == 1 || !polish_) break;
      std::vector<double> d(n_);
      for (int j = 0; j < n_; ++j) d[j] = held_[j] ? 0.0 : -g(j);
      ldlt_.solve(d.data());
      for (int j = 0; j < n_; ++j)
        if (!held_[j]) xhat_[j] += d[j];
      ++counts_.polishing_steps;
    }
    if (own_det_matrix()) {
      // I_E, or H with the counted coordinates free, at the same x^ (after the polishing step)
      // ponytail: under counted coordinates this assembles the units again; H_DD could be written from inner_'s assembly
      det_inner_->set_hyperparameters(theta);
      const auto xv = point_view();
      t0 = clock::now();
      if (expected()) (void)det_inner_->value_gradient_curvature(xv, g, Hs_det_);
      else (void)det_inner_->observed_value_gradient_curvature(xv, g, Hs_det_);
      counts_.seconds_observed += std::chrono::duration<double>(clock::now() - t0).count();
      bool finite = true;
      for (double v : Hs_det_.values) finite = finite && std::isfinite(v);
      t0 = clock::now();
      const auto out = finite ? ldlt_det_.factorize(n_, Hs_det_.col_ptr.data(), Hs_det_.row_idx.data(),
                                                         Hs_det_.values.data())
                              : sparse::sparse_ldlt_outcome::not_positive_definite;
      const double tf = std::chrono::duration<double>(clock::now() - t0).count();
      counts_.seconds_algebra += tf, counts_.seconds_factorization += tf;
      if (out != sparse::sparse_ldlt_outcome::positive_definite) {
        ++(expected() ? counts_.expected_not_positive_definite : counts_.not_positive_definite);
        V_ = std::numeric_limits<double>::infinity();
        return;
      }
    }
    V_ = F + 0.5 * det().log_abs_determinant() -
         0.5 * (q_ + static_cast<int>(counted_.size())) * std::log(2.0 * std::numbers::pi);
    if (criterion_terms_) {
      const auto& pen = inner_.penalties();
      std::vector<double> b;
      auto x = [&](int j) { return xhat_[j]; };
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        auto& e = pen.evaluator(t);
        if (!e.has_criterion_term()) continue;
        for (const auto& rep : pen.terms()[t].replicates) {
          pen.gather(x, t, rep, b);
          V_ += e.criterion_term(b.data());
        }
      }
    }
  }

  void effect_starts(std::vector<double>& x) const {
    const auto& pen = inner_.penalties();
    std::vector<double> buf;
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& e = pen.evaluator(t);
      buf.resize(static_cast<std::size_t>(e.dim()));
      if (!e.start_value(buf.data())) continue;
      for (const auto& rep : pen.terms()[t].replicates)
        for (int k = 0; k < e.dim(); ++k) x[rep[k]] = buf[k];
    }
  }

  // ---------------------------------------------------------------- route B (penalties with kinks)
  //
  // The kink functionals of every replicate of every kinked term, from the evaluator's kink map (D by
  // its columns) and its kink_slope at the fixed hyperparameters; indices of rate 0 carry no kink.
  void build_kinks() {
    for (const auto& t : kinked_terms_) {
      auto e = t.penalty->clone();
      e->set_theta(t.theta_value.data());
      detail_inner_curvature::append_kink_functionals(*e, t.replicates, kinks_);
    }
  }
  // s_j - c_j at x^ for every kink index
  std::vector<double> kink_offsets() const {
    std::vector<double> z(kinks_.size());
    for (std::size_t j = 0; j < kinks_.size(); ++j) {
      double s = 0.0;
      for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) s += kinks_[j].val[q] * xhat_[kinks_[j].col[q]];
      z[j] = s - kinks_[j].location;
    }
    return z;
  }
  // an index sits at its kink when s_j = c_j. A kink per coordinate (s_j = x_q) is tested exactly: the
  // proximal step sets x_q to c_j by the same arithmetic that gives c_j (location, or location / w_j
  // through a diagonal map), and the polishing step leaves it there. Through a map with more than one
  // column per row, s_j - c_j carries the rounding of the map, and the test admits 64 eps of
  // |c_j| + sum |a_jq x_q|
  bool at_kink(std::size_t j, double zeta) const {
    return detail_inner_curvature::at_kink(kinks_[j], zeta, [&](int q) { return xhat_[q]; });
  }
  std::vector<double> kink_dense(std::size_t j) const {
    std::vector<double> a(n_, 0.0);
    for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) a[kinks_[j].col[q]] = kinks_[j].val[q];
    return a;
  }
  double kink_dot(std::size_t j, const std::vector<double>& w) const {
    double s = 0.0;
    for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) s += kinks_[j].val[q] * w[kinks_[j].col[q]];
    return s;
  }
  // x = A^-1 b for a small dense k x k matrix (column-major), Gaussian elimination with partial pivoting
  static std::vector<double> small_solve(int k, std::vector<double> A, std::vector<double> b) {
    for (int c = 0; c < k; ++c) {
      int p = c;
      for (int r = c + 1; r < k; ++r)
        if (std::abs(A[r + k * c]) > std::abs(A[p + k * c])) p = r;
      for (int q = 0; q < k; ++q) std::swap(A[c + k * q], A[p + k * q]);
      std::swap(b[c], b[p]);
      for (int r = c + 1; r < k; ++r) {
        const double f = A[r + k * c] / A[c + k * c];
        for (int q = c; q < k; ++q) A[r + k * q] -= f * A[c + k * q];
        b[r] -= f * b[c];
      }
    }
    for (int c = k - 1; c >= 0; --c) {
      for (int q = c + 1; q < k; ++q) b[c] -= A[c + k * q] * b[q];
      b[c] /= A[c + k * c];
    }
    return b;
  }
  // w - Z_Z Sigma_ZZ^-1 A_Z w: the component of w that leaves the indices at their kink where they are
  // (the inverse of H restricted to the coordinates off their kink, applied through Hi; part 2.2 of the note)
  void project_off_kinks(std::vector<double>& w) const {
    const int z = static_cast<int>(at_kink_.size());
    if (z == 0) return;
    std::vector<int> pos(z);
    for (int i = 0; i < z; ++i)
      pos[i] = static_cast<int>(std::find(near_.begin(), near_.end(), at_kink_[i]) - near_.begin());
    std::vector<double> S(static_cast<std::size_t>(z) * z), b(z);
    const int k = static_cast<int>(near_.size());
    for (int i = 0; i < z; ++i) {
      b[i] = kink_dot(at_kink_[i], w);
      for (int l = 0; l < z; ++l) S[i + z * l] = sig_[pos[i] + k * pos[l]];
    }
    const auto y = small_solve(z, S, b);
    for (int i = 0; i < z; ++i)
      for (int r = 0; r < n_; ++r) w[r] -= zcol_[pos[i]][r] * y[i];
  }

  bool record_inner(const inner_fit_report& r) {
    add_inner_counts(r);
    if (r.optimizer.status == optimizers::optimizer_status::stalled) ++counts_.inner_stalls;
    if (!optimizers::optimizer_succeeded(r.optimizer.status)) {
      ++counts_.inner_failures;
      counts_.last_inner_failure = r.optimizer.status;
      return false;
    }
    return true;
  }

  static constexpr double singular_pivot_ratio = 1e-10;

  // adds w * a_j a_j' to a copy of Hs_.values on the lower triangle, skipping held coordinates
  void add_kink_rank1(std::vector<double>& vals, int j, double w) const {
    const auto& k = kinks_[j];
    const std::size_t m = k.col.size();
    for (std::size_t p = 0; p < m; ++p) {
      const int cp = k.col[p];
      if (held_[cp]) continue;
      for (std::size_t q = p; q < m; ++q) {
        const int cq = k.col[q];
        if (held_[cq]) continue;
        const int r = std::max(cp, cq), c = std::min(cp, cq);
        const int* first = Hs_.row_idx.data() + Hs_.col_ptr[c];
        const int* last = Hs_.row_idx.data() + Hs_.col_ptr[c + 1];
        const int* it = std::lower_bound(first, last, r);
        if (it == last || *it != r)
          throw std::logic_error("laplace_marginal_criterion: a kink pair is missing from the pattern of H");
        vals[it - Hs_.row_idx.data()] += w * k.val[p] * k.val[q];
      }
    }
  }

  // f and H_f at x^ (f the smooth part: the likelihood, the smooth penalties and the kinked ones' smooth
  // remainders), then the factor; false when H_f is not positive definite
  bool observe_kinked(optimizers::optimizer_vector& g, double& F) {
    const auto xv = point_view();
    auto t0 = clock::now();
    F = inner_.observed_value_gradient_curvature(xv, g, Hs_);
    counts_.seconds_observed += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    const auto out = ldlt_.factorize(n_, Hs_.col_ptr.data(), Hs_.row_idx.data(), Hs_.values.data());
    const double tf = std::chrono::duration<double>(clock::now() - t0).count();
    counts_.seconds_algebra += tf, counts_.seconds_factorization += tf;
    counts_.factor_nonzeros = ldlt_.factor_nonzeros();
    indefinite_ = false;
    shifted_ = false;
    const bool has_factor = out == sparse::sparse_ldlt_outcome::positive_definite;
    if ((!has_factor || ldlt_.min_pivot_ratio() < singular_pivot_ratio) && observe_singular(has_factor)) return true;
    if (!has_factor) {
      const int r = observe_indefinite();
      if (r > 0) return true;
      if (r == 0) ++counts_.not_positive_definite;
      else ++counts_.kink_indefinite_refused;
      return false;
    }
    return true;
  }

  // Singular H with kinks at zero: adds e_j a_j a_j' at those kinks so H has a factor, and takes e_j back in EP.
  bool observe_singular(bool has_factor) {
    const auto zeta = kink_offsets();
    std::vector<int> z;
    for (std::size_t j = 0; j < kinks_.size(); ++j)
      if (at_kink(j, zeta[j])) z.push_back(static_cast<int>(j));
    if (z.empty()) return false;
    const bool may_switch = integral_ == marginal_kink_integral::automatic && !evaluated_;
    if (!ep_on() && !may_switch) return false;
    std::vector<double> s(z.size()), e(z.size());
    for (std::size_t idx = 0; idx < z.size(); ++idx) {
      const auto& kf = kinks_[z[idx]];
      double sj = std::numeric_limits<double>::infinity();
      for (std::size_t q = 0; q < kf.col.size(); ++q) {
        const double h = Hs_.values[Hs_.col_ptr[kf.col[q]]];
        sj = std::min(sj, h / (kf.val[q] * kf.val[q]));
      }
      s[idx] = sj;
      e[idx] = std::max(0.5 * kf.rate * kf.rate, 1e-4 * sj);
    }
    auto factor_vals = [&](const std::vector<double>& vals) {
      const auto t0 = clock::now();
      const auto out = ldlt_.factorize(n_, Hs_.col_ptr.data(), Hs_.row_idx.data(), vals.data());
      const double tf = std::chrono::duration<double>(clock::now() - t0).count();
      counts_.seconds_algebra += tf, counts_.seconds_factorization += tf;
      return out == sparse::sparse_ldlt_outcome::positive_definite;
    };
    auto fail = [&]() {
      if (has_factor) (void)factor_vals(Hs_.values);
      return false;
    };
    std::vector<double> vals = Hs_.values;
    for (std::size_t idx = 0; idx < z.size(); ++idx) add_kink_rank1(vals, z[idx], 1e-10 * std::max(s[idx], e[idx]));
    if (!factor_vals(vals)) return fail();
    vals = Hs_.values;
    for (std::size_t idx = 0; idx < z.size(); ++idx) add_kink_rank1(vals, z[idx], e[idx]);
    if (!factor_vals(vals)) return fail();
    const bool prev_singular = singular_route_;
    if (!ep_on()) singular_route_ = true;
    if (cubic_on()) {
      singular_route_ = prev_singular;
      return fail();
    }
    kink_shift_.assign(kinks_.size(), 0.0);
    for (std::size_t idx = 0; idx < z.size(); ++idx) kink_shift_[z[idx]] = e[idx];
    shifted_ = true;
    return true;
  }

  // Route (ii): H failed to factor. When exactly one index sits at its kink, a kink per coordinate z, and H_FF (H
  // with row and column z replaced by the identity, same pattern) is positive definite, the factor of H_FF goes in
  // ldlt_ and H^-1 = P + sigma v v' (P = H_FF^-1, zero on z and on held rows; v = e_z - H_FF^-1 h, h = H[F, z];
  // sigma = 1/S, S = H_zz - h' H_FF^-1 h). Every formula of V_B and C3 then holds with this inverse, the
  // one-dimensional integral continued to sigma < 0 (math/gaussian_laplace_basin.hpp). 1: taken; 0: not positive
  // definite as before (no index at its kink, or H_FF not positive definite); -1: refused.
  int observe_indefinite() {
    const auto zeta = kink_offsets();
    std::vector<int> z;
    for (std::size_t j = 0; j < kinks_.size(); ++j)
      if (at_kink(j, zeta[j])) z.push_back(static_cast<int>(j));
    if (z.empty()) return 0;
    if (z.size() > 1 || !kinks_[z[0]].unit || ep_on()) return -1;
    const int c = kinks_[z[0]].col[0];
    std::vector<double> vals = Hs_.values, h(n_, 0.0);
    double hcc = 0.0;
    for (int col = 0; col < n_; ++col)
      for (int p = Hs_.col_ptr[col]; p < Hs_.col_ptr[col + 1]; ++p) {
        const int row = Hs_.row_idx[p];
        if (row != c && col != c) continue;
        if (row == col) hcc = vals[p], vals[p] = 1.0;
        else h[row == c ? col : row] = vals[p], vals[p] = 0.0;
      }
    const auto t0 = clock::now();
    const auto out = ldlt_.factorize(n_, Hs_.col_ptr.data(), Hs_.row_idx.data(), vals.data());
    const double tf = std::chrono::duration<double>(clock::now() - t0).count();
    counts_.seconds_algebra += tf, counts_.seconds_factorization += tf;
    if (out != sparse::sparse_ldlt_outcome::positive_definite) return 0;
    for (int j = 0; j < n_; ++j)
      if (held_[j]) h[j] = 0.0;
    std::vector<double> w = h;
    ldlt_.solve(w.data());
    w[c] = 0.0;
    double S = hcc;
    for (int j = 0; j < n_; ++j) S -= h[j] * w[j];
    if (!(S < 0.0)) return -1;  // S >= 0 where H failed to factor: singular, or the two factors disagree
    ind_v_.assign(n_, 0.0);
    for (int j = 0; j < n_; ++j) ind_v_[j] = held_[j] ? 0.0 : -w[j];
    ind_v_[c] = 1.0;
    ind_z_ = c, ind_sigma_ = 1.0 / S, ind_log_s_ = std::log(-S);
    indefinite_ = true;
    return 1;
  }

  // the near set N, Z within it, the columns z_j and Sigma_NN at x^; false (+inf, counted) when k or |Z|
  // exceeds the limit
  bool near_set(const std::vector<double>& zeta, bool only_at_kink) {
    near_.clear(), at_kink_.clear(), zcol_.clear();
    ind_near_refused_ = false;
    std::vector<int> z;
    for (std::size_t j = 0; j < kinks_.size(); ++j)
      if (at_kink(j, zeta[j])) z.push_back(static_cast<int>(j));
    const bool limited = !ep_on();  // the orthant limit bounds k on the orthant route only
    if (limited && static_cast<int>(z.size()) > kink_limit_) return false;
    // ponytail: one solve per kink index for its variance a_j' Hi a_j; the selected inverse would give the
    // per-coordinate ones without solves if many kinked coordinates make this slow
    for (std::size_t j = 0; j < kinks_.size(); ++j) {
      const bool isz = std::find(z.begin(), z.end(), static_cast<int>(j)) != z.end();
      if (only_at_kink && !isz) continue;
      auto col = hi_times(kink_dense(j));
      const double var = kink_dot(j, col);
      if (indefinite_ && !isz) {
        // beside the index with S < 0: pruned when far in the variance with that index held, a_j' P a_j
        // (positive, since H_FF is), refused otherwise (first version)
        const double av = kink_dot(j, ind_v_), varF = var - ind_sigma_ * av * av;
        if (std::abs(zeta[j]) > kink_pruning_threshold * std::sqrt(varF)) continue;
        ind_near_refused_ = true;
        return false;
      }
      if (isz || std::abs(zeta[j]) <= kink_pruning_threshold * std::sqrt(var)) {
        near_.push_back(static_cast<int>(j));
        if (isz) at_kink_.push_back(static_cast<int>(j));
        zcol_.push_back(std::move(col));
        if (limited && static_cast<int>(near_.size()) > kink_limit_) return false;
      }
    }
    const int k = static_cast<int>(near_.size());
    sig_.assign(static_cast<std::size_t>(k) * k, 0.0);
    for (int i = 0; i < k; ++i)
      for (int l = 0; l < k; ++l) sig_[i + k * l] = kink_dot(near_[i], zcol_[l]);
    return true;
  }
  static constexpr double kink_pruning_threshold = 7.5;  // z*, fixed (decided 2026-12-07)

  void fit_value_kinked(const std::vector<double>& theta) {
    switched_ = false;
    last_warm_inner_value_ = last_start_inner_value_ = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    near_active_ = false, cubic_active_ = false, C3_ = 0.0, indefinite_ = false, shifted_ = false;
    near_.clear(), at_kink_.clear(), zcol_.clear();
    inner_.set_hyperparameters(theta);
    composite_->set_hyperparameters(theta);
    optimizers::optimizer_vector x0("x0", n_);
    for (int j = 0; j < n_; ++j) x0(j) = xhat_[j];
    for (std::size_t k = 0; k < psi_.size(); ++k) x0(psi_[k]) = u_last_[K() + k];
    auto t0 = clock::now();
    inner_fit_report r = first_fit(*composite_, x0, prox_);
    counts_.seconds_inner += std::chrono::duration<double>(clock::now() - t0).count();
    if (take_stop(r)) {
      add_inner_counts(r);
      return;
    }
    if (starts_ && !cold_.empty()) {
      const double warm_val = optimizers::optimizer_succeeded(r.optimizer.status) ? r.optimizer.value : inf;
      double best_cold_val = inf;
      inner_fit_report best_cold;
      bool have_cold = false;
      for (const auto& cs : cold_) {
        for (int j = 0; j < n_; ++j) x0(j) = held_[j] ? xhat_[j] : cs[j];
        for (std::size_t k = 0; k < psi_.size(); ++k) x0(psi_[k]) = u_last_[K() + k];
        t0 = clock::now();
        inner_fit_report rc = fit_inner_with(*composite_, x0, prox_, first_search());
        counts_.seconds_inner += std::chrono::duration<double>(clock::now() - t0).count();
        if (take_stop(rc)) {
          add_inner_counts(r), add_inner_counts(rc);
          if (have_cold) add_inner_counts(best_cold);
          return;
        }
        if (optimizers::optimizer_succeeded(rc.optimizer.status) && rc.optimizer.value < best_cold_val) {
          if (have_cold) add_inner_counts(best_cold);
          best_cold_val = rc.optimizer.value;
          best_cold = std::move(rc);
          have_cold = true;
        } else {
          add_inner_counts(rc);
        }
      }
      last_warm_inner_value_ = warm_val;
      last_start_inner_value_ = best_cold_val;
      if (have_cold && best_cold_val < warm_val - 1e-6) {
        add_inner_counts(r);
        r = std::move(best_cold);
        switched_ = true;
        ++counts_.branch_switches;
      } else if (have_cold) {
        add_inner_counts(best_cold);
      }
    }
    V_ = inf;
    if (!record_inner(r)) return;
    for (int j = 0; j < n_; ++j) xhat_[j] = r.optimizer.point(j);
    optimizers::optimizer_vector g("g", n_);
    double F = 0.0;
    std::vector<double> zeta;
    // the observed f and H_f at x^, then one Newton step on the coordinates off their kink (the
    // polishing step), the indices at their kink held there
    for (int step = 0; step < 2; ++step) {
      if (!observe_kinked(g, F)) return;
      zeta = kink_offsets();
      if (step == 1 || !polish_) break;
      if (!near_set(zeta, true)) {
        ++(ind_near_refused_ ? counts_.kink_indefinite_refused : counts_.kink_limit_exceeded);
        return;
      }
      std::vector<double> d(n_, 0.0);
      for (int j = 0; j < n_; ++j) d[j] = held_[j] ? 0.0 : -g(j);
      for (std::size_t j = 0; j < kinks_.size(); ++j) {
        if (std::find(at_kink_.begin(), at_kink_.end(), static_cast<int>(j)) != at_kink_.end()) continue;
        const double sg = zeta[j] > 0.0 ? 1.0 : -1.0;
        for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) d[kinks_[j].col[q]] -= kinks_[j].rate * sg * kinks_[j].val[q];
      }
      // the slope of a coordinate at its kink is no part of the step; through an H close to singular it would leave rounding
      for (int j : at_kink_)
        if (kinks_[j].unit) d[kinks_[j].col[0]] = 0.0;
      restrict_off_kinks(d = hi_times(d));  // a coordinate at its kink stays exactly there
      // a step that carries an index across its kink is not taken
      bool crosses = false;
      for (std::size_t j = 0; j < kinks_.size(); ++j) {
        if (std::find(at_kink_.begin(), at_kink_.end(), static_cast<int>(j)) != at_kink_.end()) continue;
        const double z2 = zeta[j] + kink_dot(j, d);
        crosses = crosses || z2 * zeta[j] <= 0.0;
      }
      if (crosses) {
        ++counts_.polishing_steps_across_kink;
        break;
      }
      for (int j = 0; j < n_; ++j)
        if (!held_[j]) xhat_[j] += d[j];
      ++counts_.polishing_steps;
    }
    t0 = clock::now();
    if (!near_set(zeta, false)) {
      ++(ind_near_refused_ ? counts_.kink_indefinite_refused : counts_.kink_limit_exceeded);
      return;
    }
    evaluated_ = true;
    const int k = static_cast<int>(near_.size());
    counts_.kink_coordinates_near += k;
    counts_.kink_coordinates_pruned += static_cast<long>(kinks_.size()) - k;
    // g~ = g plus the linear parts of the pruned indices, h = Hi g~, and the pruned |.| back into F
    std::vector<double> gt(n_, 0.0);
    for (int j = 0; j < n_; ++j) gt[j] = held_[j] ? 0.0 : g(j);
    double Fp = 0.0;
    for (std::size_t j = 0; j < kinks_.size(); ++j) {
      if (std::find(near_.begin(), near_.end(), static_cast<int>(j)) != near_.end()) continue;
      const double sg = zeta[j] > 0.0 ? 1.0 : -1.0;
      Fp += kinks_[j].rate * std::abs(zeta[j]);
      for (std::size_t q = 0; q < kinks_[j].col.size(); ++q) gt[kinks_[j].col[q]] += kinks_[j].rate * sg * kinks_[j].val[q];
    }
    const auto h = hi_times(gt);
    double gh = 0.0;
    for (int j = 0; j < n_; ++j) gh += gt[j] * h[j];
    double logL = 0.0;
    mu_delta_.assign(n_, 0.0);
    for (int j = 0; j < n_; ++j) mu_delta_[j] = -h[j];
    amat_.assign(static_cast<std::size_t>(k) * k, 0.0);
    if (k > 0) {
      // the law of the k functionals, the kink at 0: b ~ N(m, Sigma_NN) exp(-sum lambda |b|)
      std::vector<double> m(k), lam(k), Sp(k * (k + 1) / 2);
      for (int i = 0; i < k; ++i) {
        m[i] = zeta[near_[i]] - kink_dot(near_[i], h);
        lam[i] = kinks_[near_[i]].rate;
        for (int l = 0; l <= i; ++l) Sp[i * (i + 1) / 2 + l] = sig_[i + k * l];
      }
      // under the cubic correction one call to order 5 (or 7 when the Hessian is asked) gives log L, the mean
      // and the covariance, and the cumulants of orders 3 to 5 (or 7) that C3 and its derivatives read (orders
      // 3 to 7 take one rule, orders 1 and 2 another: value and gradient read the same call)
      // (the Hessian of V_B, under none, asks order 4: its third and fourth cumulants)
      const int order = cubic_on() ? (want_order4_ ? 7 : 5) : want_order4_ ? 4 : 2;
      kink_order_ = order;
      std::vector<double> kap;
      if (indefinite_) {
        // route (ii): k = 1, sigma = 1/S < 0, the integral continued (its cumulants are the m-derivatives of log L,
        // so V_B's and C3's formulas hold unchanged); no basin when a slack is not positive
        kap.assign(order + 1, 0.0);
        logL = math::gaussian_laplace_basin_cumulants(order, m[0], Sp[0], lam[0], kap.data());
        if (order >= 5) kap_ = kap;
        if (order == 4) kap3_ = unpack_cumulant(k, 3, kap), kap4_ = unpack_cumulant(k, 4, kap);
        if (!std::isfinite(logL)) {
          ++counts_.kink_indefinite_refused;
          return;
        }
      } else if (ep_on()) {
        // Expectation Propagation: log Z_EP, mean and covariance in the layout of the order-2 cumulants, cold
        // start at every point so that V is a function of u; the gradient of V_B reads only these
        kap.assign(binom(k + 2, 2), 0.0);
        ep_w_.assign(math::gaussian_laplace_ep_scratch(k), 0.0);
        ep_lam_ = lam;
        math::gaussian_laplace_ep_status st;
        std::vector<double> eps_near;
        if (shifted_) {
          eps_near.resize(k);
          for (int i = 0; i < k; ++i) eps_near[i] = kink_shift_[near_[i]];
        }
        logL = math::gaussian_laplace_ep_cumulants(k, m.data(), Sp.data(), lam.data(), kap.data(), ep_w_.data(), &st,
                                                   shifted_ ? eps_near.data() : nullptr);
        ++counts_.kink_ep_calls;
        counts_.kink_ep_sweeps += st.sweeps;
        if (st.converged && st.damping < 1.0) ++counts_.kink_ep_damped;
        if (!st.converged || !std::isfinite(logL)) {
          ++counts_.kink_ep_not_converged;
          return;
        }
      } else {
        kap.assign(binom(k + order, order), 0.0);
        std::vector<double> w(math::gaussian_laplace_scratch(k, order));
        logL = math::gaussian_laplace_cumulants(k, order, m.data(), Sp.data(), lam.data(), kap.data(), w.data());
        if (order >= 5) kap_ = kap;
        if (order == 4) kap3_ = unpack_cumulant(k, 3, kap), kap4_ = unpack_cumulant(k, 4, kap);
        counts_.kink_orthants += 1L << k;
        if (!std::isfinite(logL)) {
          ++counts_.not_positive_definite;
          ++counts_.kink_integral_not_finite;
          return;
        }
      }
      // b = Sigma^-1 (mu_b - m), mu_delta = -h + Z_N b; Amat = Sigma^-1 (C - Sigma) Sigma^-1
      std::vector<double> dm(k), C(static_cast<std::size_t>(k) * k);
      for (int i = 0; i < k; ++i) dm[i] = kap[1 + i] - m[i];
      for (int i = 0, q = k + 1; i < k; ++i)
        for (int l = i; l < k; ++l, ++q) C[i + k * l] = C[l + k * i] = kap[q] - sig_[i + k * l];
      const auto bb = small_solve(k, sig_, dm);
      for (int i = 0; i < k; ++i)
        for (int r2 = 0; r2 < n_; ++r2) mu_delta_[r2] += zcol_[i][r2] * bb[i];
      std::vector<double> X(static_cast<std::size_t>(k) * k), col(k);
      for (int l = 0; l < k; ++l) {  // X = Sigma^-1 (C - Sigma), then Amat = X Sigma^-1 = (Sigma^-1 X')'
        for (int i = 0; i < k; ++i) col[i] = C[i + k * l];
        const auto x = small_solve(k, sig_, col);
        for (int i = 0; i < k; ++i) X[i + k * l] = x[i];
      }
      for (int l = 0; l < k; ++l) {
        for (int i = 0; i < k; ++i) col[i] = X[l + k * i];
        const auto x = small_solve(k, sig_, col);
        for (int i = 0; i < k; ++i) amat_[i + k * l] = x[i];
      }
      near_active_ = true;
    }
    // F of inner_ holds the smooth remainders without any |.|: V_B = F_total - sum_N lambda |s - c| - ...
    // takes back the pruned indices' |.| only
    const double tk = std::chrono::duration<double>(clock::now() - t0).count();
    counts_.seconds_kink_integration += tk, counts_.seconds_algebra += tk;
    // on route (ii) the factor is that of H_FF: log|H| = log|H_FF| + log|S|
    const double logdet = ldlt_.log_abs_determinant() + (indefinite_ ? ind_log_s_ : 0.0);
    V_ = F + Fp - 0.5 * gh + 0.5 * logdet - 0.5 * q_ * std::log(2.0 * std::numbers::pi) - logL;
    if (cubic_on() && k > 0) {
      cubic_value();
      V_ += C3_;
    }
    // F and g~' H^-1 g~ / 2 cancel: with a mode that rounding does not resolve nothing is left of their difference
    const double resolution = std::numeric_limits<double>::epsilon() * std::abs(value_at_mode());
    if (!(decrement_at_mode() <= 10.0 * std::max(prox_.stop_rule.tolerance, resolution))) {
      ++counts_.kink_mode_not_resolved;
      V_ = inf;
      return;
    }
    if (indefinite_ && std::isfinite(V_)) ++counts_.kink_indefinite_points;
    if (shifted_ && std::isfinite(V_)) ++counts_.kink_shifted_points;
  }

  // the second moment of delta under the tilted law, entry (i, j): Hi_ij on the default path and with N
  // empty, Hi_ij + (Z_N Amat Z_N')_ij + mu_i mu_j otherwise
  double mhat(int i, int j) const {
    if (!near_active_) return hi(i, j);
    const int k = static_cast<int>(near_.size());
    double s = hi(i, j) + mu_delta_[i] * mu_delta_[j];
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b) s += zcol_[a][i] * amat_[a + k * b] * zcol_[b][j];
    return s;
  }

  optimizers::optimizer_vector point_view() const {
    optimizers::optimizer_vector x("xhat", n_);
    for (int j = 0; j < n_; ++j) x(j) = xhat_[j];
    return x;
  }


  // Hi_ij, zero on held rows and columns, from the route of the current point: the inverse of the matrix of
  // the determinant (H, or I_E under expected)
  double hi(int i, int j) const {
    if (!selected_) return Hi_[i + static_cast<std::size_t>(n_) * j];
    return outside_det_[i] || outside_det_[j] ? 0.0 : det().selected_inverse_entry(i, j);
  }
  // Hi w, Hi padded with zeros on held rows and columns: one solve (H is the identity on them); always the
  // observed H, whose inverse gives the directions v_a and x^_ab
  std::vector<double> hi_times(std::vector<double> w) const {
    for (int j = 0; j < n_; ++j)
      if (held_[j]) w[j] = 0.0;
    double vw = 0.0;  // route (ii): Hi w = P w + sigma v (v' w), P w by the factor of H_FF with w_z = 0
    if (indefinite_) {
      for (int j = 0; j < n_; ++j) vw += ind_v_[j] * w[j];
      w[ind_z_] = 0.0;
    }
    ldlt_.solve(w.data());
    if (indefinite_) {
      w[ind_z_] = 0.0;
      for (int j = 0; j < n_; ++j) w[j] += ind_sigma_ * ind_v_[j] * vw;
    }
    for (int j = 0; j < n_; ++j)
      if (held_[j]) w[j] = 0.0;
    return w;
  }
  // the dense Hi of the determinant's matrix: one solve for each free coordinate
  // ponytail: N^2 memory and N solves: the dense route, kept as the reference of the selected one.
  void dense_inverse() {
    const int N = n_;
    Hi_.assign(static_cast<std::size_t>(N) * N, 0.0);
    std::vector<double> b(N);
    for (int j = 0; j < N; ++j) {
      if (outside_det_[j]) continue;
      std::fill(b.begin(), b.end(), 0.0);
      b[j] = 1.0;
      if (indefinite_) b = hi_times(b);  // route (ii): the rank-one term
      else det().solve(b.data());
      for (int i = 0; i < N; ++i) Hi_[i + static_cast<std::size_t>(N) * j] = outside_det_[i] ? 0.0 : b[i];
    }
    have_hi_ = true;
  }

  // a group of two roles (x, y), x <= y, of weight w from for_each_penalty_split, for a callback g that is not
  // symmetric in them: g(x, y, w) when x == y, else g(x, y, w / 2) and g(y, x, w / 2) (the halving is exact)
  template <class G>
  static void over_pair_orders(int x, int y, double w, G&& g) {
    if (x == y) return g(x, y, w);
    g(x, y, 0.5 * w);
    g(y, x, 0.5 * w);
  }

  // a sparse symmetric matrix as a list of entries (both triangles)
  struct entry_list {
    std::vector<int> r, c;
    std::vector<double> v;
    void add(int i, int j, double x) { r.push_back(i), c.push_back(j), v.push_back(x); }
    vec times(const vec& w, int N) const {
      vec o(N, 0.0);
      for (std::size_t k = 0; k < v.size(); ++k) o[r[k]] += v[k] * w[c[k]];
      return o;
    }
  };

  // what the penalties give to the derivatives at x^ (section comment at the top)
  struct penalty_parts {
    vec P;                          // P_a
    std::vector<vec> s;             // s_a
    std::vector<entry_list> E;      // E_a
    std::vector<vec> tau_a;         // tau^(a)
    vec tau;                        // the penalties' share of tau
    std::vector<entry_list> Tv;     // T_pen[v_a]
    vec Pab;                        // P_ab, pairs a <= b of hyperparameters
    std::vector<vec> sab;           // s_ab
    std::vector<entry_list> Eab;    // E_ab
    std::vector<vec> Tvv;           // T_pen[v_a, v_b], pairs a <= b of all outer coordinates
    vec Qvv;                        // Q_pen[Hi; v_a, v_b]
  };

  // the outer hyperparameter of each hyperparameter of a term, with phi' and phi''
  void chain(const optimizers::optimizer_point& u, vec& d1, vec& d2) const {
    d1.assign(K(), 0.0), d2.assign(K(), 0.0);
    for (int a = 0; a < K(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a)), d2[a] = hyper_[a].map.inverse_d2(u(a));
  }

  // the cubic correction at the current point (k > 0): the packed cumulants of y to order 5 and their full
  // tensors of orders 3 to 5, B, tau = T[., S2], phi = Q[., E3], T[w_i, w_j, .], T[mu], Tw, and for the gradient
  // sigma, Omega's factors and W's
  struct ctc_product {
    bool dense = false;
    vec w0;
    std::vector<vec> wy;
    std::vector<double> wg;
  };
  bool cubic_active_ = false, w_stale_ = false;
  // C3 with a Gaussian near law (the route of Expectation Propagation): the cumulants of the near functionals of
  // orders 3 and above are zero, so the passes carry only mu (cubic_J_ = 1 vector w instead of k + 1)
  bool cubic_gauss_ = false;
  int cubic_J_ = 1;
  std::vector<double> ep_w_;  // the workspace of the last call of Expectation Propagation (its sites and moments)
  std::vector<double> ep_lam_;  // the rates of that call
  // per outer coordinate a: the tilt (c_a, M_a) of the near law and the sites' part of EP's tangent along it
  std::vector<vec> ep_cdir_, ep_bhb_, ep_dmu_s_, ep_dV_s_;
  vec ep_gc_, ep_gM_;  // the sites' part (g_c, g_M) of the adjoint of C3 on this route
  bool want_order4_ = false;  // the next fit calls the cumulants to order 4 (the Hessian of V_B)
  int kink_order_ = 2;        // the order of the cumulants' call at the current point
  double C3_ = 0.0;
  vec kap_, kap3_, kap4_, kap5_, kap6_, kap7_, ctau_, cphi_, tw_, sigma_, omg_, omh_;
  std::vector<vec> bcol_, cww_, omp_;
  entry_list tmu_;
  ctc_product wctc_;

  // mhat less Omega = Cov(d d', R) under the cubic correction: the matrix the gradient's order-3 pass, trE and
  // the penalties' tau read (Hi itself on the default path)
  double mfill(int i, int j) const { return cubic_active_ ? mhat(i, j) - omega(i, j) : mhat(i, j); }

  // ---------------------------------------------------------------- the cubic correction C3
  //
  // d = x - x^ under the tilted law: mean mu (mu_delta_), covariance C = Hi + Z_N Amat Z_N', second moment
  // S2 = C + mu mu' (mhat), cumulants of order r >= 3 equal to B^(x)r kappa_r(y), B = Z_N Sigma^-1 (bcol_),
  // kappa_r(y) those of the tilted law of the k near functionals. T and Q are the third and fourth derivatives
  // of f (the likelihood, the smooth penalties and the kinked ones' smooth remainders), w = [mu, B_1, .., B_k]
  // (J = k + 1 vectors), Tw_ijl = T[w_i, w_j, w_l], tau = T[., S2], phi = Q[., E3] with
  // E3 = E[d (x) d (x) d] = 3 sym(mu (x) S2) - 2 mu^3 + K3. Then
  //   C3 = E[T[d, d, d]] / 6 = (3 mu' tau - 2 Tw_000 + sum kappa3_abc Tw_abc) / 6,
  //   dC3/du_a = E[dR_a] - Cov(R, dQ_a)
  //            = phi' v_a / 6 - tau' v_a^f / 2 - s_a' sigma - (<E_a, Omega> + T[., Omega]' v_a) / 2 + d_a T_pen[E3] / 6
  // with sigma = Cov(d, R) and Omega = Cov(d d', R):
  //   sigma = T[K4 .] / 6 + T[K3 ., mu] / 2 + C tau / 2,
  //   6 Omega = T:K5 + (u mu' + mu u') + 3 T[K4 :, mu] + 3 (Y + Y') + 3 K3 . tau + 3 (psi mu' + mu psi')
  //             + 6 C T[mu] C + 3 (C tau mu' + mu tau' C),
  //   u = T:K4, Y = sum T_ijl K3_ijm C_ln, psi = sum T_ijl K3_ijm mu_l.
  // The order-3 pass of the gradient reads S2 - Omega, so that the default formula carries the Omega terms.
  static int binom(int n, int r) {
    long v = 1;
    for (int i = 1; i <= r; ++i) v = v * (n - r + i) / i;
    return static_cast<int>(v);
  }
  // the full tensor (k^n numbers, row-major) of the order-n block of gaussian_laplace_cumulants' packed array
  static vec unpack_cumulant(int k, int n, const vec& kap) {
    int size = 1;
    for (int r = 0; r < n; ++r) size *= k;
    vec full(size, 0.0);
    int t[8] = {0, 0, 0, 0, 0, 0, 0, 0}, c[8];
    int q = binom(k + n - 1, n - 1);
    while (true) {
      const double v = kap[q++];
      std::copy(t, t + n, c);
      do {
        int f = 0;
        for (int r = 0; r < n; ++r) f = f * k + c[r];
        full[f] = v;
      } while (std::next_permutation(c, c + n));
      int i = n - 1;
      while (i >= 0 && t[i] == k - 1) --i;
      if (i < 0) break;
      ++t[i];
      for (int r = i + 1; r < n; ++r) t[r] = t[i];
    }
    return full;
  }
  // H^-1 by the route of this point, once per point
  void ensure_inverse() {
    const auto t0 = clock::now();
    // automatic takes the selected route at every level: H^-1 on the pattern of the factor, no dense N x N inverse
    // ponytail: route (ii) takes the dense route (N solves, N^2 memory): the selected inverse of the H_FF factor
    // would need the rank-one term in every selected derivative; worth it only if such points meet large models
    selected_ = route_ != latent_inverse_route::dense && !indefinite_;
    counts_.latent_inverse_used = selected_ ? latent_inverse_route::selected : latent_inverse_route::dense;
    if (selected_ ? !have_selected_ : !have_hi_) {
      if (selected_) have_selected_ = det().compute_selected_inverse();
      else dense_inverse();
      counts_.seconds_inverse += std::chrono::duration<double>(clock::now() - t0).count();
    }
  }
  // Hinfo_ = m(r, c) on the information layout, on the device
  template <class F>
  void fill_hinfo(F&& m) {
    const auto td = clock::now();
    const int I = model_->view.information_size;
    if (static_cast<int>(Hinfo_.extent(0)) != I) Hinfo_ = row_model_view::dview("laplace::engine::Hi_information", I);
    auto h = Kokkos::create_mirror_view(Hinfo_);
    for (int q = 0; q < I; ++q) h(q) = m(model_->information_row[q], model_->information_column[q]);
    Kokkos::deep_copy(Hinfo_, h);
    counts_.seconds_to_device += std::chrono::duration<double>(clock::now() - td).count();
  }
  const vec& wvec(int j) const { return j == 0 ? mu_delta_ : bcol_[j - 1]; }
  int wpair(int i, int j) const {  // pair i <= j of the J vectors, lexicographic
    if (i > j) std::swap(i, j);
    const int J = cubic_J_;
    return i * J - i * (i - 1) / 2 + (j - i);
  }
  double tw(int i, int j, int l) const {
    const int J = cubic_J_;
    return tw_[(i * J + j) * J + l];
  }
  double k3(int a, int b, int c) const {
    const int k = static_cast<int>(bcol_.size());
    return kap3_[(a * k + b) * k + c];
  }
  // E3_rst = mu_r S2_st + mu_s S2_rt + mu_t S2_rs - 2 mu_r mu_s mu_t + sum kappa3_abc B_a,r B_b,s B_c,t
  double e3(int r, int s, int t) const {
    const auto& m = mu_delta_;
    double v = m[r] * mhat(s, t) + m[s] * mhat(r, t) + m[t] * mhat(r, s) - 2.0 * m[r] * m[s] * m[t];
    const int k = cubic_gauss_ ? 0 : static_cast<int>(bcol_.size());
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b)
        for (int c = 0; c < k; ++c) v += k3(a, b, c) * bcol_[a][r] * bcol_[b][s] * bcol_[c][t];
    return v;
  }
  // C w = Hi w + Z_N Amat Z_N' w
  vec c_times(const vec& w) const {
    vec o = hi_times(w);
    const int k = static_cast<int>(near_.size());
    std::vector<double> zw(k, 0.0);
    for (int a = 0; a < k; ++a)
      for (int r = 0; r < n_; ++r) zw[a] += zcol_[a][r] * w[r];
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b)
        for (int r = 0; r < n_; ++r) o[r] += zcol_[a][r] * amat_[a + k * b] * zw[b];
    return o;
  }

  // B = Z_N Sigma^-1, its k columns
  void make_bcol() {
    const int N = n_, k = static_cast<int>(near_.size());
    bcol_.assign(k, vec(N, 0.0));
    for (int i = 0; i < k; ++i) {
      std::vector<double> e(k, 0.0);
      e[i] = 1.0;
      const auto si = small_solve(k, sig_, e);  // column i of Sigma^-1
      for (int j = 0; j < k; ++j)
        for (int r = 0; r < N; ++r) bcol_[i][r] += zcol_[j][r] * si[j];
    }
  }

  // C3 at x^ (k > 0): the order-4 pass with S2 on the layout and the directions w, then the penalties' parts
  void cubic_value() {
    const int N = n_, k = static_cast<int>(near_.size());
    cubic_gauss_ = ep_on();
    cubic_J_ = cubic_gauss_ ? 1 : k + 1;
    const int J = cubic_J_;
    ensure_inverse();
    fill_hinfo([&](int i, int j) { return mhat(i, j); });
    hinfo_current_ = false;  // the gradient's pass reads S2 - Omega
    auto t0 = clock::now();
    make_bcol();
    if (!cubic_gauss_) {
      kap3_ = unpack_cumulant(k, 3, kap_), kap4_ = unpack_cumulant(k, 4, kap_), kap5_ = unpack_cumulant(k, 5, kap_);
      if (kink_order_ == 7) kap6_ = unpack_cumulant(k, 6, kap_), kap7_ = unpack_cumulant(k, 7, kap_);
    }
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    // the pass: directions w, then m = mu, then the vectors w again with the third cumulant kappa' over them
    // (-2 on mu^3 and kappa3(y) on the B's)
    t0 = clock::now();
    dev_matrix Vd("laplace::engine::V_cubic", N, 2 * J + 1);
    Kokkos::View<double*, row_model_view::mem> kd("laplace::engine::kappa_cubic", J * J * J);
    {
      auto hv = Kokkos::create_mirror_view(Vd);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < J; ++j) hv(i, j) = hv(i, J + 1 + j) = wvec(j)[i];
        hv(i, J) = mu_delta_[i];
      }
      Kokkos::deep_copy(Vd, hv);
      auto hk = Kokkos::create_mirror_view(kd);
      for (int i = 0; i < J; ++i)
        for (int j = 0; j < J; ++j)
          for (int l = 0; l < J; ++l)
            hk((i * J + j) * J + l) = i == 0 && j == 0 && l == 0 ? -2.0 : i > 0 && j > 0 && l > 0 ? k3(i - 1, j - 1, l - 1) : 0.0;
      Kokkos::deep_copy(kd, hk);
    }
    row_model_view::dview xd("laplace::engine::xhat", N);
    {
      auto h = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) h(j) = xhat_[j];
      Kokkos::deep_copy(xd, h);
    }
    std::vector<double> pass;
    assemble_outer_row_model<List>(*model_, 4, xd, Hinfo_, Vd, J, pass, marginal_determinant_information::observed, J, kd);
    ++counts_.outer_passes[1];
    counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    const outer_pass_layout lo{N, J, model_->view.information_size};
    ctau_.assign(pass.begin() + lo.tau(), pass.begin() + lo.tau() + N);
    cphi_.assign(pass.begin() + lo.fourth_third_moment(4), pass.begin() + lo.fourth_third_moment(4) + N);
    cww_.assign(lo.n_pairs(), {});
    for (int p = 0; p < lo.n_pairs(); ++p) cww_[p].assign(pass.begin() + lo.third_pair(p), pass.begin() + lo.third_pair(p) + N);
    // T[mu] (direction 0) as a list of entries, both triangles
    tmu_ = {};
    for (int q = 0; q < model_->view.information_size; ++q) {
      const double v = pass[lo.third_direction(0) + q];
      if (v == 0.0) continue;
      const int r = model_->information_row[q], c = model_->information_column[q];
      tmu_.add(r, c, v);
      if (r != c) tmu_.add(c, r, v);
    }
    // the penalties' third and fourth derivatives against the same objects (every permutation of a tuple)
    const auto& pen = inner_.penalties();
    std::vector<double> b, buf;
    auto x = [&](int j) { return xhat_[j]; };
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      auto& e = pen.evaluator(t);
      buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), 1}));
      for (const auto& rep : pen.terms()[t].replicates) {
        pen.gather(x, t, rep, b);
        if (e.derivative(3, 0, nullptr, b.data(), buf.data()))
          for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double v) {
            const int r2 = rep[c[2]];
            ctau_[r2] += mhat(rep[c[0]], rep[c[1]]) * v;
            over_pair_orders(rep[c[0]], rep[c[1]], v, [&](int r0, int r1, double w) {
              tmu_.add(r0, r1, w * mu_delta_[r2]);
              for (int i = 0; i < J; ++i)
                for (int j = i; j < J; ++j) cww_[wpair(i, j)][r2] += w * wvec(i)[r0] * wvec(j)[r1];
            });
          });
        if (e.derivative(4, 0, nullptr, b.data(), buf.data()))
          for_each_penalty_split(e, 4, buf.data(), {3, 1}, [&](const int* c, double v) {
            cphi_[rep[c[3]]] += v * e3(rep[c[0]], rep[c[1]], rep[c[2]]);
          });
      }
    }
    tw_.assign(static_cast<std::size_t>(J) * J * J, 0.0);
    for (int i = 0; i < J; ++i)
      for (int j = 0; j < J; ++j)
        for (int l = 0; l < J; ++l) {
          double s = 0.0;
          for (int r = 0; r < N; ++r) s += cww_[wpair(i, j)][r] * wvec(l)[r];
          tw_[(i * J + j) * J + l] = s;
        }
    double c3 = -2.0 * tw(0, 0, 0);
    for (int r = 0; r < N; ++r) c3 += 3.0 * mu_delta_[r] * ctau_[r];
    for (int a = 0; !cubic_gauss_ && a < k; ++a)
      for (int bb = 0; bb < k; ++bb)
        for (int c = 0; c < k; ++c) c3 += k3(a, bb, c) * tw(a + 1, bb + 1, c + 1);
    C3_ = c3 / 6.0;
    cubic_active_ = true;
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
  }

  // W = C M C = Hi M Hi + Y Amat Z' + Z Amat Y' + Z Amat (Z' M Z) Amat Z', Y = Hi M Z
  ctc_product make_ctc(const entry_list& M) {
    const int N = n_, k = static_cast<int>(near_.size());
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    ctc_product P;
    P.wy.assign(k, {});
    for (int a = 0; a < k; ++a) P.wy[a] = hi_times(M.times(zcol_[a], N));
    std::vector<double> ztz(static_cast<std::size_t>(k) * k), tmp(static_cast<std::size_t>(k) * k, 0.0);
    for (int a = 0; a < k; ++a) {
      const vec tz = M.times(zcol_[a], N);
      for (int b = 0; b < k; ++b) ztz[b + k * a] = dot(zcol_[b], tz);
    }
    P.wg.assign(static_cast<std::size_t>(k) * k, 0.0);  // Amat ZTZ Amat
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b)
        for (int c = 0; c < k; ++c) tmp[a + k * b] += amat_[a + k * c] * ztz[c + k * b];
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b)
        for (int c = 0; c < k; ++c) P.wg[a + k * b] += tmp[a + k * c] * amat_[c + k * b];
    P.dense = !selected_;
    if (selected_) {
      const auto& Hm = det_matrix();
      std::vector<double> dv(Hm.values.size(), 0.0);
      for (std::size_t q = 0; q < M.v.size() && !P.dense; ++q) {
        int r = M.r[q], c = M.c[q];
        if (r < c || held_[r] || held_[c]) continue;
        const int* first = Hm.row_idx.data() + Hm.col_ptr[c];
        const int* last = Hm.row_idx.data() + Hm.col_ptr[c + 1];
        const int* p = std::lower_bound(first, last, r);
        if (p == last || *p != r) P.dense = true;
        else dv[p - Hm.row_idx.data()] += M.v[q];
      }
      if (!P.dense && !det().compute_selected_inverse_derivative(dv.data())) P.dense = true;
    }
    if (P.dense) {
      // ponytail: N^3 products, the dense route's reference and the selected route's fallback
      if (!have_hi_) dense_inverse();
      vec U(static_cast<std::size_t>(N) * N, 0.0);  // M Hi
      for (std::size_t q = 0; q < M.v.size(); ++q)
        for (int j = 0; j < N; ++j) U[M.r[q] + static_cast<std::size_t>(N) * j] += M.v[q] * Hi_[M.c[q] + static_cast<std::size_t>(N) * j];
      P.w0.assign(static_cast<std::size_t>(N) * N, 0.0);
      for (int j = 0; j < N; ++j)
        for (int s = 0; s < N; ++s) {
          const double u = U[s + static_cast<std::size_t>(N) * j];
          if (u == 0.0) continue;
          for (int i = 0; i < N; ++i) P.w0[i + static_cast<std::size_t>(N) * j] += Hi_[i + static_cast<std::size_t>(N) * s] * u;
        }
    }
    return P;
  }
  double ctc_entry(const ctc_product& P, int i, int j) const {
    double w = 0.0;
    if (P.dense) w = P.w0[i + static_cast<std::size_t>(n_) * j];
    else if (!held_[i] && !held_[j]) w = -det().selected_inverse_derivative_entry(i, j);
    const int k = static_cast<int>(near_.size());
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b)
        w += amat_[a + k * b] * (P.wy[a][i] * zcol_[b][j] + zcol_[a][i] * P.wy[b][j]) + zcol_[a][i] * P.wg[a + k * b] * zcol_[b][j];
    return w;
  }

  // Omega's factors (comment above cubic_value()) and sigma; W = C T[mu] C through the derivative of the
  // selected inverse along T[mu] (dense products on the dense route, or when an entry of T[mu] falls outside the
  // pattern of H)
  void cubic_omega() {
    const int N = n_, k = static_cast<int>(near_.size());
    auto k4 = [&](int a, int b, int c, int d) { return kap4_[((a * k + b) * k + c) * k + d]; };
    auto k5 = [&](int a, int b, int c, int d, int e) { return kap5_[(((a * k + b) * k + c) * k + d) * k + e]; };
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    vec Bt(k), rho(k, 0.0), rho4(k, 0.0), psik(k, 0.0);
    for (int a = 0; a < k; ++a) Bt[a] = dot(bcol_[a], ctau_);
    if (cubic_gauss_) {
      cubic_omega_ep(Bt);
      return;
    }
    for (int d = 0; d < k; ++d)
      for (int a = 0; a < k; ++a)
        for (int b = 0; b < k; ++b) {
          psik[d] += k3(a, b, d) * tw(a + 1, b + 1, 0);
          for (int c = 0; c < k; ++c) rho4[d] += k4(a, b, c, d) * tw(a + 1, b + 1, c + 1);
        }
    for (int d = 0; d < k; ++d) rho[d] = rho4[d] / 6.0 + psik[d] / 2.0;
    const vec Ct = c_times(ctau_);
    sigma_.assign(N, 0.0);
    for (int r = 0; r < N; ++r) {
      double s = 0.5 * Ct[r];
      for (int d = 0; d < k; ++d) s += bcol_[d][r] * rho[d];
      sigma_[r] = s;
    }
    omg_.assign(static_cast<std::size_t>(k) * k, 0.0);
    for (int d = 0; d < k; ++d)
      for (int e = 0; e < k; ++e) {
        double s = 0.0;
        for (int a = 0; a < k; ++a) {
          s += 3.0 * k3(a, d, e) * Bt[a];
          for (int b = 0; b < k; ++b) {
            s += 3.0 * k4(a, b, d, e) * tw(a + 1, b + 1, 0);
            for (int c = 0; c < k; ++c) s += k5(a, b, c, d, e) * tw(a + 1, b + 1, c + 1);
          }
        }
        omg_[d + k * e] = s;
      }
    omp_.assign(k, vec(N, 0.0));
    for (int c = 0; c < k; ++c) {
      vec r(N, 0.0);
      for (int a = 0; a < k; ++a)
        for (int b = 0; b < k; ++b) {
          const double kk = k3(a, b, c);
          const auto& v = cww_[wpair(a + 1, b + 1)];
          for (int i = 0; i < N; ++i) r[i] += kk * v[i];
        }
      omp_[c] = c_times(r);
      for (double& z : omp_[c]) z *= 3.0;
    }
    omh_.assign(N, 0.0);
    for (int r = 0; r < N; ++r) {
      double s = 3.0 * Ct[r];
      for (int d = 0; d < k; ++d) s += bcol_[d][r] * (rho4[d] + 3.0 * psik[d]);
      omh_[r] = s;
    }
    wctc_ = make_ctc(tmu_);
    w_stale_ = false;
  }
  // sigma and Omega's factors on the route of Expectation Propagation. With the near law Gaussian (cumulants of
  // orders 3 and above zero) and EP's sites held they are sigma = C tau / 2, Omega = (mu omh' + omh mu') / 6 + W,
  // omh = 3 C tau. The sites' motion adds the derivative of C3 = Psi(mu_b, V_b) through EP's fixed point: with
  // g_mu = dPsi/dmu_b = B' tau / 2 and g_V = dPsi/dV_b = B' T[mu] B / 2, one adjoint solve gives (g_c, g_M) on the
  // tilt (c, M) of the near law; less its part with the sites held, (V g_mu, sym(V g_mu mu_b') + V g_V V), it is the
  // sites' part (g_c, g_M). Along u_a the tilt is -(c_a, M_a), c_a = B' l_a - B' dH_a B mu_b, M_a = B' dH_a B, so
  // the term -(g_c' c_a + <g_M, M_a>) = -(B g_c)' s_a - <dH_a, X>, X = sym((B g_c)(mu - B mu_b)') + B g_M B', folds
  // into sigma (+= B g_c) and Omega (+= 2 X): omh += 6 B g_c, omg += 12 g_M - 6 (g_c mu_b' + mu_b g_c').
  void cubic_omega_ep(const vec& Bt) {
    const int N = n_, k = static_cast<int>(near_.size());
    const vec Ct = c_times(ctau_);
    sigma_.assign(N, 0.0);
    omh_.assign(N, 0.0);
    for (int r = 0; r < N; ++r) sigma_[r] = 0.5 * Ct[r], omh_[r] = 3.0 * Ct[r];
    omp_.clear();
    // g_mu, g_V (row-major, symmetric)
    vec gmu(k), gV(static_cast<std::size_t>(k) * k);
    for (int c = 0; c < k; ++c) gmu[c] = 0.5 * Bt[c];
    for (int d = 0; d < k; ++d) {
      const vec tb = tmu_.times(bcol_[d], N);
      for (int c = 0; c < k; ++c) {
        double z = 0.0;
        for (int r = 0; r < N; ++r) z += bcol_[c][r] * tb[r];
        gV[c * k + d] = 0.5 * z;
      }
    }
    vec rr(math::gaussian_laplace_ep_response_scratch_size(k));
    if (!math::gaussian_laplace_ep_response_scratch(k, ep_lam_.data(), ep_w_.data(), rr.data()))
      throw std::runtime_error("laplace_marginal_criterion: the response of Expectation Propagation is singular");
    vec gc(k), gM(static_cast<std::size_t>(k) * k);
    math::gaussian_laplace_ep_adjoint(k, ep_w_.data(), rr.data(), gmu.data(), gV.data(), gc.data(), gM.data());
    const double* Vq = ep_w_.data() + k * k;
    const double* muq = ep_w_.data() + 4 * k * k;
    // less the part with the sites held: g_c -= V g_mu; g_M -= (V g_mu mu' + mu (V g_mu)') / 2 + V g_V V
    vec vg(k, 0.0), gvv(static_cast<std::size_t>(k) * k, 0.0);
    for (int c = 0; c < k; ++c)
      for (int d = 0; d < k; ++d) vg[c] += Vq[c * k + d] * gmu[d];
    for (int c = 0; c < k; ++c)
      for (int e = 0; e < k; ++e) {
        double z = 0.0;
        for (int d = 0; d < k; ++d) z += gV[c * k + d] * Vq[d * k + e];
        gvv[c * k + e] = z;  // g_V V
      }
    for (int c = 0; c < k; ++c) {
      gc[c] -= vg[c];
      for (int e = 0; e < k; ++e) {
        double z = 0.0;
        for (int d = 0; d < k; ++d) z += Vq[c * k + d] * gvv[d * k + e];
        gM[c * k + e] -= z + 0.5 * (vg[c] * muq[e] + muq[c] * vg[e]);
      }
    }
    ep_gc_ = gc, ep_gM_ = gM;  // the sites' part, kept for the Hessian (cubic_hessian_ep)
    // fold into sigma, omh and omg
    omg_.assign(static_cast<std::size_t>(k) * k, 0.0);
    for (int c = 0; c < k; ++c) {
      for (int r = 0; r < N; ++r) sigma_[r] += bcol_[c][r] * gc[c], omh_[r] += 6.0 * bcol_[c][r] * gc[c];
      for (int d = 0; d < k; ++d)
        omg_[c + k * d] = 6.0 * (gM[c * k + d] + gM[d * k + c]) - 6.0 * (gc[c] * muq[d] + muq[c] * gc[d]);
    }
    wctc_ = make_ctc(tmu_);
    w_stale_ = false;
  }
  double wmat(int i, int j) const {
    if (w_stale_) throw std::logic_error("marginal criterion: W read after the selected inverse's derivative was replaced");
    return ctc_entry(wctc_, i, j);
  }
  double omega(int i, int j) const {
    const int k = static_cast<int>(near_.size());
    double s = mu_delta_[i] * omh_[j] + omh_[i] * mu_delta_[j] + 6.0 * wmat(i, j);
    for (int a = 0; a < k; ++a) {
      if (!omp_.empty()) s += bcol_[a][i] * omp_[a][j] + omp_[a][i] * bcol_[a][j];
      for (int b = 0; b < k; ++b) s += bcol_[a][i] * omg_[a + k * b] * bcol_[b][j];
    }
    return s / 6.0;
  }
  // the terms of dC3/du_a that the order-3 pass on S2 - Omega does not carry
  void cubic_gradient(const penalty_parts& pp, const entry_list& Hf, const std::vector<vec>& v) {
    const int N = n_, A = n_outer(), Kh = K();
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    // d_a T_pen[E3]: the estimated hyperparameters of the penalties
    vec dT(Kh, 0.0);
    {
      optimizers::optimizer_vector uv("u", A);
      for (int a = 0; a < A; ++a) uv(a) = u_last_[a];
      vec d1, d2;
      chain(uv, d1, d2);
      const auto& pen = inner_.penalties();
      std::vector<double> b, buf;
      auto x = [&](int j) { return xhat_[j]; };
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        const auto& term = pen.terms()[t];
        auto& e = pen.evaluator(t);
        buf.resize(std::max(e.tensor_size(3), 1));
        for (const auto& rep : term.replicates) {
          pen.gather(x, t, rep, b);
          for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
            const int a = term.theta_source[j];
            if (a < 0) continue;
            if (e.derivative(3, 1, &j, b.data(), buf.data()))
              for_each_penalty_split(e, 3, buf.data(), {3}, [&](const int* c, double w) {
                dT[a] += d1[a] * w * e3(rep[c[0]], rep[c[1]], rep[c[2]]);
              });
          }
        }
      }
    }
    for (int a = 0; a < A; ++a) {
      double g = dot(cphi_, v[a]) / 6.0 - 0.5 * dot(ctau_, v[a]);
      if (a < Kh) {
        g += dT[a] / 6.0 - dot(pp.s[a], sigma_);
      } else {
        const int c = psi_[a - Kh];
        g += 0.5 * ctau_[c];  // v_a^f = v_a - e_c
        for (std::size_t q = 0; q < Hf.v.size(); ++q)
          if (Hf.c[q] == c) g -= Hf.v[q] * sigma_[Hf.r[q]];
      }
      grad_[a] += g;
    }
  }

  // dH_a = E_a + T[v_a] as a list of entries holding both triangles
  entry_list hdot_entries(int a, const std::vector<double>& pass, const outer_pass_layout& lo,
                          const penalty_parts& pp) const {
    entry_list out;
    const double* T = pass.data() + lo.third_direction(a);
    for (int q = 0; q < model_->view.information_size; ++q) {
      if (T[q] == 0.0) continue;
      const int r = model_->information_row[q], c = model_->information_column[q];
      out.add(r, c, T[q]);
      if (r != c) out.add(c, r, T[q]);
    }
    const auto& tv = pp.Tv[a];
    for (std::size_t k = 0; k < tv.v.size(); ++k) out.add(tv.r[k], tv.c[k], tv.v[k]);
    if (a < K()) {
      const auto& E = pp.E[a];
      for (std::size_t k = 0; k < E.v.size(); ++k) out.add(E.r[k], E.c[k], E.v[k]);
    }
    return out;
  }

  // intermediate objects and passes of the Hessian of the cubic correction
  struct cubic_hessian_parts {
    std::vector<entry_list> hd;
    std::vector<vec> s, l, cl, ec;  // ec: unit vectors e_c, c = psi_[p], directions of pass alpha after B
    std::vector<std::vector<vec>> y;
    std::vector<std::vector<double>> bhb, bl, n, m;
    std::vector<double> alpha;
    outer_pass_layout la;
    int d_sigma = 0;
    entry_list tsig;
    std::vector<std::vector<double>> beta;
    outer_pass_layout lb;
    std::vector<double> t2_pen;
  };
  cubic_hessian_parts chp_;

  // runs the alpha (order-5) and beta_b (order-4) passes of the Hessian of the cubic correction
  void cubic_hessian_passes(const std::vector<double>& pass, const outer_pass_layout& lo, const entry_list& Hf,
                            const penalty_parts& pp, const std::vector<vec>& v) {
    const int N = n_, A = n_outer(), Kh = K(), k = static_cast<int>(near_.size());
    auto k4 = [&](int a, int b, int c, int d) { return kap4_[((a * k + b) * k + c) * k + d]; };
    auto k5 = [&](int a, int b, int c, int d, int e) { return kap5_[(((a * k + b) * k + c) * k + d) * k + e]; };
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto t0 = clock::now();
    chp_ = {};
    chp_.hd.resize(A);
    chp_.s.assign(A, vec(N, 0.0));
    chp_.l.assign(A, vec(N, 0.0));
    chp_.cl.assign(A, vec(N, 0.0));
    chp_.y.assign(A, std::vector<vec>(k));
    chp_.bhb.assign(A, std::vector<double>(static_cast<std::size_t>(k) * k, 0.0));
    chp_.bl.assign(A, std::vector<double>(k, 0.0));
    chp_.n.assign(A, std::vector<double>(k, 0.0));
    chp_.m.assign(A, std::vector<double>(static_cast<std::size_t>(k) * k, 0.0));
    for (int b = 0; b < A; ++b) {
      chp_.hd[b] = hdot_entries(b, pass, lo, pp);
      if (b < Kh) {
        chp_.s[b] = pp.s[b];
      } else {
        const int c = psi_[b - Kh];
        for (std::size_t q = 0; q < Hf.v.size(); ++q)
          if (Hf.c[q] == c) chp_.s[b][Hf.r[q]] += Hf.v[q];
      }
      const vec hm = chp_.hd[b].times(mu_delta_, N);
      for (int i = 0; i < N; ++i) chp_.l[b][i] = chp_.s[b][i] + hm[i];
      chp_.cl[b] = c_times(chp_.l[b]);
      for (int e = 0; e < k; ++e) {
        chp_.bl[b][e] = dot(bcol_[e], chp_.l[b]);
        const vec hb = chp_.hd[b].times(bcol_[e], N);
        if (!cubic_gauss_) chp_.y[b][e] = c_times(hb);
        for (int d = 0; d < k; ++d) chp_.bhb[b][d * k + e] = dot(bcol_[d], hb);
      }
      // with a Gaussian near law n and m vanish (they carry the cumulants of orders 3 and 4)
      for (int c = 0; !cubic_gauss_ && c < k; ++c) {
        double nc = 0.0;
        for (int d = 0; d < k; ++d)
          for (int e = 0; e < k; ++e) nc += k3(c, d, e) * chp_.bhb[b][d * k + e];
        chp_.n[b][c] = nc;
        for (int d = 0; d < k; ++d) {
          double mcd = 0.0;
          for (int e = 0; e < k; ++e) {
            mcd += 0.5 * k3(c, d, e) * chp_.bl[b][e];
            for (int f = 0; f < k; ++f) mcd += 0.25 * k4(c, d, e, f) * chp_.bhb[b][e * k + f];
          }
          chp_.m[b][c * k + d] = mcd;
        }
      }
    }
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();

    // Pass alpha (order 5): S2 on the information layout, directions [v, cl, B, e_c (c = psi), sigma], m = mu, w = [mu, B]
    // (with a Gaussian near law the B's are read only against cumulants of orders 3 and above: kd = 0 of them, and
    // w = [mu], J = cubic_J_ = 1)
    fill_hinfo([&](int i, int j) { return mhat(i, j); });
    hinfo_current_ = false;
    t0 = clock::now();
    const int kd = cubic_gauss_ ? 0 : k;
    const int P = A - Kh, D = 2 * A + kd + P + 1, J = cubic_J_;
    chp_.d_sigma = 2 * A + kd + P;
    chp_.ec.assign(P, vec(N, 0.0));
    for (int p = 0; p < P; ++p) chp_.ec[p][psi_[p]] = 1.0;
    dev_matrix Vda("laplace::engine::V_cubic_alpha", N, D + 1 + J);
    Kokkos::View<double*, row_model_view::mem> kda("laplace::engine::kappa_cubic_alpha", J * J * J);
    std::vector<double> ka(static_cast<std::size_t>(J) * J * J, 0.0);
    {
      auto hv = Kokkos::create_mirror_view(Vda);
      for (int i = 0; i < N; ++i) {
        for (int a = 0; a < A; ++a) {
          hv(i, a) = v[a][i];
          hv(i, A + a) = chp_.cl[a][i];
        }
        for (int c = 0; c < kd; ++c) hv(i, 2 * A + c) = bcol_[c][i];
        for (int p = 0; p < P; ++p) hv(i, 2 * A + kd + p) = chp_.ec[p][i];
        hv(i, chp_.d_sigma) = sigma_[i];
        hv(i, D) = mu_delta_[i];
        for (int j = 0; j < J; ++j) hv(i, D + 1 + j) = wvec(j)[i];
      }
      Kokkos::deep_copy(Vda, hv);
      auto hk = Kokkos::create_mirror_view(kda);
      for (int i = 0; i < J; ++i)
        for (int j = 0; j < J; ++j)
          for (int l = 0; l < J; ++l) {
            const double val =
                i == 0 && j == 0 && l == 0 ? -2.0 : i > 0 && j > 0 && l > 0 ? k3(i - 1, j - 1, l - 1) : 0.0;
            ka[(i * J + j) * J + l] = val;
            hk((i * J + j) * J + l) = val;
          }
      Kokkos::deep_copy(kda, hk);
    }
    row_model_view::dview xd("laplace::engine::xhat", N);
    {
      auto h = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) h(j) = xhat_[j];
      Kokkos::deep_copy(xd, h);
    }
    std::vector<double> pa;
    assemble_outer_row_model<List, 5>(*model_, 5, xd, Hinfo_, Vda, D, pa, marginal_determinant_information::observed, J,
                                      kda);
    ++counts_.outer_passes[1];
    counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    chp_.la = outer_pass_layout{N, D, model_->view.information_size};
    // T[sigma] (both triangles): the likelihood's from direction d_sigma of pass alpha, then the penalties'
    chp_.tsig = {};
    for (int q = 0; q < model_->view.information_size; ++q) {
      const double val = pa[chp_.la.third_direction(chp_.d_sigma) + q];
      if (val == 0.0) continue;
      const int r = model_->information_row[q], c = model_->information_column[q];
      chp_.tsig.add(r, c, val);
      if (r != c) chp_.tsig.add(c, r, val);
    }
    auto dir_a = [&](int d) -> const vec& {
      if (d < A) return v[d];
      if (d < 2 * A) return chp_.cl[d - A];
      if (d < 2 * A + kd) return bcol_[d - 2 * A];
      if (d < chp_.d_sigma) return chp_.ec[d - 2 * A - kd];
      return sigma_;
    };
    const auto& pen = inner_.penalties();
    std::vector<double> gb, buf;
    auto x = [&](int j) { return xhat_[j]; };
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      auto& e = pen.evaluator(t);
      buf.resize(std::max({e.tensor_size(5), e.tensor_size(4), e.tensor_size(3), 1}));
      for (const auto& rep : pen.terms()[t].replicates) {
        pen.gather(x, t, rep, gb);
        if (e.derivative(3, 0, nullptr, gb.data(), buf.data()))
          for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double val) {
            const double sv = sigma_[rep[c[2]]];
            over_pair_orders(rep[c[0]], rep[c[1]], val, [&](int r0, int r1, double w) { chp_.tsig.add(r0, r1, w * sv); });
          });
        if (e.derivative(4, 0, nullptr, gb.data(), buf.data()))
          for_each_penalty_split(e, 4, buf.data(), {2, 2}, [&](const int* c, double val) {
            const double s2v = val * mhat(rep[c[0]], rep[c[1]]);
            over_pair_orders(rep[c[2]], rep[c[3]], s2v, [&](int r2, int r3, double w) {
              for (int da = 0, ab = 0; da < D; ++da) {
                const double xa = dir_a(da)[r2];
                for (int db = da; db < D; ++db, ++ab) pa[chp_.la.fourth_pair(ab)] += w * xa * dir_a(db)[r3];
              }
            });
          });
        if (e.derivative(5, 0, nullptr, gb.data(), buf.data()))
          for_each_penalty_split(e, 5, buf.data(), {3, 2}, [&](const int* c, double val) {
            const int r0 = rep[c[0]], r1 = rep[c[1]], r2 = rep[c[2]];
            // mhat(r0, r1) mu_r2 averaged over the orderings of the group of three (mhat is symmetric)
            const double hm =
                val * (mhat(r1, r2) * mu_delta_[r0] + mhat(r0, r2) * mu_delta_[r1] + mhat(r0, r1) * mu_delta_[r2]) / 3.0;
            double k3v = 0.0;
            for (int p = 0; p < J; ++p)
              for (int q = 0; q < J; ++q)
                for (int s = 0; s < J; ++s) k3v += ka[(p * J + q) * J + s] * wvec(p)[r0] * wvec(q)[r1] * wvec(s)[r2];
            const double hk = val * k3v;
            over_pair_orders(rep[c[3]], rep[c[4]], 1.0, [&](int r3, int r4, double h) {
              for (int da = 0, ab = 0; da < D; ++da) {
                const double xa = dir_a(da)[r3];
                for (int db = da; db < D; ++db, ++ab) {
                  const double yb = dir_a(db)[r4];
                  pa[chp_.la.fifth_mean_pair(ab)] += h * hm * xa * yb;
                  pa[chp_.la.fifth_cumulant_pair(ab)] += h * hk * xa * yb;
                }
              }
            });
          });
      }
    }
    chp_.alpha = std::move(pa);
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();

    // Passes beta_b (order 4), one per outer direction b, after the alpha pass (with a Gaussian near law the
    // directions B and y_b and the tensor over them carry only cumulants of orders 3 to 5: directions [v, mu], J = 0)
    const int Db = A + 1 + 2 * kd, Jb = 2 * kd;
    chp_.beta.resize(A);
    chp_.lb = outer_pass_layout{N, Db, model_->view.information_size};
    chp_.t2_pen.assign(static_cast<std::size_t>(Kh) * A, 0.0);
    vec d1_pen, d2_pen;
    if (Kh > 0) {
      optimizers::optimizer_vector uv("u", A);
      for (int a = 0; a < A; ++a) uv(a) = u_last_[a];
      chain(uv, d1_pen, d2_pen);
    }
    dev_matrix Vdb("laplace::engine::V_cubic_beta", N, Db + 1 + Jb);
    Kokkos::View<double*, row_model_view::mem> kdb("laplace::engine::kappa_cubic_beta", Jb * Jb * Jb);
    for (int b = 0; b < A; ++b) {
      t0 = clock::now();
      const ctc_product P = make_ctc(chp_.hd[b]);
      if (selected_ && !P.dense) w_stale_ = true;
      counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
      auto hinfo_b = [&](int i, int j) {
        double h = 0.5 * ctc_entry(P, i, j);
        for (int c = 0; c < kd; ++c)
          for (int d = 0; d < k; ++d) h += bcol_[c][i] * chp_.m[b][c * k + d] * bcol_[d][j];
        return h;
      };
      fill_hinfo(hinfo_b);
      hinfo_current_ = false;
      t0 = clock::now();
      std::vector<double> kb(static_cast<std::size_t>(Jb) * Jb * Jb, 0.0);
      {
        auto hv = Kokkos::create_mirror_view(Vdb);
        for (int i = 0; i < N; ++i) {
          for (int a = 0; a < A; ++a) hv(i, a) = v[a][i];
          hv(i, A) = mu_delta_[i];
          for (int c = 0; c < kd; ++c) {
            hv(i, A + 1 + c) = bcol_[c][i];
            hv(i, A + 1 + k + c) = chp_.y[b][c][i];
          }
          hv(i, Db) = 0.0;
          for (int c = 0; c < kd; ++c) {
            hv(i, Db + 1 + c) = bcol_[c][i];
            hv(i, Db + 1 + k + c) = chp_.y[b][c][i];
          }
        }
        Kokkos::deep_copy(Vdb, hv);
        for (int c = 0; c < kd; ++c)
          for (int d = 0; d < k; ++d)
            for (int e = 0; e < k; ++e) {
              double v0 = 0.0;
              for (int f = 0; f < k; ++f) {
                v0 += k4(c, d, e, f) * chp_.bl[b][f] / 6.0;
                for (int g = 0; g < k; ++g) v0 += k5(c, d, e, f, g) * chp_.bhb[b][f * k + g] / 12.0;
              }
              kb[(c * Jb + d) * Jb + e] += v0;
              const double t3 = k3(c, d, e) / 6.0;
              kb[(c * Jb + d) * Jb + (k + e)] += t3;
              kb[(c * Jb + (k + e)) * Jb + d] += t3;
              kb[((k + e) * Jb + c) * Jb + d] += t3;
            }
        auto hk = Kokkos::create_mirror_view(kdb);
        for (std::size_t q = 0; q < kb.size(); ++q) hk(q) = kb[q];
        Kokkos::deep_copy(kdb, hk);
      }
      std::vector<double> pb;
      assemble_outer_row_model<List>(*model_, 4, xd, Hinfo_, Vdb, Db, pb, marginal_determinant_information::observed,
                                     Jb, kdb);
      ++counts_.outer_passes[1];
      counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
      t0 = clock::now();
      auto dir_b = [&](int d) -> const vec& {
        if (d < A) return v[d];
        if (d == A) return mu_delta_;
        if (d < A + 1 + k) return bcol_[d - (A + 1)];
        return chp_.y[b][d - (A + 1 + k)];
      };
      auto wvec_b = [&](int p) -> const vec& { return p < k ? bcol_[p] : chp_.y[b][p - k]; };
      vec xib = chp_.cl[b];
      for (int c = 0; c < k; ++c) {
        const double f = 0.5 * chp_.n[b][c];
        for (int i = 0; i < N; ++i) xib[i] += f * bcol_[c][i];
      }
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        const auto& term = pen.terms()[t];
        auto& e = pen.evaluator(t);
        const int h = static_cast<int>(term.theta_source.size());
        buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), 1}));
        for (const auto& rep : term.replicates) {
          pen.gather(x, t, rep, gb);
          if (e.derivative(3, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double val) {
              const int r2 = rep[c[2]];
              pb[chp_.lb.tau() + r2] += val * hinfo_b(rep[c[0]], rep[c[1]]);
              over_pair_orders(rep[c[0]], rep[c[1]], val, [&](int r0, int r1, double w) {
                for (int da = 0, ab = 0; da < Db; ++da) {
                  const double xa = dir_b(da)[r0];
                  for (int db = da; db < Db; ++db, ++ab) pb[chp_.lb.third_pair(ab) + r2] += w * xa * dir_b(db)[r1];
                }
              });
            });
          if (e.derivative(4, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 4, buf.data(), {3, 1}, [&](const int* c, double val) {
              const int g3[3] = {rep[c[0]], rep[c[1]], rep[c[2]]}, r3 = rep[c[3]];
              double k3b = 0.0;
              for (int p = 0; p < Jb; ++p)
                for (int q = 0; q < Jb; ++q)
                  for (int s = 0; s < Jb; ++s)
                    k3b += kb[(p * Jb + q) * Jb + s] * wvec_b(p)[g3[0]] * wvec_b(q)[g3[1]] * wvec_b(s)[g3[2]];
              if (Jb > 0) pb[chp_.lb.fourth_third_moment(4) + r3] += val * k3b;
              // hinfo_b(r0, r1) x[r2]: averaged over which of the group of three is r2 (hinfo_b is symmetric)
              for (int i = 0; i < 3; ++i) {
                const int r2 = g3[i];
                const double hv = val * hinfo_b(g3[(i + 1) % 3], g3[(i + 2) % 3]) / 3.0;
                for (int da = 0, ab = 0; da < Db; ++da) {
                  const double xa = dir_b(da)[r2];
                  for (int db = da; db < Db; ++db, ++ab) pb[chp_.lb.fourth_pair(ab)] += hv * xa * dir_b(db)[r3];
                }
              }
            });
          for (int j = 0; j < h; ++j) {
            const int a = term.theta_source[j];
            if (a < 0) continue;
            if (e.derivative(3, 1, &j, gb.data(), buf.data()))
              for_each_penalty_split(e, 3, buf.data(), {3}, [&](const int* c, double val) {
                const int g3[3] = {rep[c[0]], rep[c[1]], rep[c[2]]};
                double k3b = 0.0;
                for (int p = 0; p < Jb; ++p)
                  for (int q = 0; q < Jb; ++q)
                    for (int s = 0; s < Jb; ++s)
                      k3b += kb[(p * Jb + q) * Jb + s] * wvec_b(p)[g3[0]] * wvec_b(q)[g3[1]] * wvec_b(s)[g3[2]];
                // the terms symmetric in two roles, averaged over which of the three is the third
                double m3 = 0.0;
                for (int i = 0; i < 3; ++i) {
                  const int r0 = g3[(i + 1) % 3], r1 = g3[(i + 2) % 3], r2 = g3[i];
                  m3 += 0.5 * mhat(r0, r1) * xib[r2] + hinfo_b(r0, r1) * mu_delta_[r2];
                }
                chp_.t2_pen[a * A + b] += d1_pen[a] * val * (m3 / 3.0 + k3b);
              });
          }
        }
      }
      chp_.beta[b] = std::move(pb);
      counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    }
  }

  // Terms T1, T2 and T4 of the Hessian of the cubic correction: T1 - T2(a, b) - T2(b, a) - T4 for a <= b
  void cubic_hessian_t124(const std::vector<double>& pass, const outer_pass_layout& lo, const entry_list& Hf,
                          const penalty_parts& pp, const std::vector<vec>& v, std::vector<double>& out) const {
    (void)Hf;
    const int N = n_, A = n_outer(), Kh = K(), k = static_cast<int>(near_.size());
    const int Da = chp_.la.n_directions, Db = chp_.lb.n_directions, nd = lo.n_directions;
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto pair_a = [&](int x, int y) {
      if (x > y) std::swap(x, y);
      return x * Da - x * (x - 1) / 2 + (y - x);
    };
    auto pair_b = [&](int x, int y) {
      if (x > y) std::swap(x, y);
      return x * Db - x * (x - 1) / 2 + (y - x);
    };
    auto lp = [&](int a, int b) { return a * nd - a * (a - 1) / 2 + (b - a); };
    auto kpair = [&](int a, int b) { return a * Kh - a * (a - 1) / 2 + (b - a); };
    auto qa = [&](int x, int y) { return chp_.alpha[chp_.la.fourth_pair(pair_a(x, y))]; };
    auto hm = [&](int x, int y) { return chp_.alpha[chp_.la.fifth_mean_pair(pair_a(x, y))]; };
    auto kc = [&](int x, int y) { return chp_.alpha[chp_.la.fifth_cumulant_pair(pair_a(x, y))]; };
    auto qb = [&](int b, int x, int y) { return chp_.beta[b][chp_.lb.fourth_pair(pair_b(x, y))]; };
    auto qf = [&](int a, int y) {
      double val = qa(a, y);
      if (a >= Kh) val -= qa(2 * A + (cubic_gauss_ ? 0 : k) + (a - Kh), y);
      return val;
    };
    std::vector<vec> vf(A), tmuvf(A), tmucl(A), tmub(k), tsigvf(A), esig(Kh);
    for (int a = 0; a < A; ++a) {
      vf[a] = v[a];
      for (int i = 0; i < N; ++i)
        if (held_[i]) vf[a][i] = 0.0;
      tmuvf[a] = tmu_.times(vf[a], N);
      tmucl[a] = tmu_.times(chp_.cl[a], N);
      tsigvf[a] = chp_.tsig.times(vf[a], N);
    }
    for (int c = 0; !cubic_gauss_ && c < k; ++c) tmub[c] = tmu_.times(bcol_[c], N);
    for (int a = 0; a < Kh; ++a) esig[a] = pp.E[a].times(sigma_, N);
    auto tsig_entry = [&](int r, int c) {
      double z = 0.0;
      for (std::size_t q = 0; q < chp_.tsig.v.size(); ++q)
        if (chp_.tsig.r[q] == r && chp_.tsig.c[q] == c) z += chp_.tsig.v[q];
      return z;
    };
    vec phi6tau(N);
    for (int i = 0; i < N; ++i) phi6tau[i] = cphi_[i] / 6.0 - 0.5 * ctau_[i];
    vec hx = hi_times(phi6tau);
    project_off_kinks(hx);
    auto t2 = [&](int a, int b) {
      double s = 0.5 * qa(a, A + b) - dot(vf[a], tmucl[b]);
      for (int c = 0; !cubic_gauss_ && c < k; ++c) s += chp_.n[b][c] * (0.25 * qa(a, 2 * A + c) - 0.5 * dot(vf[a], tmub[c]));
      const double* tb = chp_.beta[b].data() + chp_.lb.tau();
      // the third moment is returned only with a tensor over the cumulants' vectors (J > 0), none with a Gaussian near law
      const double* pb = cubic_gauss_ ? nullptr : chp_.beta[b].data() + chp_.lb.fourth_third_moment(4);
      double vt = 0.0, vp = 0.0;
      for (int i = 0; i < N; ++i) vt += vf[a][i] * tb[i], vp += pb ? v[a][i] * pb[i] : 0.0;
      if (a < Kh) s += chp_.t2_pen[a * A + b];
      return s + qb(b, a, A) - vt + vp;
    };
    // explicit hyperparameter derivatives of T_pen and Q_pen in T1 = E[d2 R / du_a du_b]
    vec t1_pen(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    if (Kh > 0) {
      optimizers::optimizer_vector uv("u", A);
      for (int a = 0; a < A; ++a) uv(a) = u_last_[a];
      vec d1, d2;
      chain(uv, d1, d2);
      auto apair = [&](int a, int b) {
        if (a > b) std::swap(a, b);
        return a * A - a * (a - 1) / 2 + (b - a);
      };
      const auto& pen = inner_.penalties();
      std::vector<double> gb, buf;
      auto x = [&](int j) { return xhat_[j]; };
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        const auto& term = pen.terms()[t];
        auto& e = pen.evaluator(t);
        const int h = static_cast<int>(term.theta_source.size());
        bool estimated = false;
        for (int a : term.theta_source) estimated = estimated || a >= 0;
        if (!estimated) continue;
        buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), 1}));
        for (const auto& rep : term.replicates) {
          pen.gather(x, t, rep, gb);
          for (int j = 0; j < h; ++j) {
            const int a = term.theta_source[j];
            if (a < 0) continue;
            if (e.derivative(3, 1, &j, gb.data(), buf.data()))
              for_each_penalty_split(e, 3, buf.data(), {3}, [&](const int* c, double w) {
                const int g3[3] = {rep[c[0]], rep[c[1]], rep[c[2]]};
                t1_pen[apair(a, a)] += d2[a] * w * e3(g3[0], g3[1], g3[2]) / 6.0;
                // mhat(r0, r1) vf_b[r2], averaged over which of the three is r2 (mhat is symmetric)
                for (int i = 0; i < 3; ++i) {
                  const int r2 = g3[i];
                  const double s2w = -0.5 * d1[a] * w * mhat(g3[(i + 1) % 3], g3[(i + 2) % 3]) / 3.0;
                  for (int b = 0; b < A; ++b) {
                    const double mult = (b == a) ? 2.0 : 1.0;
                    t1_pen[apair(a, b)] += mult * s2w * vf[b][r2];
                  }
                }
              });
            if (e.derivative(4, 1, &j, gb.data(), buf.data()))
              for_each_penalty_split(e, 4, buf.data(), {3, 1}, [&](const int* c, double w) {
                const int r0 = rep[c[0]], r1 = rep[c[1]], r2 = rep[c[2]], r3 = rep[c[3]];
                const double e3w = d1[a] * w * e3(r0, r1, r2) / 6.0;
                for (int b = 0; b < A; ++b) {
                  const double mult = (b == a) ? 2.0 : 1.0;
                  t1_pen[apair(a, b)] += mult * e3w * v[b][r3];
                }
              });
            for (int k2 = j; k2 < h; ++k2) {
              const int bh = term.theta_source[k2];
              if (bh < 0) continue;
              const int idx[2] = {j, k2};
              const double f = d1[a] * d1[bh];
              const double mult = (j != k2 && a == bh) ? 2.0 : 1.0;
              if (e.derivative(3, 2, idx, gb.data(), buf.data()))
                for_each_penalty_split(e, 3, buf.data(), {3}, [&](const int* c, double w) {
                  t1_pen[apair(a, bh)] += mult * f * w * e3(rep[c[0]], rep[c[1]], rep[c[2]]) / 6.0;
                });
            }
          }
        }
      }
    }
    out.assign(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    for (int a = 0, ab = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        const bool ha = a < Kh, hb = b < Kh;
        const int kp = ha && hb ? kpair(a, b) : -1;
        vec rhs(pass.begin() + lo.third_pair(lp(a, b)), pass.begin() + lo.third_pair(lp(a, b)) + N);
        for (int i = 0; i < N; ++i) rhs[i] += pp.Tvv[ab][i];
        if (hb) {
          const auto e = pp.E[b].times(v[a], N);
          for (int i = 0; i < N; ++i) rhs[i] += e[i];
        }
        if (ha) {
          const auto e = pp.E[a].times(v[b], N);
          for (int i = 0; i < N; ++i) rhs[i] += e[i];
        }
        if (kp >= 0)
          for (int i = 0; i < N; ++i) rhs[i] += pp.sab[kp][i];
        const double xt = -dot(hx, rhs);
        const double t1 = (3.0 * hm(a, b) + kc(a, b)) / 6.0 + xt - 0.5 * qf(b, a) - 0.5 * qf(a, b) + dot(vf[a], tmuvf[b]) + t1_pen[ab];
        double t4 = -dot(vf[a], tsigvf[b]);
        if (ha && hb) t4 += dot(pp.sab[kp], sigma_);
        else if (ha) t4 += esig[a][psi_[b - Kh]];
        else t4 += tsig_entry(psi_[a - Kh], psi_[b - Kh]);
        out[ab] = t1 - t2(a, b) - t2(b, a) - t4;
      }
  }

  // Term T5 of the Hessian of the cubic correction: Cov(R, dQ_a, dQ_b) for a <= b, from the 36 clusters and
  // the 70 contraction shapes over cumulants of orders 3 to 7
  void cubic_hessian_t5(const std::vector<vec>& v, std::vector<double>& out) {
    (void)v;
    const int N = n_, A = n_outer(), k = static_cast<int>(near_.size());
    if (!cubic_gauss_ && kink_order_ < 7)
      throw std::logic_error("laplace_marginal_criterion: the Hessian of the cubic correction without the cumulants to order 7");
    const int Db = chp_.lb.n_directions;
    auto pair_b = [&](int x, int y) {
      if (x > y) std::swap(x, y);
      return x * Db - x * (x - 1) / 2 + (y - x);
    };
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto dot_ptr = [&](const double* a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto k4 = [&](int a, int b, int c, int d) { return kap4_[((a * k + b) * k + c) * k + d]; };
    auto k5 = [&](int a, int b, int c, int d, int e) { return kap5_[(((a * k + b) * k + c) * k + d) * k + e]; };
    auto k6 = [&](int a, int b, int c, int d, int e, int f) {
      return kap6_[((((a * k + b) * k + c) * k + d) * k + e) * k + f];
    };
    auto k7 = [&](int a, int b, int c, int d, int e, int f, int g) {
      return kap7_[(((((a * k + b) * k + c) * k + d) * k + e) * k + f) * k + g];
    };
    auto idx2 = [&](int x, int y) { return x * k + y; };
    auto idx3 = [&](int x, int y, int z) { return (x * k + y) * k + z; };
    auto cww = [&](int i, int j) -> const vec& { return cww_[wpair(i, j)]; };
    auto apply_W = [&](const vec& x) {
      std::vector<double> zx(k, 0.0);
      for (int c = 0; c < k; ++c) zx[c] = dot(zcol_[c], x);
      vec o(N, 0.0);
      for (int c = 0; c < k; ++c)
        for (int d = 0; d < k; ++d) {
          const double f = amat_[c + k * d] * zx[d];
          for (int r = 0; r < N; ++r) o[r] += zcol_[c][r] * f;
        }
      return o;
    };

    // with a Gaussian near law (the route of Expectation Propagation) every cluster carrying a cumulant of order 3
    // or above vanishes: kc = 0 skips them, and only the Gaussian clusters are summed below
    const int kc = cubic_gauss_ ? 0 : k;
    // common vectors independent of (a, b)
    vec tauC(N), r1(N);
    const vec& cww00 = cww(0, 0);
    for (int i = 0; i < N; ++i) tauC[i] = ctau_[i] - cww00[i], r1[i] = 0.5 * cww00[i];
    const vec CtauC = c_times(tauC), Cr1 = c_times(r1);
    std::vector<vec> Ccww(static_cast<std::size_t>(k) * k);
    for (int i = 0; i < kc; ++i)
      for (int j = i; j < k; ++j) {
        Ccww[idx2(i, j)] = c_times(cww(i + 1, j + 1));
        if (i != j) Ccww[idx2(j, i)] = Ccww[idx2(i, j)];
      }
    std::vector<vec> tauD(A, vec(N, 0.0));
    std::vector<std::vector<vec>> hdB(A, std::vector<vec>(k));
    for (int a = 0; a < A; ++a) {
      const double* tb = chp_.beta[a].data() + chp_.lb.tau();
      for (int i = 0; i < N; ++i) tauD[a][i] = tb[i];
      for (int c = 0; c < kc; ++c)
        for (int d = 0; d < k; ++d) {
          const double mcd = chp_.m[a][c * k + d];
          const vec& wcd = cww(c + 1, d + 1);
          for (int i = 0; i < N; ++i) tauD[a][i] -= mcd * wcd[i];
        }
      for (int i = 0; i < N; ++i) tauD[a][i] *= 2.0;
      for (int c = 0; c < kc; ++c) hdB[a][c] = chp_.hd[a].times(bcol_[c], N);
    }

    // single-index clusters independent of (a, b)
    std::vector<double> c_R2(static_cast<std::size_t>(k) * k), c_T1(k), c_T3(static_cast<std::size_t>(k) * k * k), c_r1(k);
    for (int i = 0; i < kc; ++i) {
      c_T1[i] = dot(bcol_[i], tauC);
      c_r1[i] = 0.5 * tw(0, 0, i + 1);
      for (int j = 0; j < k; ++j) {
        c_R2[idx2(i, j)] = tw(0, i + 1, j + 1);
        for (int l = 0; l < k; ++l) c_T3[idx3(i, j, l)] = tw(i + 1, j + 1, l + 1);
      }
    }

    // per-direction clusters
    std::vector<std::vector<double>> c_R2H(A, std::vector<double>(static_cast<std::size_t>(k) * k));
    std::vector<std::vector<double>> c_R2l(A, std::vector<double>(k));
    std::vector<std::vector<double>> c_TH_01(A, std::vector<double>(k)), c_TH_10(A, std::vector<double>(k));
    std::vector<std::vector<double>> c_TH_21(A, std::vector<double>(static_cast<std::size_t>(k) * k * k));
    std::vector<std::vector<double>> c_Tl(A, std::vector<double>(static_cast<std::size_t>(k) * k));
    std::vector<std::vector<double>> c_r1H(A, std::vector<double>(k));
    for (int a = 0; a < A; ++a) {
      for (int i = 0; i < kc; ++i) {
        c_R2l[a][i] = dot(cww(0, i + 1), chp_.cl[a]);
        c_TH_01[a][i] = dot(tauC, chp_.y[a][i]);
        c_TH_10[a][i] = dot(bcol_[i], tauD[a]);
        c_r1H[a][i] = dot(r1, chp_.y[a][i]);
        for (int j = 0; j < k; ++j) {
          c_R2H[a][idx2(i, j)] = dot(cww(0, i + 1), chp_.y[a][j]);
          c_Tl[a][idx2(i, j)] = dot(cww(i + 1, j + 1), chp_.cl[a]);
          for (int l = 0; l < k; ++l) c_TH_21[a][idx3(i, j, l)] = dot(cww(i + 1, j + 1), chp_.y[a][l]);
        }
      }
    }

    // pure part of trace3(a, b) = tr(R2 Hi Ha Hi Hb Hi): selected second derivative or dense fallback
    std::vector<double> pure_tr3(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    bool use_selected = selected_ && !wctc_.dense;
    if (use_selected) {
      const auto& Hm = det_matrix();
      const std::size_t nz = Hm.values.size();
      auto map_lower = [&](const entry_list& M, std::vector<double>& dv) {
        dv.assign(nz, 0.0);
        for (std::size_t q = 0; q < M.v.size(); ++q) {
          const int r = M.r[q], c = M.c[q];
          if (r < c || M.v[q] == 0.0 || held_[r] || held_[c]) continue;
          const int* first = Hm.row_idx.data() + Hm.col_ptr[c];
          const int* last = Hm.row_idx.data() + Hm.col_ptr[c + 1];
          const int* p = std::lower_bound(first, last, r);
          if (p == last || *p != r) return false;
          dv[p - Hm.row_idx.data()] += M.v[q];
        }
        return true;
      };
      std::vector<double> dv_r;
      std::vector<std::vector<double>> dv_hd(A);
      use_selected = map_lower(tmu_, dv_r);
      for (int a = 0; use_selected && a < A; ++a) use_selected = map_lower(chp_.hd[a], dv_hd[a]);
      for (int a = 0, ab = 0; use_selected && a < A; ++a) {
        if (!det().compute_selected_inverse_second_derivative(dv_hd[a].data(), dv_r.data())) {
          use_selected = false;
          break;
        }
        w_stale_ = true;
        for (int b = a; b < A; ++b, ++ab)
          pure_tr3[ab] = 0.5 * det().selected_inverse_second_derivative_dot(dv_hd[b].data());
      }
    }
    if (!use_selected) {
      if (!have_hi_) dense_inverse();
      // HiMR = Hi R2 Hi, then for each a: Va = HiMR Ha Hi, pure_tr3[ab] = tr(Va Hb)
      vec MR(static_cast<std::size_t>(N) * N, 0.0);
      for (std::size_t q = 0; q < tmu_.v.size(); ++q) {
        const int r = tmu_.r[q], c = tmu_.c[q];
        const double val = tmu_.v[q];
        for (int j = 0; j < N; ++j) MR[r + static_cast<std::size_t>(N) * j] += val * Hi_[c + static_cast<std::size_t>(N) * j];
      }
      vec HiMR(static_cast<std::size_t>(N) * N, 0.0);
      for (int j = 0; j < N; ++j)
        for (int s = 0; s < N; ++s) {
          const double u = MR[s + static_cast<std::size_t>(N) * j];
          if (u == 0.0) continue;
          for (int i = 0; i < N; ++i) HiMR[i + static_cast<std::size_t>(N) * j] += Hi_[i + static_cast<std::size_t>(N) * s] * u;
        }
      vec Ua(static_cast<std::size_t>(N) * N), Va(static_cast<std::size_t>(N) * N);
      for (int a = 0, ab = 0; a < A; ++a) {
        std::fill(Ua.begin(), Ua.end(), 0.0);
        const auto& Ha = chp_.hd[a];
        for (std::size_t q = 0; q < Ha.v.size(); ++q) {
          const int r = Ha.r[q], c = Ha.c[q];
          const double val = Ha.v[q];
          for (int i = 0; i < N; ++i) Ua[i + static_cast<std::size_t>(N) * c] += HiMR[i + static_cast<std::size_t>(N) * r] * val;
        }
        std::fill(Va.begin(), Va.end(), 0.0);
        for (int j = 0; j < N; ++j)
          for (int s = 0; s < N; ++s) {
            const double u = Hi_[s + static_cast<std::size_t>(N) * j];
            if (u == 0.0) continue;
            for (int i = 0; i < N; ++i) Va[i + static_cast<std::size_t>(N) * j] += Ua[i + static_cast<std::size_t>(N) * s] * u;
          }
        for (int b = a; b < A; ++b, ++ab) {
          const auto& Hb = chp_.hd[b];
          double s = 0.0;
          for (std::size_t q = 0; q < Hb.v.size(); ++q)
            s += Va[Hb.c[q] + static_cast<std::size_t>(N) * Hb.r[q]] * Hb.v[q];
          pure_tr3[ab] = s;
        }
      }
    }

    auto trace3 = [&](int a, int b, int ab) {
      const auto& Ha = chp_.hd[a];
      const auto& Hb = chp_.hd[b];
      double tr = pure_tr3[ab];
      for (int d = 0; d < k; ++d) {
        const vec& zd = zcol_[d];
        const vec hb_z = Hb.times(zd, N);
        const vec hi_hb_z = hi_times(hb_z);
        const vec w_hb_z = apply_W(hb_z);
        const vec ha_z = Ha.times(zd, N);
        const vec hi_ha_z = hi_times(ha_z);
        const vec w_ha_z = apply_W(ha_z);
        const vec r2_z = tmu_.times(zd, N);
        const vec hi_r2_z = hi_times(r2_z);

        // the 7 terms of tr(R2 X Ha Y Hb Zm) with at least one W, rotated so a W is last
        const vec t1 = tmu_.times(hi_times(Ha.times(hi_hb_z, N)), N);       // (Hi, Hi, W): R2 Hi Ha Hi Hb W
        const vec t2 = Hb.times(hi_times(tmu_.times(hi_ha_z, N)), N);       // (Hi, W, Hi): Hb Hi R2 Hi Ha W
        const vec t3 = Ha.times(hi_times(Hb.times(hi_r2_z, N)), N);         // (W, Hi, Hi): Ha Hi Hb Hi R2 W
        const vec t4 = tmu_.times(hi_times(Ha.times(w_hb_z, N)), N);        // (Hi, W, W):  R2 Hi Ha W Hb W
        const vec t5 = tmu_.times(apply_W(Ha.times(hi_hb_z, N)), N);        // (W, Hi, W):  R2 W Ha Hi Hb W
        const vec t6 = Hb.times(hi_times(tmu_.times(w_ha_z, N)), N);        // (W, W, Hi):  Hb Hi R2 W Ha W
        const vec t7 = tmu_.times(apply_W(Ha.times(w_hb_z, N)), N);         // (W, W, W):   R2 W Ha W Hb W
        vec sum(N);
        for (int i = 0; i < N; ++i) sum[i] = t1[i] + t2[i] + t3[i] + t4[i] + t5[i] + t6[i] + t7[i];
        for (int c = 0; c < k; ++c) tr += amat_[c + k * d] * dot(zcol_[c], sum);
      }
      return tr;
    };

    out.assign(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    std::vector<double> c_HaHb(static_cast<std::size_t>(k) * k), c_Halb(k), c_laHb(k);
    std::vector<double> c_THaHb_111(static_cast<std::size_t>(k) * k * k);
    std::vector<double> c_THaHb_201(static_cast<std::size_t>(k) * k * k);
    std::vector<double> c_THaHb_210(static_cast<std::size_t>(k) * k * k);
    for (int a = 0, ab = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        const auto& c_Ha = chp_.bhb[a];
        const auto& c_Hb = chp_.bhb[b];
        const auto& c_la = chp_.bl[a];
        const auto& c_lb = chp_.bl[b];
        const auto& c_R2Ha = c_R2H[a];
        const auto& c_R2Hb = c_R2H[b];
        const auto& c_R2la = c_R2l[a];
        const auto& c_R2lb = c_R2l[b];
        const auto& c_THa_01 = c_TH_01[a];
        const auto& c_THa_10 = c_TH_10[a];
        const auto& c_THa_21 = c_TH_21[a];
        const auto& c_THb_01 = c_TH_01[b];
        const auto& c_THb_10 = c_TH_10[b];
        const auto& c_THb_21 = c_TH_21[b];
        const auto& c_Tla = c_Tl[a];
        const auto& c_Tlb = c_Tl[b];
        const auto& c_r1Ha = c_r1H[a];
        const auto& c_r1Hb = c_r1H[b];

        for (int i = 0; i < kc; ++i) {
          c_Halb[i] = dot(hdB[a][i], chp_.cl[b]);
          c_laHb[i] = dot(chp_.cl[a], hdB[b][i]);
          for (int j = 0; j < k; ++j) c_HaHb[idx2(i, j)] = dot(hdB[a][i], chp_.y[b][j]);
        }
        const double c_R2HaHb = trace3(a, b, ab);
        const double c_R2lalb = dot(chp_.cl[a], tmu_.times(chp_.cl[b], N));
        const vec hd_a_cl_b = chp_.hd[a].times(chp_.cl[b], N);
        const vec hd_b_cl_a = chp_.hd[b].times(chp_.cl[a], N);
        if (cubic_gauss_) {  // the eight Gaussian clusters
          out[ab] = c_R2HaHb + c_R2lalb +
                    0.5 * (dot(CtauC, hd_a_cl_b) + dot(tauD[a], chp_.cl[b]) + dot(CtauC, hd_b_cl_a) +
                           dot(tauD[b], chp_.cl[a])) +
                    dot(Cr1, hd_a_cl_b) + dot(Cr1, hd_b_cl_a);
          continue;
        }
        const double c_THalb_1 = dot(CtauC, hd_a_cl_b);
        const double c_THalb_2 = dot(tauD[a], chp_.cl[b]);
        const double c_TlaHb_1 = dot(CtauC, hd_b_cl_a);
        const double c_TlaHb_2 = dot(tauD[b], chp_.cl[a]);
        const double c_r1Halb = dot(Cr1, hd_a_cl_b);
        const double c_r1laHb = dot(Cr1, hd_b_cl_a);
        std::vector<vec> hd_a_yb(k), hd_b_ya(k);
        for (int i = 0; i < k; ++i) {
          hd_a_yb[i] = chp_.hd[a].times(chp_.y[b][i], N);
          hd_b_ya[i] = chp_.hd[b].times(chp_.y[a][i], N);
        }
        for (int iA = 0; iA < k; ++iA)
          for (int iB = 0; iB < k; ++iB)
            for (int iC = 0; iC < k; ++iC) {
              const double* tby = chp_.beta[b].data() + chp_.lb.third_pair(pair_b(A + 1 + iA, A + 1 + k + iC));
              c_THaHb_111[idx3(iA, iB, iC)] = dot_ptr(tby, chp_.y[a][iB]);
              c_THaHb_201[idx3(iA, iB, iC)] = dot(Ccww[idx2(iA, iB)], hd_a_yb[iC]);
              c_THaHb_210[idx3(iA, iB, iC)] = dot(Ccww[idx2(iA, iB)], hd_b_ya[iC]);
            }

        double total = 0.0;

        // 1/4    k3[ABC] k3[DEF] (('R2',), (2,), ())[DE] (('Ha',), (2,), ())[AB] (('Hb',), (2,), ())[CF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_R2[idx2(iD, iE)] * c_Ha[idx2(iA, iB)] * c_Hb[idx2(iC, iF)];
          total += (1.0 / 4.0) * s;
        }
        // 1/8    k6[ABCDEF] (('R2',), (2,), ())[AB] (('Ha',), (2,), ())[CD] (('Hb',), (2,), ())[EF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k6(iA, iB, iC, iD, iE, iF) * c_R2[idx2(iA, iB)] * c_Ha[idx2(iC, iD)] * c_Hb[idx2(iE, iF)];
          total += (1.0 / 8.0) * s;
        }
        // 1/2    k4[ABCD] (('R2', 'Hb'), (1, 1), (((0, 1), 1),))[AD] (('Ha',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_R2Hb[idx2(iA, iD)] * c_Ha[idx2(iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/4    k3[ABC] k3[DEF] (('R2',), (2,), ())[DA] (('Ha',), (2,), ())[BC] (('Hb',), (2,), ())[EF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_R2[idx2(iD, iA)] * c_Ha[idx2(iB, iC)] * c_Hb[idx2(iE, iF)];
          total += (1.0 / 4.0) * s;
        }
        // 1/2    k4[ABCD] (('R2',), (2,), ())[AB] (('Ha', 'Hb'), (1, 1), (((0, 1), 1),))[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_R2[idx2(iA, iB)] * c_HaHb[idx2(iC, iD)];
          total += (1.0 / 2.0) * s;
        }
        // 1      (('R2', 'Ha', 'Hb'), (0, 0, 0), (((0, 1), 1), ((0, 2), 1), ((1, 2), 1)))[]
        total += c_R2HaHb;
        // 1/4    k3[ABC] k3[DEF] (('R2',), (2,), ())[AB] (('Ha',), (2,), ())[CD] (('Hb',), (2,), ())[EF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_R2[idx2(iA, iB)] * c_Ha[idx2(iC, iD)] * c_Hb[idx2(iE, iF)];
          total += (1.0 / 4.0) * s;
        }
        // 1/2    k4[ABCD] (('R2', 'Ha'), (1, 1), (((0, 1), 1),))[AB] (('Hb',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_R2Ha[idx2(iA, iB)] * c_Hb[idx2(iC, iD)];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] k3[DEF] (('R2',), (2,), ())[DA] (('Ha',), (2,), ())[EB] (('Hb',), (2,), ())[CF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_R2[idx2(iD, iA)] * c_Ha[idx2(iE, iB)] * c_Hb[idx2(iC, iF)];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] (('R2', 'lb'), (1, 0), (((0, 1), 1),))[A] (('Ha',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2lb[iA] * c_Ha[idx2(iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/4    k5[ABCDE] (('R2',), (2,), ())[AB] (('Ha',), (2,), ())[CD] (('lb',), (1,), ())[E]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_R2[idx2(iA, iB)] * c_Ha[idx2(iC, iD)] * c_lb[iE];
          total += (1.0 / 4.0) * s;
        }
        // 1      k3[ABC] (('R2', 'Ha'), (1, 1), (((0, 1), 1),))[AB] (('lb',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2Ha[idx2(iA, iB)] * c_lb[iC];
          total += s;
        }
        // 1/2    k3[ABC] (('R2',), (2,), ())[AB] (('Ha', 'lb'), (1, 0), (((0, 1), 1),))[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2[idx2(iA, iB)] * c_Halb[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] (('R2', 'la'), (1, 0), (((0, 1), 1),))[A] (('Hb',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2la[iA] * c_Hb[idx2(iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/4    k5[ABCDE] (('R2',), (2,), ())[AB] (('la',), (1,), ())[C] (('Hb',), (2,), ())[DE]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_R2[idx2(iA, iB)] * c_la[iC] * c_Hb[idx2(iD, iE)];
          total += (1.0 / 4.0) * s;
        }
        // 1      k3[ABC] (('R2', 'Hb'), (1, 1), (((0, 1), 1),))[AC] (('la',), (1,), ())[B]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2Hb[idx2(iA, iC)] * c_la[iB];
          total += s;
        }
        // 1/2    k3[ABC] (('R2',), (2,), ())[AB] (('la', 'Hb'), (0, 1), (((0, 1), 1),))[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_R2[idx2(iA, iB)] * c_laHb[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k4[ABCD] (('R2',), (2,), ())[AB] (('la',), (1,), ())[C] (('lb',), (1,), ())[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_R2[idx2(iA, iB)] * c_la[iC] * c_lb[iD];
          total += (1.0 / 2.0) * s;
        }
        // 1      (('R2', 'la', 'lb'), (0, 0, 0), (((0, 1), 1), ((0, 2), 1)))[]
        total += c_R2lalb;
        // 1/4    k3[ABC] (('T', 'Hb'), (0, 1), (((0, 0), 1), ((0, 1), 1)))[C] (('Ha',), (2,), ())[AB]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THb_01[iC] * c_Ha[idx2(iA, iB)];
          total += (1.0 / 4.0) * s;
        }
        // 1/12   k3[ABC] k4[DEFG] (('T',), (3,), ())[DEF] (('Ha',), (2,), ())[AB] (('Hb',), (2,), ())[CG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k3(iA, iB, iC) * k4(iD, iE, iF, iG) * c_T3[idx3(iD, iE, iF)] * c_Ha[idx2(iA, iB)] * c_Hb[idx2(iC, iG)];
          total += (1.0 / 12.0) * s;
        }
        // 1/8    k5[ABCDE] (('T',), (1,), (((0, 0), 1),))[A] (('Ha',), (2,), ())[BC] (('Hb',), (2,), ())[DE]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_T1[iA] * c_Ha[idx2(iB, iC)] * c_Hb[idx2(iD, iE)];
          total += (1.0 / 8.0) * s;
        }
        // 1/24   k7[ABCDEFG] (('T',), (3,), ())[ABC] (('Ha',), (2,), ())[DE] (('Hb',), (2,), ())[FG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k7(iA, iB, iC, iD, iE, iF, iG) * c_T3[idx3(iA, iB, iC)] * c_Ha[idx2(iD, iE)] * c_Hb[idx2(iF, iG)];
          total += (1.0 / 24.0) * s;
        }
        // 1/4    k4[ABCD] k3[EFG] (('T',), (3,), ())[EFA] (('Ha',), (2,), ())[BC] (('Hb',), (2,), ())[DG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k4(iA, iB, iC, iD) * k3(iE, iF, iG) * c_T3[idx3(iE, iF, iA)] * c_Ha[idx2(iB, iC)] * c_Hb[idx2(iD, iG)];
          total += (1.0 / 4.0) * s;
        }
        // 1/4    k5[ABCDE] (('T', 'Hb'), (2, 1), (((0, 1), 1),))[ABE] (('Ha',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_THb_21[idx3(iA, iB, iE)] * c_Ha[idx2(iC, iD)];
          total += (1.0 / 4.0) * s;
        }
        // 1/8    k3[ABC] k4[DEFG] (('T',), (3,), ())[DEA] (('Ha',), (2,), ())[BC] (('Hb',), (2,), ())[FG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k3(iA, iB, iC) * k4(iD, iE, iF, iG) * c_T3[idx3(iD, iE, iA)] * c_Ha[idx2(iB, iC)] * c_Hb[idx2(iF, iG)];
          total += (1.0 / 8.0) * s;
        }
        // 1/4    k3[ABC] (('T', 'Hb'), (1, 0), (((0, 1), 2),))[A] (('Ha',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THb_10[iA] * c_Ha[idx2(iB, iC)];
          total += (1.0 / 4.0) * s;
        }
        // 1/8    k4[ABCD] k3[EFG] (('T',), (3,), ())[EAB] (('Ha',), (2,), ())[CD] (('Hb',), (2,), ())[FG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k4(iA, iB, iC, iD) * k3(iE, iF, iG) * c_T3[idx3(iE, iA, iB)] * c_Ha[idx2(iC, iD)] * c_Hb[idx2(iF, iG)];
          total += (1.0 / 8.0) * s;
        }
        // 1/2    k3[ABC] (('T',), (1,), (((0, 0), 1),))[A] (('Ha', 'Hb'), (1, 1), (((0, 1), 1),))[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_T1[iA] * c_HaHb[idx2(iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/6    k5[ABCDE] (('T',), (3,), ())[ABC] (('Ha', 'Hb'), (1, 1), (((0, 1), 1),))[DE]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_T3[idx3(iA, iB, iC)] * c_HaHb[idx2(iD, iE)];
          total += (1.0 / 6.0) * s;
        }
        // 1/2    k3[ABC] (('T', 'Ha', 'Hb'), (2, 0, 1), (((0, 1), 1), ((1, 2), 1)))[ABC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THaHb_201[idx3(iA, iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] (('T', 'Ha', 'Hb'), (2, 1, 0), (((0, 2), 1), ((1, 2), 1)))[ABC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THaHb_210[idx3(iA, iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/4    k3[ABC] (('T', 'Ha'), (0, 1), (((0, 0), 1), ((0, 1), 1)))[A] (('Hb',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THa_01[iA] * c_Hb[idx2(iB, iC)];
          total += (1.0 / 4.0) * s;
        }
        // 1/12   k4[ABCD] k3[EFG] (('T',), (3,), ())[ABC] (('Ha',), (2,), ())[DE] (('Hb',), (2,), ())[FG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k4(iA, iB, iC, iD) * k3(iE, iF, iG) * c_T3[idx3(iA, iB, iC)] * c_Ha[idx2(iD, iE)] * c_Hb[idx2(iF, iG)];
          total += (1.0 / 12.0) * s;
        }
        // 1/4    k3[ABC] k4[DEFG] (('T',), (3,), ())[DAB] (('Ha',), (2,), ())[CE] (('Hb',), (2,), ())[FG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k3(iA, iB, iC) * k4(iD, iE, iF, iG) * c_T3[idx3(iD, iA, iB)] * c_Ha[idx2(iC, iE)] * c_Hb[idx2(iF, iG)];
          total += (1.0 / 4.0) * s;
        }
        // 1/4    k5[ABCDE] (('T', 'Ha'), (2, 1), (((0, 1), 1),))[ABC] (('Hb',), (2,), ())[DE]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_THa_21[idx3(iA, iB, iC)] * c_Hb[idx2(iD, iE)];
          total += (1.0 / 4.0) * s;
        }
        // 1/2    k4[ABCD] k3[EFG] (('T',), (3,), ())[EAB] (('Ha',), (2,), ())[FC] (('Hb',), (2,), ())[DG]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      for (int iG = 0; iG < k; ++iG)
                        s += k4(iA, iB, iC, iD) * k3(iE, iF, iG) * c_T3[idx3(iE, iA, iB)] * c_Ha[idx2(iF, iC)] * c_Hb[idx2(iD, iG)];
          total += (1.0 / 2.0) * s;
        }
        // 1      k3[ABC] (('T', 'Ha', 'Hb'), (1, 1, 1), (((0, 1), 1), ((0, 2), 1)))[ABC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THaHb_111[idx3(iA, iB, iC)];
          total += s;
        }
        // 1/4    k3[ABC] (('T', 'Ha'), (1, 0), (((0, 1), 2),))[A] (('Hb',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_THa_10[iA] * c_Hb[idx2(iB, iC)];
          total += (1.0 / 4.0) * s;
        }
        // 1/4    k3[ABC] k3[DEF] (('T',), (3,), ())[DEA] (('Ha',), (2,), ())[BC] (('lb',), (1,), ())[F]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_T3[idx3(iD, iE, iA)] * c_Ha[idx2(iB, iC)] * c_lb[iF];
          total += (1.0 / 4.0) * s;
        }
        // 1/4    k4[ABCD] (('T', 'lb'), (2, 0), (((0, 1), 1),))[AB] (('Ha',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_Tlb[idx2(iA, iB)] * c_Ha[idx2(iC, iD)];
          total += (1.0 / 4.0) * s;
        }
        // 1/12   k6[ABCDEF] (('T',), (3,), ())[ABC] (('Ha',), (2,), ())[DE] (('lb',), (1,), ())[F]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k6(iA, iB, iC, iD, iE, iF) * c_T3[idx3(iA, iB, iC)] * c_Ha[idx2(iD, iE)] * c_lb[iF];
          total += (1.0 / 12.0) * s;
        }
        // 1/4    k4[ABCD] (('T',), (1,), (((0, 0), 1),))[A] (('Ha',), (2,), ())[BC] (('lb',), (1,), ())[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_T1[iA] * c_Ha[idx2(iB, iC)] * c_lb[iD];
          total += (1.0 / 4.0) * s;
        }
        // 1/2    (('T', 'Ha', 'lb'), (0, 0, 0), (((0, 1), 2), ((0, 2), 1)))[]
        total += (1.0 / 2.0) * c_THalb_2;
        // 1/2    k4[ABCD] (('T', 'Ha'), (2, 1), (((0, 1), 1),))[ABC] (('lb',), (1,), ())[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_THa_21[idx3(iA, iB, iC)] * c_lb[iD];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    (('T', 'Ha', 'lb'), (0, 0, 0), (((0, 0), 1), ((0, 1), 1), ((1, 2), 1)))[]
        total += (1.0 / 2.0) * c_THalb_1;
        // 1/2    k3[ABC] k3[DEF] (('T',), (3,), ())[DAB] (('Ha',), (2,), ())[CE] (('lb',), (1,), ())[F]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_T3[idx3(iD, iA, iB)] * c_Ha[idx2(iC, iE)] * c_lb[iF];
          total += (1.0 / 2.0) * s;
        }
        // 1/6    k4[ABCD] (('T',), (3,), ())[ABC] (('Ha', 'lb'), (1, 0), (((0, 1), 1),))[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_T3[idx3(iA, iB, iC)] * c_Halb[iD];
          total += (1.0 / 6.0) * s;
        }
        // 1/4    k3[ABC] k3[DEF] (('T',), (3,), ())[DAB] (('la',), (1,), ())[C] (('Hb',), (2,), ())[EF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_T3[idx3(iD, iA, iB)] * c_la[iC] * c_Hb[idx2(iE, iF)];
          total += (1.0 / 4.0) * s;
        }
        // 1/4    k4[ABCD] (('T', 'la'), (2, 0), (((0, 1), 1),))[AB] (('Hb',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_Tla[idx2(iA, iB)] * c_Hb[idx2(iC, iD)];
          total += (1.0 / 4.0) * s;
        }
        // 1/12   k6[ABCDEF] (('T',), (3,), ())[ABC] (('la',), (1,), ())[D] (('Hb',), (2,), ())[EF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k6(iA, iB, iC, iD, iE, iF) * c_T3[idx3(iA, iB, iC)] * c_la[iD] * c_Hb[idx2(iE, iF)];
          total += (1.0 / 12.0) * s;
        }
        // 1/4    k4[ABCD] (('T',), (1,), (((0, 0), 1),))[A] (('la',), (1,), ())[B] (('Hb',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_T1[iA] * c_la[iB] * c_Hb[idx2(iC, iD)];
          total += (1.0 / 4.0) * s;
        }
        // 1/2    (('T', 'la', 'Hb'), (0, 0, 0), (((0, 1), 1), ((0, 2), 2)))[]
        total += (1.0 / 2.0) * c_TlaHb_2;
        // 1/2    k4[ABCD] (('T', 'Hb'), (2, 1), (((0, 1), 1),))[ABD] (('la',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_THb_21[idx3(iA, iB, iD)] * c_la[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    (('T', 'la', 'Hb'), (0, 0, 0), (((0, 0), 1), ((0, 2), 1), ((1, 2), 1)))[]
        total += (1.0 / 2.0) * c_TlaHb_1;
        // 1/2    k3[ABC] k3[DEF] (('T',), (3,), ())[DEA] (('la',), (1,), ())[B] (('Hb',), (2,), ())[CF]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    for (int iF = 0; iF < k; ++iF)
                      s += k3(iA, iB, iC) * k3(iD, iE, iF) * c_T3[idx3(iD, iE, iA)] * c_la[iB] * c_Hb[idx2(iC, iF)];
          total += (1.0 / 2.0) * s;
        }
        // 1/6    k4[ABCD] (('T',), (3,), ())[ABC] (('la', 'Hb'), (0, 1), (((0, 1), 1),))[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_T3[idx3(iA, iB, iC)] * c_laHb[iD];
          total += (1.0 / 6.0) * s;
        }
        // 1/2    k3[ABC] (('T',), (1,), (((0, 0), 1),))[A] (('la',), (1,), ())[B] (('lb',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_T1[iA] * c_la[iB] * c_lb[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/6    k5[ABCDE] (('T',), (3,), ())[ABC] (('la',), (1,), ())[D] (('lb',), (1,), ())[E]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_T3[idx3(iA, iB, iC)] * c_la[iD] * c_lb[iE];
          total += (1.0 / 6.0) * s;
        }
        // 1/2    k3[ABC] (('T', 'lb'), (2, 0), (((0, 1), 1),))[AB] (('la',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_Tlb[idx2(iA, iB)] * c_la[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] (('T', 'la'), (2, 0), (((0, 1), 1),))[AB] (('lb',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_Tla[idx2(iA, iB)] * c_lb[iC];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k3[ABC] (('r1', 'Hb'), (0, 1), (((0, 1), 1),))[C] (('Ha',), (2,), ())[AB]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_r1Hb[iC] * c_Ha[idx2(iA, iB)];
          total += (1.0 / 2.0) * s;
        }
        // 1/4    k5[ABCDE] (('r1',), (1,), ())[A] (('Ha',), (2,), ())[BC] (('Hb',), (2,), ())[DE]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD)
                  for (int iE = 0; iE < k; ++iE)
                    s += k5(iA, iB, iC, iD, iE) * c_r1[iA] * c_Ha[idx2(iB, iC)] * c_Hb[idx2(iD, iE)];
          total += (1.0 / 4.0) * s;
        }
        // 1      k3[ABC] (('r1',), (1,), ())[A] (('Ha', 'Hb'), (1, 1), (((0, 1), 1),))[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_r1[iA] * c_HaHb[idx2(iB, iC)];
          total += s;
        }
        // 1/2    k3[ABC] (('r1', 'Ha'), (0, 1), (((0, 1), 1),))[A] (('Hb',), (2,), ())[BC]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_r1Ha[iA] * c_Hb[idx2(iB, iC)];
          total += (1.0 / 2.0) * s;
        }
        // 1/2    k4[ABCD] (('r1',), (1,), ())[A] (('Ha',), (2,), ())[BC] (('lb',), (1,), ())[D]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_r1[iA] * c_Ha[idx2(iB, iC)] * c_lb[iD];
          total += (1.0 / 2.0) * s;
        }
        // 1      (('r1', 'Ha', 'lb'), (0, 0, 0), (((0, 1), 1), ((1, 2), 1)))[]
        total += c_r1Halb;
        // 1/2    k4[ABCD] (('r1',), (1,), ())[A] (('la',), (1,), ())[B] (('Hb',), (2,), ())[CD]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC)
                for (int iD = 0; iD < k; ++iD) s += k4(iA, iB, iC, iD) * c_r1[iA] * c_la[iB] * c_Hb[idx2(iC, iD)];
          total += (1.0 / 2.0) * s;
        }
        // 1      (('r1', 'la', 'Hb'), (0, 0, 0), (((0, 2), 1), ((1, 2), 1)))[]
        total += c_r1laHb;
        // 1      k3[ABC] (('r1',), (1,), ())[A] (('la',), (1,), ())[B] (('lb',), (1,), ())[C]
        {
          double s = 0.0;
          for (int iA = 0; iA < k; ++iA)
            for (int iB = 0; iB < k; ++iB)
              for (int iC = 0; iC < k; ++iC) s += k3(iA, iB, iC) * c_r1[iA] * c_la[iB] * c_lb[iC];
          total += s;
        }

        out[ab] = total;
      }
  }

  // first-order parts (P_a, s_a, E_a, tau^(a)) and the penalties' tau (needs Hi)
  void penalty_first(penalty_parts& pp, int level) const {
    const int N = n_, Kh = K();
    const auto& pen = inner_.penalties();
    optimizers::optimizer_vector uv("u", n_outer());
    for (int a = 0; a < n_outer(); ++a) uv(a) = u_last_[a];
    vec d1, d2;
    chain(uv, d1, d2);
    pp.P.assign(Kh, 0.0), pp.s.assign(Kh, vec(N, 0.0)), pp.E.assign(Kh, {}), pp.tau_a.assign(Kh, vec(N, 0.0));
    pp.tau.assign(N, 0.0);
    std::vector<double> b, buf;
    auto x = [&](int j) { return xhat_[j]; };
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& term = pen.terms()[t];
      auto& e = pen.evaluator(t);
      buf.resize(std::max({e.tensor_size(3), e.tensor_size(2), e.tensor_size(1), e.dim(), 1}));
      for (const auto& rep : term.replicates) {
        pen.gather(x, t, rep, b);
        if (e.derivative(3, 0, nullptr, b.data(), buf.data()))
          for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double v) {
            pp.tau[rep[c[2]]] += mfill(rep[c[0]], rep[c[1]]) * v;
          });
        // Factor 2: tau, tau^(a) and Q enter the gradient and Hessian with 1/2, while C enters with 1.
        if (e.has_criterion_term() && e.criterion_term_derivative(1, 0, nullptr, b.data(), buf.data()))
          for (int k = 0; k < e.dim(); ++k) pp.tau[rep[k]] += 2.0 * buf[k];
        for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
          const int a = term.theta_source[j];
          if (a < 0) continue;
          const double f = d1[a];
          if (e.derivative(0, 1, &j, b.data(), buf.data())) pp.P[a] += f * buf[0];
          if (e.derivative(1, 1, &j, b.data(), buf.data()))
            for_each_penalty_entry(e, 1, buf.data(), [&](const int* c, double v) { pp.s[a][rep[c[0]]] += f * v; });
          if (e.derivative(2, 1, &j, b.data(), buf.data()))
            for_each_penalty_entry(e, 2, buf.data(), [&](const int* c, double v) { pp.E[a].add(rep[c[0]], rep[c[1]], f * v); });
          if (e.derivative(3, 1, &j, b.data(), buf.data()))
            for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double v) {
              pp.tau_a[a][rep[c[2]]] += f * mfill(rep[c[0]], rep[c[1]]) * v;
            });
          if (e.has_criterion_term()) {
            if (e.criterion_term_derivative(0, 1, &j, b.data(), buf.data())) pp.P[a] += f * buf[0];
            if (e.criterion_term_derivative(1, 1, &j, b.data(), buf.data()))
              for (int k = 0; k < e.dim(); ++k) pp.tau_a[a][rep[k]] += 2.0 * f * buf[k];
          }
        }
      }
    }
    (void)level;
  }

  // second-order parts: P_ab, s_ab, E_ab, T_pen[v_a], T_pen[v_a, v_b], Q_pen[Hi; v_a, v_b]
  void penalty_second(penalty_parts& pp, const std::vector<vec>& v) const {
    const int N = n_, Kh = K(), A = n_outer();
    const auto& pen = inner_.penalties();
    optimizers::optimizer_vector uv("u", A);
    for (int a = 0; a < A; ++a) uv(a) = u_last_[a];
    vec d1, d2;
    chain(uv, d1, d2);
    const int npair = Kh * (Kh + 1) / 2, apair = A * (A + 1) / 2;
    pp.Pab.assign(npair, 0.0), pp.sab.assign(npair, vec(N, 0.0)), pp.Eab.assign(npair, {});
    pp.Tv.assign(A, {}), pp.Tvv.assign(apair, vec(N, 0.0)), pp.Qvv.assign(apair, 0.0);
    auto pair = [&](int a, int b) { return a * Kh - a * (a - 1) / 2 + (b - a); };  // a <= b
    std::vector<double> b, buf;
    auto x = [&](int j) { return xhat_[j]; };
    for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
      const auto& term = pen.terms()[t];
      auto& e = pen.evaluator(t);
      const int h = static_cast<int>(term.theta_source.size());
      bool estimated = false;
      for (int a : term.theta_source) estimated = estimated || a >= 0;
      if (estimated && e.theta_regularity() < 2)
        throw std::invalid_argument("laplace_marginal_criterion: an estimated hyperparameter of a penalty that is not C2 in theta");
      buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), e.tensor_size(2), e.tensor_size(1), e.dim(), 1}));
      for (const auto& rep : term.replicates) {
        pen.gather(x, t, rep, b);
        if (e.derivative(3, 0, nullptr, b.data(), buf.data())) {
          // T_pen[v_a] by entries (r0, r1) and r2, then T_pen[v_a, v_b] at r0 by r0 and the pair (r1, r2)
          for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double w) {
            const int r2 = rep[c[2]];
            over_pair_orders(rep[c[0]], rep[c[1]], w, [&](int r0, int r1, double h) {
              for (int a = 0; a < A; ++a) pp.Tv[a].add(r0, r1, h * v[a][r2]);
            });
          });
          for_each_penalty_split(e, 3, buf.data(), {1, 2}, [&](const int* c, double w) {
            const int r0 = rep[c[0]];
            over_pair_orders(rep[c[1]], rep[c[2]], w, [&](int r1, int r2, double h) {
              for (int a = 0, ab = 0; a < A; ++a)
                for (int bb = a; bb < A; ++bb, ++ab) pp.Tvv[ab][r0] += h * v[a][r1] * v[bb][r2];
            });
          });
        }
        if (e.derivative(4, 0, nullptr, b.data(), buf.data()))
          for_each_penalty_split(e, 4, buf.data(), {2, 2}, [&](const int* c, double w) {
            const double hw = w * mfill(rep[c[0]], rep[c[1]]);
            over_pair_orders(rep[c[2]], rep[c[3]], hw, [&](int r2, int r3, double h) {
              for (int a = 0, ab = 0; a < A; ++a)
                for (int bb = a; bb < A; ++bb, ++ab) pp.Qvv[ab] += h * v[a][r2] * v[bb][r3];
            });
          });
        if (e.has_criterion_term() && e.criterion_term_derivative(2, 0, nullptr, b.data(), buf.data())) {
          for (int k = 0; k < e.dim(); ++k) {
            const int rk = rep[k];
            const double w = 2.0 * buf[k];
            for (int a = 0, ab = 0; a < A; ++a)
              for (int bb = a; bb < A; ++bb, ++ab) pp.Qvv[ab] += w * v[a][rk] * v[bb][rk];
          }
        }
        for (int j = 0; j < h; ++j) {
          const int a = term.theta_source[j];
          if (a < 0) continue;
          // the phi'' term of P_aa, s_aa, E_aa
          const double f2 = d2[a];
          const int aa = pair(a, a);
          if (e.derivative(0, 1, &j, b.data(), buf.data())) pp.Pab[aa] += f2 * buf[0];
          if (e.derivative(1, 1, &j, b.data(), buf.data()))
            for_each_penalty_entry(e, 1, buf.data(), [&](const int* c, double w) { pp.sab[aa][rep[c[0]]] += f2 * w; });
          if (e.derivative(2, 1, &j, b.data(), buf.data()))
            for_each_penalty_entry(e, 2, buf.data(), [&](const int* c, double w) { pp.Eab[aa].add(rep[c[0]], rep[c[1]], f2 * w); });
          if (e.has_criterion_term() && e.criterion_term_derivative(0, 1, &j, b.data(), buf.data()))
            pp.Pab[aa] += f2 * buf[0];
          for (int k = j; k < h; ++k) {
            const int bh = term.theta_source[k];
            if (bh < 0) continue;
            const int idx[2] = {j, k};
            // (j, k) and, for j != k, (k, j): both orders of the pair of outer coordinates
            const double f = d1[a] * d1[bh];
            const int p = pair(std::min(a, bh), std::max(a, bh));
            // a pair (j, k) with j != k reading the same a counts twice in d2/du_a^2
            const double mult = (j != k && a == bh) ? 2.0 : 1.0;
            if (e.derivative(0, 2, idx, b.data(), buf.data())) pp.Pab[p] += mult * f * buf[0];
            if (e.derivative(1, 2, idx, b.data(), buf.data()))
              for_each_penalty_entry(e, 1, buf.data(), [&](const int* c, double w) { pp.sab[p][rep[c[0]]] += mult * f * w; });
            if (e.derivative(2, 2, idx, b.data(), buf.data()))
              for_each_penalty_entry(e, 2, buf.data(), [&](const int* c, double w) { pp.Eab[p].add(rep[c[0]], rep[c[1]], mult * f * w); });
            if (e.has_criterion_term() && e.criterion_term_derivative(0, 2, idx, b.data(), buf.data()))
              pp.Pab[p] += mult * f * buf[0];
          }
        }
      }
    }
  }

  void derivatives(int level) {
    const int N = n_, A = n_outer(), Kh = K();
    auto t0 = clock::now();
    // H^-1, padded with zeros on held rows and columns, by the route of this point
    ensure_inverse();
    // the full Hessian (a list of entries, both triangles) and gradient of F at x^, held coordinates included
    const row_assembly& as = inner_.last_assembly();
    entry_list Hf;
    vec gf = as.gradient;
    for (std::size_t q = 0; q < as.information.size(); ++q) {
      const int r = model_->information_row[q], c = model_->information_column[q];
      Hf.add(r, c, as.information[q]);
      if (r != c) Hf.add(c, r, as.information[q]);
    }
    const auto& pen = inner_.penalties();
    auto x = [&](int j) { return xhat_[j]; };
    pen.for_each_hessian_entry(x, [&](int r, int c, double v) { Hf.add(r, c, v); });
    pen.add_gradient(x, [&](int j, double v) { gf[j] += v; });
    if (cubic_active_) cubic_omega();
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    penalty_parts pp;
    penalty_first(pp, level);
    counts_.seconds_penalties += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    vec trE(Kh, 0.0);
    for (int a = 0; a < Kh; ++a)
      for (std::size_t k = 0; k < pp.E[a].v.size(); ++k)
        trE[a] += mfill(pp.E[a].c[k], pp.E[a].r[k]) * pp.E[a].v[k];
    // the directions v_a
    std::vector<vec> v(A);
    for (int a = 0; a < A; ++a) {
      if (a < Kh) {
        v[a] = hi_times(pp.s[a]);
        for (double& z : v[a]) z = -z;
      } else {
        const int c = psi_[a - Kh];
        vec col(N, 0.0);
        for (std::size_t k = 0; k < Hf.v.size(); ++k)
          if (Hf.c[k] == c) col[Hf.r[k]] += Hf.v[k];
        v[a] = hi_times(col);
        for (double& z : v[a]) z = -z;
        v[a][c] += 1.0;
      }
      project_off_kinks(v[a]);  // route B: the indices at their kink do not move (nothing without them)
    }
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    // the pass over the units; for the Hessian of V_B the tilted mean mu is one more direction (T[mu], T[v_a, mu])
    t0 = clock::now();
    const int nd = level == 2 ? (near_active_ ? A + 1 : A) : 0;
    dev_matrix Vd("laplace::engine::V", N, level == 2 ? nd : 1);
    if (!hinfo_current_) {
      fill_hinfo([&](int i, int j) { return mfill(i, j); });
      hinfo_current_ = true;
    }
    {
      auto hv = Kokkos::create_mirror_view(Vd);
      for (int a = 0; level == 2 && a < A; ++a)
        for (int i = 0; i < N; ++i) hv(i, a) = v[a][i];
      for (int i = 0; nd > A && i < N; ++i) hv(i, A) = mu_delta_[i];
      Kokkos::deep_copy(Vd, hv);
    }
    row_model_view::dview xd("laplace::engine::xhat", N);
    {
      auto h = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) h(j) = xhat_[j];
      Kokkos::deep_copy(xd, h);
    }
    // the Hessian reads T[v_a] and T[v_a, v_b] on the free coordinates; the terms of a kinked penalty read them all
    const Kokkos::View<const int*, row_model_view::mem> left_out =
        level == 2 && kinked_terms_.empty() ? left_out_ : Kokkos::View<const int*, row_model_view::mem>{};
    std::vector<double> pass;
    assemble_outer_row_model<List>(*model_, level == 2 ? 4 : 3, xd, Hinfo_, Vd, nd, pass, info_, 0, {}, left_out);
    ++counts_.outer_passes[level == 2 ? 1 : 0];
    if (expected() && level == 2) {
      // T[v_a, v_b] of x^_ab is the observed one: an observed order-four pass, of which only those vectors are read
      // ponytail: the observed pass also computes tau, T[v_a] and q, unused here; a pass of T[v_a, v_b] alone if it shows
      std::vector<double> po;
      assemble_outer_row_model<List>(*model_, 4, xd, Hinfo_, Vd, A, po, marginal_determinant_information::observed, 0, {},
                                     left_out);
      ++counts_.outer_passes[1];
      const outer_pass_layout lp{N, A, model_->view.information_size};
      std::copy(po.begin() + lp.third_pair(0), po.begin() + lp.fourth_pair(0), pass.begin() + lp.third_pair(0));
    }
    counts_.outer_accumulator_route_used = model_->view.outer_route_taken;  // the route the last pass took
    counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
    t0 = clock::now();
    const outer_pass_layout lo{N, nd, model_->view.information_size};
    vec tau(pass.begin() + lo.tau(), pass.begin() + lo.tau() + N);
    for (int j = 0; j < N; ++j) tau[j] += pp.tau[j];
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    grad_.assign(A, 0.0);
    for (int a = 0; a < A; ++a) {
      const double tv = dot(tau, v[a]);
      grad_[a] = a < Kh ? pp.P[a] + 0.5 * (trE[a] + tv) : gf[psi_[a - Kh]] + 0.5 * tv;
      if (near_active_) {  // route B: s_a' mu_delta, with s_a = H_full e_c for psi at c
        if (a < Kh) grad_[a] += dot(pp.s[a], mu_delta_);
        else
          for (std::size_t k = 0; k < Hf.v.size(); ++k)
            if (Hf.c[k] == psi_[a - Kh]) grad_[a] += Hf.v[k] * mu_delta_[Hf.r[k]];
      }
    }
    if (cubic_active_) cubic_gradient(pp, Hf, v);
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    if (level == 2) {
      t0 = clock::now();
      penalty_second(pp, v);
      counts_.seconds_penalties += std::chrono::duration<double>(clock::now() - t0).count();
      t0 = clock::now();
      hessian(pass, lo, Hf, tau, pp, v);
      counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    }
  }

  // tr(Hi dH_a Hi dH_b) = -sum_ij (dZ_a)_ij (dH_b)_ij, with dZ_a = -Hi dH_a Hi the derivative of the
  // selected inverse along dH_a (sparse_ldlt::compute_selected_inverse_derivative): dH_a lies on the
  // pattern of H, held rows and columns left out (Hi is zero there). One derivative per outer
  // coordinate, nothing dense. false when an entry of dH_a falls outside the pattern of H.
  bool selected_traces(const std::vector<double>& pass, const outer_pass_layout& lo, const penalty_parts& pp,
                       std::vector<double>& out) {
    const int A = n_outer(), Kh = K();
    const auto& Hm = det_matrix();
    const std::size_t nz = Hm.values.size();
    std::vector<double> dH(static_cast<std::size_t>(A) * nz, 0.0);
    // position of the entry (r, c) of the lower triangle of the determinant's matrix, -1 outside the pattern
    auto at = [&](int r, int c) -> long {
      if (r < c) std::swap(r, c);
      const int* first = Hm.row_idx.data() + Hm.col_ptr[c];
      const int* last = Hm.row_idx.data() + Hm.col_ptr[c + 1];
      const int* p = std::lower_bound(first, last, r);
      return p != last && *p == r ? static_cast<long>(p - Hm.row_idx.data()) : -1;
    };
    for (int a = 0; a < A; ++a) {
      double* d = dH.data() + static_cast<std::size_t>(a) * nz;
      auto add = [&](int r, int c, double x) {
        if (x == 0.0 || outside_det_[r] || outside_det_[c]) return true;
        const long p = at(r, c);
        if (p < 0) return false;
        d[p] += x;
        return true;
      };
      // T[v_a] on the information layout (one entry per pair); T_pen[v_a] and E_a list both triangles
      const double* T = pass.data() + lo.third_direction(a);
      for (int q = 0; q < model_->view.information_size; ++q)
        if (!add(model_->information_row[q], model_->information_column[q], T[q])) return false;
      const auto& tv = pp.Tv[a];
      for (std::size_t k = 0; k < tv.v.size(); ++k)
        if (tv.r[k] >= tv.c[k] && !add(tv.r[k], tv.c[k], tv.v[k])) return false;
      if (a < Kh) {
        const auto& E = pp.E[a];
        for (std::size_t k = 0; k < E.v.size(); ++k)
          if (E.r[k] >= E.c[k] && !add(E.r[k], E.c[k], E.v[k])) return false;
      }
    }
    out.assign(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    for (int a = 0, ab = 0; a < A; ++a) {
      if (!det().compute_selected_inverse_derivative(dH.data() + static_cast<std::size_t>(a) * nz)) return false;
      for (int b = a; b < A; ++b, ++ab)
        out[ab] = -det().selected_inverse_derivative_dot(dH.data() + static_cast<std::size_t>(b) * nz);
    }
    return true;
  }

  // Route B: what the Hessian of V_B adds to the default formula once S2 replaces Hi in <dH_ab, .> (the pass,
  // tr(E_ab .), tau^(a), Q_pen) and P Hi replaces Hi in x^_ab. In the free coordinates, with d = x - x^ under the
  // tilted law (mean mu, covariance C = Hi + Z_N Amat Z_N', cumulants K_r = B^(x)r kappa_r(y) for r >= 3),
  //   d2V_B/du_a du_b = E[dQ_ab] - Cov(dQ_a, dQ_b)
  //     = P_ab + lam_ab' mu + <dH_ab, S2> / 2 - l_a' C l_b - (K3[l_a, dH_b] + K3[l_b, dH_a]) / 2
  //       - K4[dH_a, dH_b] / 4 - tr(dH_a C dH_b C) / 2,
  // l_a = s_a + dH_a mu, lam_ab = s_ab - T[v_a, v_b], s_a, s_ab, P_ab those of the free coordinates (for psi at c:
  // s_a = H[., c], s_ab = E_b[., c] or T[., c, d]). The default formula holds F2_ab = P_ab - v_a' H v_b and the
  // trace with Hi, so the addition is v_a' H v_b + lam_ab' mu - l_a' C l_b - the K3 and K4 terms - the low-rank
  // part of the trace, tr(dH_a C dH_b C) - tr(dH_a Hi dH_b Hi) = 2 tr(dH_a Z Amat Z' dH_b Hi) + tr((Z' dH_a Z) Amat
  // (Z' dH_b Z) Amat). out: one number per pair a <= b.
  void vb_hessian_terms(const std::vector<double>& pass, const outer_pass_layout& lo, const entry_list& Hf,
                        const penalty_parts& pp, const std::vector<vec>& v, std::vector<double>& out) {
    const int N = n_, A = n_outer(), Kh = K(), k = static_cast<int>(near_.size()), nd = lo.n_directions;
    if (kink_order_ < 4)
      throw std::logic_error("laplace_marginal_criterion: the Hessian of V_B without the cumulants to order 4");
    make_bcol();
    const vec& mu = mu_delta_;
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto lp = [&](int a, int b) { return a * nd - a * (a - 1) / 2 + (b - a); };
    // dH_a x = E_a x + T[v_a] x (the likelihood's on the information layout, the penalties')
    auto hdot = [&](int a, const vec& x) {
      vec o = pp.Tv[a].times(x, N);
      if (a < Kh) {
        const vec e = pp.E[a].times(x, N);
        for (int i = 0; i < N; ++i) o[i] += e[i];
      }
      const double* T = pass.data() + lo.third_direction(a);
      for (int q = 0; q < model_->view.information_size; ++q) {
        const int r = model_->information_row[q], c = model_->information_column[q];
        o[r] += T[q] * x[c];
        if (r != c) o[c] += T[q] * x[r];
      }
      return o;
    };
    // T[mu] (both triangles): the likelihood's from direction A of the pass, the penalties' on the host
    entry_list tm;
    {
      const double* T = pass.data() + lo.third_direction(A);
      for (int q = 0; q < model_->view.information_size; ++q) {
        if (T[q] == 0.0) continue;
        const int r = model_->information_row[q], c = model_->information_column[q];
        tm.add(r, c, T[q]);
        if (r != c) tm.add(c, r, T[q]);
      }
      const auto& pen = inner_.penalties();
      std::vector<double> b, buf;
      auto x = [&](int j) { return xhat_[j]; };
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        auto& e = pen.evaluator(t);
        buf.resize(std::max(e.tensor_size(3), 1));
        for (const auto& rep : pen.terms()[t].replicates) {
          pen.gather(x, t, rep, b);
          if (e.derivative(3, 0, nullptr, b.data(), buf.data()))
            for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double w) {
              const double m2 = mu[rep[c[2]]];
              over_pair_orders(rep[c[0]], rep[c[1]], w, [&](int r0, int r1, double h) { tm.add(r0, r1, h * m2); });
            });
        }
      }
    }
    std::vector<vec> vf(A), Hvf(A), tmvf(A), sf(A), ell(A), cell(A);
    std::vector<std::vector<double>> bl(A, std::vector<double>(k)), bhb(A, std::vector<double>(k * k)),
        zhz(A, std::vector<double>(k * k));
    std::vector<std::vector<vec>> uz(A, std::vector<vec>(k)), yz(A, std::vector<vec>(k));
    for (int a = 0; a < A; ++a) {
      vf[a] = v[a];
      for (int i = 0; i < N; ++i)
        if (held_[i]) vf[a][i] = 0.0;
      Hvf[a] = Hf.times(vf[a], N);
      tmvf[a] = tm.times(vf[a], N);
      if (a < Kh) sf[a] = pp.s[a];
      else {
        const int c = psi_[a - Kh];
        sf[a].assign(N, 0.0);
        for (std::size_t q = 0; q < Hf.v.size(); ++q)
          if (Hf.c[q] == c) sf[a][Hf.r[q]] += Hf.v[q];
      }
      // l_a = s_a + dH_a mu: T[v_a, mu] from the pass, the penalties' T[v_a] mu, E_a mu
      ell[a] = sf[a];
      const double* tvm = pass.data() + lo.third_pair(lp(a, A));
      const vec pm = pp.Tv[a].times(mu, N);
      for (int i = 0; i < N; ++i) ell[a][i] += tvm[i] + pm[i];
      if (a < Kh) {
        const vec em = pp.E[a].times(mu, N);
        for (int i = 0; i < N; ++i) ell[a][i] += em[i];
      }
      cell[a] = c_times(ell[a]);
      for (int c = 0; c < k; ++c) {
        bl[a][c] = dot(bcol_[c], ell[a]);
        const vec hb = hdot(a, bcol_[c]);
        for (int d = 0; d < k; ++d) bhb[a][d + k * c] = dot(bcol_[d], hb);
        uz[a][c] = hdot(a, zcol_[c]);
        yz[a][c] = hi_times(uz[a][c]);
        for (int d = 0; d < k; ++d) zhz[a][d + k * c] = dot(zcol_[d], uz[a][c]);
      }
    }
    // T[mu]_cd for psi pairs, (E_a mu)_d for (hyperparameter, psi)
    auto tm_entry = [&](int r, int c) {
      double z = 0.0;
      for (std::size_t q = 0; q < tm.v.size(); ++q)
        if (tm.r[q] == r && tm.c[q] == c) z += tm.v[q];
      return z;
    };
    std::vector<vec> emu(Kh);
    for (int a = 0; a < Kh; ++a) emu[a] = pp.E[a].times(mu, N);
    auto kpair = [&](int a, int b) { return a * Kh - a * (a - 1) / 2 + (b - a); };
    auto k3 = [&](int a, int b, int c) { return kap3_[(a * k + b) * k + c]; };
    auto k4 = [&](int a, int b, int c, int d) { return kap4_[((a * k + b) * k + c) * k + d]; };
    // Expectation Propagation: the near law is q = N(mu_b, V) (kappa_r = 0 for r >= 3), and its response to the
    // natural parameters adds the motion of the sites (ep_site_term)
    const bool ep = ep_on() && k > 0;
    std::vector<vec> dmu_s, dV_s, cdir(A);
    const double* Vq = ep ? ep_w_.data() + k * k : nullptr;
    const double* muq = ep ? ep_w_.data() + 4 * k * k : nullptr;
    if (ep) {
      // the direction of u_a in the natural parameters of the near law: p_a(b) = E[dQ_a | b] = bl_a' (b - mu_b) +
      // (b - mu_b)' bhb_a (b - mu_b) / 2 + const, i.e. the tilt exp(-(c_a' b + b' M_a b / 2)) with c_a = bl_a -
      // bhb_a mu_b, M_a = bhb_a (the common sign cancels in the bilinear term)
      vec r(math::gaussian_laplace_ep_response_scratch_size(k));
      if (!math::gaussian_laplace_ep_response_scratch(k, ep_lam_.data(), ep_w_.data(), r.data()))
        throw std::runtime_error("laplace_marginal_criterion: the response of Expectation Propagation is singular");
      dmu_s.assign(A, vec(k)), dV_s.assign(A, vec(static_cast<std::size_t>(k) * k));
      vec Mmu(k), x(k), VM(static_cast<std::size_t>(k) * k);
      for (int a = 0; a < A; ++a) {
        cdir[a] = bl[a];
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) cdir[a][c] -= bhb[a][c + k * d] * muq[d];
        math::gaussian_laplace_ep_tangent(k, ep_w_.data(), r.data(), cdir[a].data(), bhb[a].data(), dmu_s[a].data(),
                                          dV_s[a].data());
        // minus the part with the sites held: V (c + M mu), V M V (bhb symmetric, row-major = column-major)
        for (int c = 0; c < k; ++c) {
          double z = cdir[a][c];
          for (int d = 0; d < k; ++d) z += bhb[a][c * k + d] * muq[d];
          x[c] = z;
        }
        for (int c = 0; c < k; ++c) {
          double z = 0.0;
          for (int d = 0; d < k; ++d) z += Vq[c * k + d] * x[d];
          dmu_s[a][c] -= z;
        }
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) {
            double z = 0.0;
            for (int e = 0; e < k; ++e) z += bhb[a][c * k + e] * Vq[e * k + d];
            VM[c * k + d] = z;
          }
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) {
            double z = 0.0;
            for (int e = 0; e < k; ++e) z += Vq[c * k + e] * VM[e * k + d];
            dV_s[a][c * k + d] -= z;
          }
      }
      // kept for the Hessian of the cubic correction on this route (cubic_hessian_ep)
      ep_cdir_ = cdir, ep_bhb_ = bhb, ep_dmu_s_ = dmu_s, ep_dV_s_ = dV_s;
    }
    // the sites' part of D2 log Z_EP along the directions of u_a and u_b: c_a' dmu_s + <M_a, dV_s + dmu_s mu' + mu
    // dmu_s'> / 2, with (dmu_s, dV_s) that of u_b
    auto ep_site_term = [&](int a, int b) {
      double z = 0.0;
      for (int c = 0; c < k; ++c) {
        z += cdir[a][c] * dmu_s[b][c];
        for (int d = 0; d < k; ++d)
          z += 0.5 * bhb[a][c * k + d] * (dV_s[b][c * k + d] + dmu_s[b][c] * muq[d] + muq[c] * dmu_s[b][d]);
      }
      return z;
    };
    out.assign(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    for (int a = 0, ab = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        // lam_ab' mu = s_ab' mu - T[v_a, v_b, mu] over the free coordinates
        double lm = -dot(vf[a], tmvf[b]);
        if (a < Kh && b < Kh) lm += dot(pp.sab[kpair(a, b)], mu);
        else if (a < Kh) lm += emu[a][psi_[b - Kh]];
        else lm += tm_entry(psi_[a - Kh], psi_[b - Kh]);
        double k3ab = 0.0, k4ab = 0.0, tr3 = 0.0, tr2 = 0.0;
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) {
            tr2 += amat_[c + k * d] * dot(uz[b][d], yz[a][c]);
            for (int e = 0; e < k; ++e) {
              if (!ep) k3ab += k3(c, d, e) * (bl[a][c] * bhb[b][d + k * e] + bl[b][c] * bhb[a][d + k * e]);
              for (int f = 0; f < k; ++f) {
                if (!ep) k4ab += k4(c, d, e, f) * bhb[a][c + k * d] * bhb[b][e + k * f];
                tr3 += zhz[a][c + k * d] * amat_[d + k * e] * zhz[b][e + k * f] * amat_[f + k * c];
              }
            }
          }
        out[ab] = dot(vf[a], Hvf[b]) + lm - dot(ell[a], cell[b]) - 0.5 * k3ab - 0.25 * k4ab - 0.5 * (2.0 * tr2 + tr3);
        if (ep) out[ab] -= ep_site_term(a, b);
      }
  }

  // The part of the Hessian of C3 on the route of Expectation Propagation that the Gaussian run of the cubic
  // Hessian (sites held) does not carry. C3^EP = Psi(u, s), s = (mu_b, V_b) EP's moments, Psi = (T[mu^3] +
  // 3 T[mu, C]) / 6 with mu = mu_d, C affine in s (mu moves by y = B dmu_b, C by X = B dV_b B'). With G_a(u, s) the
  // gradient with the sites held,
  //   G_a = Q[v_a, E3] / 6 + dT_pen,a[E3] / 6 - T[v_a^f, S2] / 2 - l_a' C tau / 2 - tr(dH_a C T[mu] C) / 2,
  // E3 = 3 sym(mu (x) S2) - 2 mu^3, l_a = s_a + dH_a mu, tau = T[., S2], ds_a = (dmu_s, dV_s) the sites' part of
  // EP's tangent along u_a, s^G_a = (V r_a, V M_a V) its part with the sites held (r_a = c_a + M_a mu_b), and the
  // sites' part of the tilt along u_a u_b carried by the folded sigma and Omega (that run holds the cross terms
  // d_s G twice, through the fold and through the held-sites response, hence their minus sign below),
  //   H_ab - (Gaussian run)_ab = -d_s G_a[ds_b] - d_s G_b[ds_a] + Psi_ss[ds_a, ds_b]
  //                              + g . (D2 s[a, b] - D2 s^G[a, b] - d_s s^G_a[ds_b] - d_s s^G_b[ds_a])
  //                              + g . (c^cov, M^cov),
  // the last term the tilt of -Cov(dQ_a, dQ_b | b) (M^cov = B' (dH_a P dH_b + dH_b P dH_a) B, c^cov = B' (dH_a P l_b
  // + dH_b P l_a) - M^cov mu_b, P = H^-1 - B Sigma B'), which the fold, built from E[dQ_ab | b], does not hold;
  // g = (B' tau / 2, B' T[mu] B / 2) the gradient of Psi in s, D2 s the second tangent of EP, D2 s^G[a, b] =
  // (V (M_a dmu^G_b + M_b dmu^G_a), V M_a dV^G_b + V M_b dV^G_a), d_s s^G_a[(m, W)] = (W r_a + V M_a m, W M_a V +
  // V M_a W), Psi_ss[(m1, W1), (m2, W2)] = m1' B' T[mu] B m2 + (T[B m1, B W2 B'] + T[B m2, B W1 B']) / 2, and along
  // (y, X), dS2 = X + y mu' + mu y', dE3 = 3 sym(y (x) S2) + 3 sym(mu (x) X):
  //   d_s G_a = Q[v_a, S2, y] / 2 + Q[v_a, mu, X] / 2 + dT_pen,a[dE3] / 6 - T[v_a^f, X] / 2 - T[v_a^f, mu, y]
  //             - y' dH_a C tau / 2 - l_a' X tau / 2 - l_a' C (T[., X] + 2 T[., mu, y]) / 2
  //             - tr(dH_a X T[mu] C) - tr(dH_a C T[y] C) / 2.
  // Passes: one of order 4 with S2 and the directions [v, y_s, mu] (Q[S2, v_a, y_b], T[y_b], T[y_b, mu]), and one of
  // order 4 per b with X_b and the directions [v, mu] (T[., X_b], Q[X_b, v_a, mu]). out: one number per pair a <= b.
  void cubic_hessian_ep(const penalty_parts& pp, const std::vector<vec>& v, std::vector<double>& out) {
    const int N = n_, A = n_outer(), Kh = K(), k = static_cast<int>(near_.size());
    auto dot = [&](const vec& a, const vec& b) {
      double z = 0.0;
      for (int i = 0; i < N; ++i) z += a[i] * b[i];
      return z;
    };
    auto t0 = clock::now();
    const double* Vq = ep_w_.data() + k * k;
    const double* muq = ep_w_.data() + 4 * k * k;
    const vec& mu = mu_delta_;
    // g = (g_mu, g_V), C T[mu] B, C tau
    std::vector<vec> tmub(k), ctmb(k);
    vec gmu(k), gV(static_cast<std::size_t>(k) * k);
    for (int c = 0; c < k; ++c) tmub[c] = tmu_.times(bcol_[c], N), ctmb[c] = c_times(tmub[c]), gmu[c] = 0.5 * dot(bcol_[c], ctau_);
    for (int c = 0; c < k; ++c)
      for (int d = 0; d < k; ++d) gV[c * k + d] = 0.5 * dot(bcol_[c], tmub[d]);
    const vec Ct = c_times(ctau_);
    vec Bt(k);
    for (int c = 0; c < k; ++c) Bt[c] = 2.0 * gmu[c];
    // small k x k products (row-major; M_a, V and the dV symmetric)
    auto mm = [&](const double* X, const double* Y) {
      vec Z(static_cast<std::size_t>(k) * k, 0.0);
      for (int i = 0; i < k; ++i)
        for (int l = 0; l < k; ++l) {
          const double x = X[i * k + l];
          for (int j = 0; j < k; ++j) Z[i * k + j] += x * Y[l * k + j];
        }
      return Z;
    };
    auto mv = [&](const double* X, const double* y) {
      vec z(k, 0.0);
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) z[i] += X[i * k + j] * y[j];
      return z;
    };
    auto gdot = [&](const vec& m, const vec& W) {
      double z = 0.0;
      for (int i = 0; i < k; ++i) z += gmu[i] * m[i];
      for (std::size_t q = 0; q < W.size(); ++q) z += gV[q] * W[q];
      return z;
    };
    // per a: r_a, the held response (dmu^G, dV^G), the totals, V M_a, the sites' y_s = B dmu_s and the columns
    // BX_a,c = sum_d dV_s,cd B_d (X_a = sum_c B_c BX_a,c')
    std::vector<vec> ra(A), dmuG(A), dVG(A), dmuT(A), dVT(A), VM(A), ys(A, vec(N, 0.0));
    std::vector<std::vector<vec>> BX(A, std::vector<vec>(k, vec(N, 0.0)));
    for (int a = 0; a < A; ++a) {
      const double* M = ep_bhb_[a].data();
      ra[a] = mv(M, muq);
      for (int c = 0; c < k; ++c) ra[a][c] += ep_cdir_[a][c];
      dmuG[a] = mv(Vq, ra[a].data());
      VM[a] = mm(Vq, M);
      dVG[a] = mm(VM[a].data(), Vq);
      dmuT[a] = dmuG[a], dVT[a] = dVG[a];
      for (int c = 0; c < k; ++c) dmuT[a][c] += ep_dmu_s_[a][c];
      for (std::size_t q = 0; q < dVT[a].size(); ++q) dVT[a][q] += ep_dV_s_[a][q];
      for (int c = 0; c < k; ++c)
        for (int i = 0; i < N; ++i) {
          ys[a][i] += bcol_[c][i] * ep_dmu_s_[a][c];
          for (int d = 0; d < k; ++d) BX[a][c][i] += ep_dV_s_[a][c * k + d] * bcol_[d][i];
        }
    }
    auto xent = [&](int a, int r, int s) {
      double z = 0.0;
      for (int c = 0; c < k; ++c) z += bcol_[c][r] * BX[a][c][s];
      return z;
    };
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    row_model_view::dview xd("laplace::engine::xhat", N);
    {
      auto h = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) h(j) = xhat_[j];
      Kokkos::deep_copy(xd, h);
    }
    const auto& pen = inner_.penalties();
    std::vector<double> gb, buf;
    auto x = [&](int j) { return xhat_[j]; };
    // pass 1: S2, directions [v, y_s, mu]
    const int D1 = 2 * A + 1;
    auto pair1 = [&](int i, int j) {
      if (i > j) std::swap(i, j);
      return i * D1 - i * (i - 1) / 2 + (j - i);
    };
    std::vector<vec> qs(A, vec(A, 0.0)), tmy(A);  // Q[S2, v_a, y_b], T[y_b, mu, .]
    std::vector<entry_list> ty(A);                 // T[y_b], both triangles
    {
      fill_hinfo([&](int i, int j) { return mhat(i, j); });
      hinfo_current_ = false;
      t0 = clock::now();
      dev_matrix Vd("laplace::engine::V_cubic_ep", N, D1);
      auto hv = Kokkos::create_mirror_view(Vd);
      for (int i = 0; i < N; ++i) {
        for (int a = 0; a < A; ++a) hv(i, a) = v[a][i], hv(i, A + a) = ys[a][i];
        hv(i, 2 * A) = mu[i];
      }
      Kokkos::deep_copy(Vd, hv);
      std::vector<double> p1;
      assemble_outer_row_model<List>(*model_, 4, xd, Hinfo_, Vd, D1, p1);
      ++counts_.outer_passes[1];
      counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
      t0 = clock::now();
      const outer_pass_layout l1{N, D1, model_->view.information_size};
      for (int b = 0; b < A; ++b) {
        for (int a = 0; a < A; ++a) qs[a][b] = p1[l1.fourth_pair(pair1(a, A + b))];
        const double* tp = p1.data() + l1.third_pair(pair1(A + b, 2 * A));
        tmy[b].assign(tp, tp + N);
        const double* T = p1.data() + l1.third_direction(A + b);
        for (int q = 0; q < model_->view.information_size; ++q) {
          if (T[q] == 0.0) continue;
          const int r = model_->information_row[q], c = model_->information_column[q];
          ty[b].add(r, c, T[q]);
          if (r != c) ty[b].add(c, r, T[q]);
        }
      }
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        auto& e = pen.evaluator(t);
        buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), 1}));
        for (const auto& rep : pen.terms()[t].replicates) {
          pen.gather(x, t, rep, gb);
          if (e.derivative(3, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double val) {
              const int r2 = rep[c[2]];
              over_pair_orders(rep[c[0]], rep[c[1]], val, [&](int r0, int r1, double h) {
                for (int b = 0; b < A; ++b) {
                  ty[b].add(r0, r1, h * ys[b][r2]);
                  tmy[b][r2] += h * ys[b][r0] * mu[r1];
                }
              });
            });
          if (e.derivative(4, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 4, buf.data(), {2, 2}, [&](const int* c, double val) {
              const double s2v = val * mhat(rep[c[0]], rep[c[1]]);
              over_pair_orders(rep[c[2]], rep[c[3]], s2v, [&](int r2, int r3, double h) {
                for (int a = 0; a < A; ++a)
                  for (int b = 0; b < A; ++b) qs[a][b] += h * v[a][r2] * ys[b][r3];
              });
            });
        }
      }
      counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    }
    // passes 2_b: X_b, directions [v, mu]
    const int D2 = A + 1;
    auto pair2 = [&](int i, int j) {
      if (i > j) std::swap(i, j);
      return i * D2 - i * (i - 1) / 2 + (j - i);
    };
    std::vector<vec> qx(A, vec(A, 0.0)), tx(A);  // Q[X_b, v_a, mu], T[., X_b]
    {
      dev_matrix Vd("laplace::engine::V_cubic_ep_x", N, D2);
      auto hv = Kokkos::create_mirror_view(Vd);
      for (int i = 0; i < N; ++i) {
        for (int a = 0; a < A; ++a) hv(i, a) = v[a][i];
        hv(i, A) = mu[i];
      }
      Kokkos::deep_copy(Vd, hv);
      const outer_pass_layout l2{N, D2, model_->view.information_size};
      for (int b = 0; b < A; ++b) {
        fill_hinfo([&](int i, int j) { return xent(b, i, j); });
        hinfo_current_ = false;
        t0 = clock::now();
        std::vector<double> p2;
        assemble_outer_row_model<List>(*model_, 4, xd, Hinfo_, Vd, D2, p2);
        ++counts_.outer_passes[1];
        counts_.seconds_passes += std::chrono::duration<double>(clock::now() - t0).count();
        t0 = clock::now();
        tx[b].assign(p2.begin() + l2.tau(), p2.begin() + l2.tau() + N);
        for (int a = 0; a < A; ++a) qx[a][b] = p2[l2.fourth_pair(pair2(a, A))];
        counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
      }
      t0 = clock::now();
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        auto& e = pen.evaluator(t);
        buf.resize(std::max({e.tensor_size(4), e.tensor_size(3), 1}));
        for (const auto& rep : pen.terms()[t].replicates) {
          pen.gather(x, t, rep, gb);
          if (e.derivative(3, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 3, buf.data(), {2, 1}, [&](const int* c, double val) {
              const int r2 = rep[c[2]];
              over_pair_orders(rep[c[0]], rep[c[1]], val, [&](int r0, int r1, double h) {
                for (int b = 0; b < A; ++b) tx[b][r2] += h * xent(b, r0, r1);
              });
            });
          if (e.derivative(4, 0, nullptr, gb.data(), buf.data()))
            for_each_penalty_split(e, 4, buf.data(), {2, 1, 1}, [&](const int* c, double val) {
              const int r2 = rep[c[2]], r3 = rep[c[3]];
              over_pair_orders(rep[c[0]], rep[c[1]], val, [&](int r0, int r1, double h) {
                for (int b = 0; b < A; ++b) {
                  const double xv = h * xent(b, r0, r1) * mu[r3];
                  for (int a = 0; a < A; ++a) qx[a][b] += xv * v[a][r2];
                }
              });
            });
        }
      }
      counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    }
    t0 = clock::now();
    // dT_pen,a[dE3_b] / 6 = d1_a (T_pen^(a)[y_b, S2] + T_pen^(a)[mu, X_b]) / 2, a < Kh
    std::vector<vec> dtp(Kh, vec(A, 0.0));
    if (Kh > 0) {
      optimizers::optimizer_vector uv("u", A);
      for (int a = 0; a < A; ++a) uv(a) = u_last_[a];
      vec d1, d2;
      chain(uv, d1, d2);
      for (int t = 0; t < static_cast<int>(pen.terms().size()); ++t) {
        const auto& term = pen.terms()[t];
        auto& e = pen.evaluator(t);
        buf.resize(std::max(e.tensor_size(3), 1));
        for (const auto& rep : term.replicates) {
          pen.gather(x, t, rep, gb);
          for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
            const int a = term.theta_source[j];
            if (a < 0) continue;
            if (e.derivative(3, 1, &j, gb.data(), buf.data()))
              for_each_penalty_split(e, 3, buf.data(), {1, 2}, [&](const int* c, double w) {
                const int r0 = rep[c[0]];
                const double s2 = mhat(rep[c[1]], rep[c[2]]);
                for (int b = 0; b < A; ++b) dtp[a][b] += 0.5 * d1[a] * w * ys[b][r0] * s2;
                over_pair_orders(rep[c[1]], rep[c[2]], w, [&](int r1, int r2, double h) {
                  for (int b = 0; b < A; ++b) dtp[a][b] += 0.5 * d1[a] * h * mu[r0] * xent(b, r1, r2);
                });
              });
          }
        }
      }
    }
    // d_s G_a[ds_b], all a, b
    std::vector<vec> dG(A, vec(A, 0.0));
    for (int a = 0; a < A; ++a) {
      vec vaf = v[a];
      if (a >= Kh) vaf[psi_[a - Kh]] -= 1.0;
      const vec hct = chp_.hd[a].times(Ct, N);
      // Z_cd = (dH_a B_c)' C T[mu] B_d
      vec Z(static_cast<std::size_t>(k) * k);
      for (int c = 0; c < k; ++c) {
        const vec hb = chp_.hd[a].times(bcol_[c], N);
        for (int d = 0; d < k; ++d) Z[c * k + d] = dot(hb, ctmb[d]);
      }
      const ctc_product P = make_ctc(chp_.hd[a]);  // C dH_a C
      if (selected_ && !P.dense) w_stale_ = true;
      for (int b = 0; b < A; ++b) {
        const vec& dV = ep_dV_s_[b];
        double g = 0.5 * qs[a][b] + 0.5 * qx[a][b] - 0.5 * dot(vaf, tx[b]) - dot(vaf, tmy[b]) - 0.5 * dot(ys[b], hct) -
                   0.5 * dot(chp_.cl[a], tx[b]) - dot(chp_.cl[a], tmy[b]);
        if (a < Kh) g += dtp[a][b];
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) g -= dV[c * k + d] * (0.5 * chp_.bl[a][c] * Bt[d] + Z[c * k + d]);
        double tr = 0.0;
        for (std::size_t q = 0; q < ty[b].v.size(); ++q) tr += ty[b].v[q] * ctc_entry(P, ty[b].r[q], ty[b].c[q]);
        dG[a][b] = g - 0.5 * tr;
      }
    }
    // the conditional covariance's tilt: the natural parameters' second derivative along u_a u_b is the tilt of
    // E[dQ_ab | b] - Cov(dQ_a, dQ_b | b); sigma and Omega carry the first, and the second adds, through the sites,
    // g_c' c_ab + <g_M, M_ab> with M_ab = B' (dH_a P dH_b + dH_b P dH_a) B, c_ab = B' (dH_a P l_b + dH_b P l_a) -
    // M_ab mu_b, P = Hi - B Sigma B' the covariance of d given the near functionals
    t0 = clock::now();
    auto p_times = [&](const vec& w) {
      vec o = hi_times(w);
      vec bw(k), sb(k, 0.0);
      for (int c = 0; c < k; ++c) bw[c] = dot(bcol_[c], w);
      for (int c = 0; c < k; ++c)
        for (int d = 0; d < k; ++d) sb[c] += sig_[c + k * d] * bw[d];
      for (int c = 0; c < k; ++c)
        for (int i = 0; i < N; ++i) o[i] -= bcol_[c][i] * sb[c];
      return o;
    };
    std::vector<std::vector<vec>> hdb(A, std::vector<vec>(k)), phdb(A, std::vector<vec>(k));
    std::vector<vec> pl(A);
    for (int a = 0; a < A; ++a) {
      pl[a] = p_times(chp_.l[a]);
      for (int c = 0; c < k; ++c) hdb[a][c] = chp_.hd[a].times(bcol_[c], N), phdb[a][c] = p_times(hdb[a][c]);
    }
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
    // the EP side, pair by pair
    vec rr(math::gaussian_laplace_ep_response_scratch_size(k));
    if (!math::gaussian_laplace_ep_response_scratch(k, ep_lam_.data(), ep_w_.data(), rr.data()))
      throw std::runtime_error("laplace_marginal_criterion: the response of Expectation Propagation is singular");
    vec d2mu(k), d2V(static_cast<std::size_t>(k) * k);
    out.assign(static_cast<std::size_t>(A) * (A + 1) / 2, 0.0);
    for (int a = 0, ab = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        math::gaussian_laplace_ep_second_tangent(k, ep_lam_.data(), ep_w_.data(), rr.data(), ep_cdir_[a].data(),
                                                 ep_bhb_[a].data(), ep_cdir_[b].data(), ep_bhb_[b].data(), d2mu.data(),
                                                 d2V.data());
        // less D2 s^G[a, b] + d_s s^G_a[ds_b] + d_s s^G_b[ds_a] = (V M_a dmu_b + V M_b dmu_a + dV_s,b r_a + dV_s,a r_b,
        // V M_a dV_b + V M_b dV_a + dV_s,b M_a V + dV_s,a M_b V), the dmu and dV totals
        const vec m1 = mv(VM[a].data(), dmuT[b].data()), m2 = mv(VM[b].data(), dmuT[a].data());
        const vec m3 = mv(ep_dV_s_[b].data(), ra[a].data()), m4 = mv(ep_dV_s_[a].data(), ra[b].data());
        const vec w1 = mm(VM[a].data(), dVT[b].data()), w2 = mm(VM[b].data(), dVT[a].data());
        // dV_s,b M_a V = (V M_a dV_s,b)': <g_V, .> reads a matrix and its transpose alike (g_V symmetric)
        const vec w3 = mm(VM[a].data(), ep_dV_s_[b].data()), w4 = mm(VM[b].data(), ep_dV_s_[a].data());
        for (int c = 0; c < k; ++c) d2mu[c] -= m1[c] + m2[c] + m3[c] + m4[c];
        for (std::size_t q = 0; q < d2V.size(); ++q) d2V[q] -= w1[q] + w2[q] + w3[q] + w4[q];
        double pss = 0.0;  // Psi_ss[ds_a, ds_b]
        for (int c = 0; c < k; ++c)
          for (int d = 0; d < k; ++d) pss += 2.0 * ep_dmu_s_[a][c] * gV[c * k + d] * ep_dmu_s_[b][d];
        pss += 0.5 * (dot(ys[a], tx[b]) + dot(ys[b], tx[a]));
        double cov = 0.0;
        {
          vec Mc(static_cast<std::size_t>(k) * k), cc(k);
          for (int c = 0; c < k; ++c) {
            cc[c] = dot(hdb[a][c], pl[b]) + dot(hdb[b][c], pl[a]);
            for (int d = 0; d < k; ++d) Mc[c * k + d] = dot(hdb[a][c], phdb[b][d]) + dot(hdb[b][c], phdb[a][d]);
          }
          for (int c = 0; c < k; ++c)
            for (int d = 0; d < k; ++d) cc[c] -= Mc[c * k + d] * muq[d];
          for (int c = 0; c < k; ++c) {
            cov += ep_gc_[c] * cc[c];
            for (int d = 0; d < k; ++d) cov += ep_gM_[c * k + d] * Mc[c * k + d];
          }
        }
        out[ab] = pss + gdot(d2mu, d2V) + cov - dG[a][b] - dG[b][a];
      }
    counts_.seconds_algebra += std::chrono::duration<double>(clock::now() - t0).count();
  }

  void hessian(const std::vector<double>& pass, const outer_pass_layout& lo, const entry_list& Hf, const vec& tau,
               const penalty_parts& pp, const std::vector<vec>& v) {
    const int N = n_, A = n_outer(), Kh = K();
    auto kpair = [&](int a, int b) { return a * Kh - a * (a - 1) / 2 + (b - a); };  // a <= b < Kh
    // tr(mfill E_ab) before selected_traces() or cubic_hessian_passes() replace det()'s selected inverse derivative
    vec trEab_all(static_cast<std::size_t>(Kh) * (Kh + 1) / 2, 0.0);
    for (int kp = 0; kp < static_cast<int>(trEab_all.size()); ++kp) {
      const auto& E = pp.Eab[kp];
      double s = 0.0;
      for (std::size_t q = 0; q < E.v.size(); ++q) s += mfill(E.c[q], E.r[q]) * E.v[q];
      trEab_all[kp] = s;
    }
    std::vector<double> trxx_all;
    const auto tt = clock::now();
    if (selected_ && selected_traces(pass, lo, pp, trxx_all)) {
      if (cubic_active_ && !wctc_.dense) w_stale_ = true;
    } else {
    // dH_a = E_a + T[v_a] in compressed columns (both triangles), for X_a = Hi dH_a and its traces on the device
    // ponytail: A dense N x N products (A N^2 memory, N nnz(dH) time): the dense route, and the
    // selected route's fallback when an entry of dH_a falls outside the pattern of H.
    std::vector<int> cp(static_cast<std::size_t>(A) * (N + 1), 0), rows;
    std::vector<double> vals;
    {
      std::vector<std::vector<std::pair<int, double>>> col(N);
      for (int a = 0; a < A; ++a) {
        for (auto& c : col) c.clear();
        const double* T = pass.data() + lo.third_direction(a);
        for (int q = 0; q < model_->view.information_size; ++q) {
          if (T[q] == 0.0) continue;
          const int r = model_->information_row[q], c = model_->information_column[q];
          col[c].push_back({r, T[q]});
          if (r != c) col[r].push_back({c, T[q]});
        }
        const auto& tv = pp.Tv[a];
        for (std::size_t k = 0; k < tv.v.size(); ++k) col[tv.c[k]].push_back({tv.r[k], tv.v[k]});
        if (a < Kh) {
          const auto& E = pp.E[a];
          for (std::size_t k = 0; k < E.v.size(); ++k) col[E.c[k]].push_back({E.r[k], E.v[k]});
        }
        int* cpa = cp.data() + static_cast<std::size_t>(a) * (N + 1);
        cpa[0] = static_cast<int>(rows.size());
        for (int j = 0; j < N; ++j) {
          for (const auto& e : col[j]) rows.push_back(e.first), vals.push_back(e.second);
          cpa[j + 1] = static_cast<int>(rows.size());
        }
      }
    }
    if (!have_hi_) {
      const auto ti = clock::now();
      dense_inverse();
      counts_.seconds_inverse += std::chrono::duration<double>(clock::now() - ti).count();
    }
    if (!hid_current_) {
      if (static_cast<int>(Hid_.extent(0)) != N) Hid_ = dev_matrix("laplace::engine::Hi", N, N);
      Kokkos::View<const double**, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h(Hi_.data(), N, N);
      Kokkos::deep_copy(Hid_, h);
      hid_current_ = true;
    }
    detail_marginal::trace_products(Hid_, N, A, cp, rows, vals, trxx_all);
    ++counts_.dense_trace_evaluations;
    if (selected_) ++counts_.dense_trace_fallbacks;
    }
    counts_.seconds_trace_products += std::chrono::duration<double>(clock::now() - tt).count();
    vec ht = hi_times(tau);  // P Hi tau: x^_ab keeps the indices at their kink there (nothing without them)
    project_off_kinks(ht);
    const int nd = lo.n_directions;  // A, or A + 1 with mu (route B)
    auto lp = [&](int a, int b) { return a * nd - a * (a - 1) / 2 + (b - a); };  // pair of the pass, a <= b
    std::vector<double> vbx, ct124, ct5;
    if (near_active_) vb_hessian_terms(pass, lo, Hf, pp, v, vbx);
    if (cubic_active_ && !near_.empty()) {
      cubic_hessian_passes(pass, lo, Hf, pp, v);
      cubic_hessian_t124(pass, lo, Hf, pp, v, ct124);
      cubic_hessian_t5(v, ct5);
      if (cubic_gauss_) {  // Expectation Propagation: the sites' motion
        std::vector<double> cep;
        cubic_hessian_ep(pp, v, cep);
        for (std::size_t q = 0; q < ct5.size(); ++q) ct5[q] += cep[q];
      }
    }
    std::vector<vec> Hv(A);        // H_full v_b
    for (int b = 0; b < A; ++b) Hv[b] = Hf.times(v[b], N);
    hess_.assign(static_cast<std::size_t>(A) * A, 0.0);
    int ab = 0;
    for (int a = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        const bool ha = a < Kh, hb = b < Kh;
        const int kp = ha && hb ? kpair(a, b) : -1;
        // F2
        double f2 = kp >= 0 ? pp.Pab[kp] : 0.0;
        for (int i = 0; i < N; ++i) {
          f2 += v[a][i] * Hv[b][i];
          if (ha) f2 += pp.s[a][i] * v[b][i];
          if (hb) f2 += pp.s[b][i] * v[a][i];
        }
        const double trxx = trxx_all[ab];  // tr(Hi dH_a Hi dH_b)
        // tr(Hi E_ab)
        const double trEab = kp >= 0 ? trEab_all[kp] : 0.0;
        // tau^(a)' v_b + tau^(b)' v_a
        double ta = 0.0;
        for (int i = 0; i < N; ++i) {
          if (ha) ta += pp.tau_a[a][i] * v[b][i];
          if (hb) ta += pp.tau_a[b][i] * v[a][i];
        }
        // x^_ab: rhs = T[v_a, v_b] + E_b v_a + E_a v_b + s_ab
        vec rhs(pass.begin() + lo.third_pair(lp(a, b)), pass.begin() + lo.third_pair(lp(a, b)) + N);
        for (int i = 0; i < N; ++i) rhs[i] += pp.Tvv[ab][i];
        if (hb) {
          const auto e = pp.E[b].times(v[a], N);
          for (int i = 0; i < N; ++i) rhs[i] += e[i];
        }
        if (ha) {
          const auto e = pp.E[a].times(v[b], N);
          for (int i = 0; i < N; ++i) rhs[i] += e[i];
        }
        if (kp >= 0)
          for (int i = 0; i < N; ++i) rhs[i] += pp.sab[kp][i];
        double tx = 0.0;  // tau' x^_ab = -(Hi tau)' rhs
        for (int j = 0; j < N; ++j) tx -= ht[j] * rhs[j];
        const double q = pass[lo.fourth_pair(lp(a, b))] + pp.Qvv[ab];
        double h = f2 + 0.5 * (-trxx + trEab + ta + q + tx);
        if (near_active_) h += vbx[ab];
        if (cubic_active_ && !near_.empty()) h += ct124[ab] + ct5[ab];
        hess_[a + A * b] = hess_[b + A * a] = h;
      }
    record_ = {u_last_, hess_, xhat_, inner_value(), point_iterations_, detail_inner_curvature::pivots_of(ldlt_), detail_inner_curvature::pivots_of(det())};
    if (w_stale_) cubic_omega();
  }
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Result of fit_marginal(): the outer optimizer's report, the counts and the final inner point.
 *
 * On a model with a recursion, V along the outer path is the criterion of the warm start; the four
 * starts are checked only at the final point.
 * \see fit_marginal(), \ref engine
 */
struct marginal_fit_report {
  optimizers::optimizer_report optimizer;
  marginal_criterion_counts counts;
  std::vector<double> inner_point;
  bool recursion_start_checked = false;    ///< the starts of a recursion were run once at the final outer point
  bool recursion_start_restarted = false;  ///< a start gave a lower inner optimum there, and the outer fit restarted from that point
  double inner_value_warm_at_check = std::numeric_limits<double>::quiet_NaN();   ///< inner F of the warm fit at the check
  double inner_value_start_at_check = std::numeric_limits<double>::quiet_NaN();  ///< lowest inner F of the starts at the check
  double value_before_restart = std::numeric_limits<double>::quiet_NaN();  ///< V at the end of the first outer fit, when it restarted
  long outer_iterations_before_restart = 0;  ///< iterations of the first outer fit, when it restarted
  bool outer_hessian_available = false;  ///< the fields below up to `determinant_pivots` are filled: the outer optimizer computed the Hessian at `optimizer.point`
  std::vector<double> outer_hessian;     ///< \f$\nabla^2 V\f$ at `optimizer.point`, \f$A \times A\f$ by columns; an exponential end has \f$r\,|V'|\f$ on the diagonal and 0 beside it
  std::vector<exponential_end> exponential_ends;  ///< the hyperparameters that go to infinity there, as Newton's method recognised them (exponential_end_reader); empty for the other optimizers
  std::vector<double> inner_point_at_optimum;  ///< the mode at `optimizer.point`; `inner_point` is the mode at the last point evaluated, a refused trial point after a failed line search
  double inner_value_at_optimum = std::numeric_limits<double>::quiet_NaN();  ///< the inner objective at that mode, kinked penalties included
  long inner_iterations_at_optimum = 0;  ///< iterations of the inner fits that the evaluation at `optimizer.point` ran
  curvature_pivots inner_pivots;         ///< of the observed curvature of the inner objective at `optimizer.point`
  curvature_pivots determinant_pivots;   ///< of the matrix whose determinant the criterion reads there
  bool criterion_at_optimum = false;     ///< the criterion's accessors answer at `optimizer.point`; when `false`, evaluate the criterion there before reading them
  std::string recursion_start_refusal;  ///< why a recursion had no starts to check: the fit ran from the given `x0` alone, with no protection against a local optimum; else empty
};

namespace detail_marginal_fit {
template <class C>
concept criterion_with_recursion_starts = requires(C& c, const C& cc) {
  c.set_recursion_starts(true);
  { cc.recursion_starts() } -> std::convertible_to<bool>;
  { cc.n_recursion_starts() } -> std::convertible_to<int>;
  { cc.recursion_start_refusal() } -> std::convertible_to<std::string>;
  { cc.last_branch_switch() } -> std::convertible_to<bool>;
  { cc.last_warm_inner_value() } -> std::convertible_to<double>;
  { cc.last_start_inner_value() } -> std::convertible_to<double>;
};
template <class C>
concept criterion_with_hessian_record = requires(const C& c) {
  { c.last_outer_hessian() } -> std::convertible_to<const outer_hessian_record&>;
  { c.counts() } -> std::convertible_to<const marginal_criterion_counts&>;
  { c.has_point() } -> std::convertible_to<bool>;
};
// the Hessians a criterion has computed or answered so far (0 for a criterion without the record)
template <class C>
long hessian_evaluations(const C& c) {
  if constexpr (criterion_with_hessian_record<C>) return c.counts().evaluations[2];
  else return 0;
}
inline bool same_point(const std::vector<double>& u, const optimizers::optimizer_report& o) {
  bool same = !u.empty() && u.size() == o.point.extent(0);
  for (std::size_t a = 0; same && a < u.size(); ++a) same = u[a] == o.point(a);
  return same;
}
// the record of the last Hessian into the report, when the minimization that began after `before` Hessians computed
// one and it is at the point it returned; no evaluation. `ends`: what its search read from the gradient there, which takes
// the place of the second derivatives; the search gave the optimizer 0 for the slope of those that it held.
template <class C>
void take_hessian_record(marginal_fit_report& r, const C& c, long before, std::vector<exponential_end> ends = {}) {
  r.exponential_ends.clear();
  r.outer_hessian_available = false;
  r.outer_hessian.clear(), r.inner_point_at_optimum.clear();
  r.inner_value_at_optimum = std::numeric_limits<double>::quiet_NaN(), r.inner_iterations_at_optimum = 0;
  r.inner_pivots = r.determinant_pivots = curvature_pivots{};
  if constexpr (criterion_with_hessian_record<C>) {
    const auto& h = c.last_outer_hessian();
    // a run stopped before its first value has a point and no value: the record there is of an earlier run
    if (c.counts().evaluations[2] == before || !std::isfinite(r.optimizer.value) || !same_point(h.outer_point, r.optimizer))
      return;
    r.outer_hessian_available = true;
    r.outer_hessian = h.hessian, r.inner_point_at_optimum = h.inner_point;
    r.inner_value_at_optimum = h.inner_value, r.inner_iterations_at_optimum = h.inner_iterations;
    r.inner_pivots = h.inner_pivots, r.determinant_pivots = h.determinant_pivots;
    const std::size_t A = r.optimizer.point.extent(0);
    for (const exponential_end& e : ends) {
      const auto a = static_cast<std::size_t>(e.index);
      for (std::size_t b = 0; b < A; ++b) r.outer_hessian[a * A + b] = r.outer_hessian[b * A + a] = 0.0;
      r.outer_hessian[a * (A + 1)] = e.curvature();
      r.optimizer.gradient(a) = e.slope;
    }
    r.exponential_ends = std::move(ends);
  }
}
template <class C>
bool criterion_is_at(const C& c, const optimizers::optimizer_report& o) {
  if constexpr (criterion_with_hessian_record<C>) return c.has_point() && same_point(c.last_outer_point(), o);
  else return false;
}
template <class C>
concept has_outer_count = requires(const C& c) { c.n_outer(); };
template <class C>
concept has_stop_request = requires(C& c) { c.clear_stop_request(); };
template <class C>
concept has_trial_refusal = requires(C& c, bool on) { c.set_trial_refusal(on); };
template <class C>
void clear_stop(C& c) {
  if constexpr (has_stop_request<C>) {
    c.clear_stop_request();
  }
}
// a search of fit_marginal(), during which the criterion refuses the points whose inner fit would start too far
template <class C>
struct trial_refusal_scope {
  C& c;
  explicit trial_refusal_scope(C& criterion) : c(criterion) { set(true); }
  ~trial_refusal_scope() { set(false); }
  trial_refusal_scope(const trial_refusal_scope&) = delete;
  trial_refusal_scope& operator=(const trial_refusal_scope&) = delete;
  void set(bool on) {
    if constexpr (has_trial_refusal<C>) { c.set_trial_refusal(on); }
  }
};
template <class Optimizer>
inline constexpr bool is_newton = false;
template <class StopRule>
inline constexpr bool is_newton<optimizers::newton_optimizer<StopRule>> = requires(const StopRule& rule) { rule.tolerance; };
// Newton's method reads the hyperparameters that go to infinity from the gradient, and leaves them in `ends`.
template <class Optimizer, class C>
optimizers::optimizer_report search(const Optimizer& optimizer, C& c, const optimizers::optimizer_point& u0, std::vector<exponential_end>& ends) {
  const trial_refusal_scope<C> scope(c);
  ends.clear();
  if constexpr (is_newton<Optimizer> && optimizers::component_step_objective<C>) {
    exponential_end_reader<C> reader(c, optimizer.stop_rule.tolerance);
    optimizers::optimizer_report r = optimizers::minimize(optimizer, reader, u0);
    ends = reader.ends();
    return r;
  } else {
    return optimizers::minimize(optimizer, c, u0);
  }
}
// The gain that one exact Newton step expects at the point of the report, (1/2) g' H^-1 g, which takes the place of the
// optimizer's own measure. False where the criterion has no value there, or H no factor: `decrement` is then NaN.
template <class C>
bool read_exact_decrement(C& c, optimizers::optimizer_report& r) {
  const int n = static_cast<int>(r.point.extent(0));
  optimizers::optimizer_vector g("laplace::engine::exact_end::g", n), d("laplace::engine::exact_end::d", n);
  optimizers::dense_curvature_matrix H("laplace::engine::exact_end::H", n, n);
  optimizers::dense_curvature_solver solver(n);
  r.decrement = std::numeric_limits<double>::quiet_NaN();
  const double v = c.value_gradient_curvature(r.point, g, H);
  ++r.value_evaluations, ++r.gradient_evaluations, ++r.curvature_evaluations;
  if (!std::isfinite(v)) return false;
  r.value = v, r.gradient = g;
  r.final_factorization = solver.factorize(H);
  if (r.final_factorization != optimizers::curvature_factorization::positive_definite || !solver.newton_direction(g, d)) return false;
  double slope = 0.0;
  for (int a = 0; a < n; ++a) slope += g(a) * d(a);
  r.decrement = 0.5 * std::abs(slope);
  return true;
}
// The search of an optimizer chosen at run time. Newton ends by its own rule. The measure of the others is an estimate, or a
// length: where they end, one exact second derivative of the criterion decides (read_exact_decrement()). Above the tolerance
// the same optimizer goes on from there with a tenth of its tolerance, at most `exact_end_repeats` times, and the iterations
// of all these runs count together against the limit. Without a factor of H, or still above the tolerance, the status is
// `stalled`, as for a Newton search that ends there.
inline constexpr int exact_end_repeats = 3;
template <class C>
optimizers::optimizer_report search(const optimizers::chosen_optimizer& chosen, C& c, const optimizers::optimizer_point& u0,
                                    std::vector<exponential_end>& ends) {
  using namespace optimizers;
  using enum optimizer_status;
  if (const auto* settings = std::get_if<newton_settings>(&chosen.choice)) {
    newton_optimizer<> newton = make_optimizer(*settings, chosen.limits);
    newton.trace = chosen.trace;
    return search(newton, c, u0, ends);
  }
  const trial_refusal_scope<C> scope(c);
  ends.clear();
  const bool by_length = std::holds_alternative<nelder_mead_settings>(chosen.choice) ||
                         std::holds_alternative<compass_settings>(chosen.choice) || std::holds_alternative<brent_settings>(chosen.choice);
  const auto [own_tolerance, own_limit] = std::visit(
      [](const auto& s) { return std::pair<std::optional<double>, std::optional<int>>(s.tolerance, s.max_iterations); }, chosen.choice);
  decrement_stop_rule rule;
  rule.tolerance = by_length ? chosen.limits.tolerance : own_tolerance.value_or(chosen.limits.tolerance);
  double next_tolerance = by_length ? own_tolerance.value_or(default_search_size) : rule.tolerance;
  const std::optional<int> limit = own_limit ? own_limit : chosen.limits.max_iterations;
  smooth_optimizer_choice choice = chosen.choice;
  optimizer_report r;
  for (int repeat = 0;; ++repeat) {
    const optimizer_report before = r;
    optimizer_trace trace;
    if (chosen.trace)
      trace = [&](const optimizer_trace_point& p) {
        optimizer_trace_point q = p;
        q.iteration += before.iterations;
        return chosen.trace(q);
      };
    const optimizer_limits limits{.tolerance = chosen.limits.tolerance,
                                  .max_iterations = limit ? std::optional<int>(*limit - before.iterations) : std::nullopt};
    std::visit([](auto& s) { s.max_iterations.reset(); }, choice);
    r = detail_chosen_inner::search_free_coordinates(choice, c, repeat == 0 ? u0 : optimizer_point(before.point), limits, trace);
    r.iterations += before.iterations;
    r.value_evaluations += before.value_evaluations;
    r.gradient_evaluations += before.gradient_evaluations;
    r.curvature_evaluations += before.curvature_evaluations;
    r.elapsed_seconds += before.elapsed_seconds;
    if (r.status == stopped_by_request || !std::isfinite(r.value)) return r;
    const bool has_factor = read_exact_decrement(c, r);
    if (optimizers::detail::stop_requested(c)) {
      r.status = stopped_by_request;
      return r;
    }
    const stop_verdict verdict = has_factor ? rule.verdict({.value = r.value, .decrement = r.decrement}) : stop_verdict::none;
    if (verdict != stop_verdict::none) {
      r.status = optimizers::detail::status_from_verdict(verdict);
      return r;
    }
    if (r.status == iteration_budget || r.status == evaluation_budget || (limit && r.iterations >= *limit)) {
      if (optimizer_succeeded(r.status)) r.status = iteration_budget;
      return r;
    }
    if (!has_factor || repeat == exact_end_repeats) {
      r.status = optimizers::detail::converged_at_stall(rule, newton_optimizer<>{}.stall_resolution_multiple, r.value, r.decrement)
                     ? converged_at_resolution
                     : stalled;
      return r;
    }
    next_tolerance *= 0.1;
    std::visit([&](auto& s) { s.tolerance = next_tolerance; }, choice);
  }
}
// the rule, the budget and the trace of an outer optimizer, for the trust region of search_stalled_recursion()
template <class Newton>
const Newton& outer_options(const Newton& newton) { return newton; }
inline optimizers::newton_optimizer<> outer_options(const optimizers::chosen_optimizer& chosen) {
  optimizers::newton_optimizer<> out = optimizers::make_optimizer(optimizers::newton_settings{}, chosen.limits);
  out.trace = chosen.trace;
  return out;
}
template <class C>
void check_outer_start(const C& c, const optimizers::optimizer_point& u0) {
  if constexpr (has_outer_count<C>) {
    if (static_cast<int>(u0.extent(0)) != c.n_outer())
      throw std::invalid_argument("fit_marginal: u0 has length " + std::to_string(u0.extent(0)) + " and the criterion has " +
                                  std::to_string(c.n_outer()) + " outer coordinates");
    if (c.n_outer() == 0)
      throw std::invalid_argument("fit_marginal: the criterion has no outer coordinate to estimate; call its value()");
  }
}
}  // namespace detail_marginal_fit

/**
 * \ingroup engine_marginal_laplace
 * \brief Minimizes the Laplace marginal criterion from `u0` with Newton's method on its exact Hessian.
 *
 * On a criterion with the starts of a recursion turned on (the default), the outer iterations run only
 * the warm start (set_recursion_starts(false)), so V is smooth along the path; at the final point of the
 * first fit, succeeded or not, the four starts run once, and when one of them gives a lower inner optimum the outer
 * fit restarts once from that point, its inner fits warm from that optimum. The report carries the
 * check and the restart; the switch is turned on again before the return. A failed restart is returned
 * as it is.
 *
 * A stop asked by `newton.trace`, or by the trace of the inner fits, ends the run with
 * `optimizer_status::stopped_by_request` at the last accepted outer point. No fit starts after it: the
 * starts of a recursion are not checked, or their check is abandoned (`recursion_start_checked` is then
 * `false`), and a restart stopped before its first value leaves the point of the first outer fit. The request
 * is cleared before the return. A `u0` of a length other than `n_outer()` throws `std::invalid_argument`, and
 * so does a criterion without outer coordinates, whose value() is all there is to compute. During its searches
 * the criterion refuses the points whose inner fit would start too far (set_trial_refusal()); the refusal is off
 * when the function returns or throws.
 *
 * Newton's method reads the criterion through an exponential_end_reader, which finds the hyperparameters that go to the end
 * of their domain and takes their second derivative from the gradient. The report lists them in `exponential_ends`.
 *
 * With an `optimizers::chosen_optimizer` in place of Newton, any optimizer of `optimizers::smooth_optimizer_choice` searches.
 * The measure by which one without second derivatives stops is an estimate, so the exact Hessian is computed once where it
 * ends, and \f$\tfrac12 g^\top H^{-1} g\f$ is compared with the tolerance of the search (`limits.tolerance` for the three
 * optimizers whose tolerance is a length). Above it the same optimizer goes on from there with a tenth of its tolerance, at
 * most three times; the iterations of all its runs count together against its limit. If the decrement is still above the
 * tolerance, or the Hessian has no Cholesky factor, the status is `stalled`.
 * \tparam Criterion Marginal criterion type (typically laplace_marginal_criterion).
 * \tparam Newton Outer Newton optimizer type (defaults to `optimizers::newton_optimizer<>`), or `optimizers::chosen_optimizer`.
 * \param criterion The criterion (its counts accumulate).
 * \param u0 Start of the outer vector.
 * \param newton Options of the outer Newton optimizer.
 * \return marginal_fit_report.
 * \see laplace_marginal_criterion, exponential_end_reader, \ref engine
 */
template <class Criterion, class Newton = optimizers::newton_optimizer<>>
marginal_fit_report fit_marginal(Criterion& criterion, const optimizers::optimizer_point& u0, const Newton& newton = {}) {
  detail_marginal_fit::check_outer_start(criterion, u0);
  detail_marginal_fit::clear_stop(criterion);
  constexpr auto stopped = optimizers::optimizer_status::stopped_by_request;
  marginal_fit_report r;
  std::vector<exponential_end> ends;
  long hessians = detail_marginal_fit::hessian_evaluations(criterion);
  if constexpr (detail_marginal_fit::criterion_with_recursion_starts<Criterion>) {
    r.recursion_start_refusal = criterion.recursion_start_refusal();
    if (criterion.n_recursion_starts() > 0 && criterion.recursion_starts()) {
      criterion.set_recursion_starts(false);
      r.optimizer = detail_marginal_fit::search(newton, criterion, u0, ends);
      r.inner_point = criterion.inner_point();
      detail_marginal_fit::take_hessian_record(r, criterion, hessians, ends);
      if (r.optimizer.status != stopped) {  // also after a failed first fit, from its last point
        criterion.set_recursion_starts(true);
        (void)criterion.value(r.optimizer.point);
        r.recursion_start_checked = !optimizers::detail::stop_requested(criterion);
        if (!r.recursion_start_checked) r.optimizer.status = stopped;
      }
      if (r.recursion_start_checked) {
        r.inner_value_warm_at_check = criterion.last_warm_inner_value();
        r.inner_value_start_at_check = criterion.last_start_inner_value();
        if (criterion.last_branch_switch()) {
          r.recursion_start_restarted = true;
          r.value_before_restart = r.optimizer.value;
          r.outer_iterations_before_restart = r.optimizer.iterations;
          criterion.set_recursion_starts(false);
          hessians = detail_marginal_fit::hessian_evaluations(criterion);
          auto again = detail_marginal_fit::search(newton, criterion, r.optimizer.point, ends);
          if (again.status == stopped && !std::isfinite(again.value)) {
            r.optimizer.status = stopped;
          } else {
            r.optimizer = std::move(again);
            r.inner_point = criterion.inner_point();
            detail_marginal_fit::take_hessian_record(r, criterion, hessians, ends);
          }
        }
      }
      criterion.set_recursion_starts(true);
      detail_marginal_fit::clear_stop(criterion);
      r.counts = criterion.counts();
      return r;
    }
  }
  r.optimizer = detail_marginal_fit::search(newton, criterion, u0, ends);
  r.counts = criterion.counts();
  r.inner_point = criterion.inner_point();
  detail_marginal_fit::take_hessian_record(r, criterion, hessians, ends);
  r.criterion_at_optimum = detail_marginal_fit::criterion_is_at(criterion, r.optimizer);
  detail_marginal_fit::clear_stop(criterion);
  return r;
}

/**
 * \ingroup engine_marginal_laplace
 * \brief One more search on a model with a recursion whose searches stalled, taken only when it is safe.
 *
 * In the searches of fit_marginal() on a recursion each inner fit starts from the mode of the trial before it, also of a
 * refused one. After one step that is too long the shorter ones can stay in another valley of the inner problem, and
 * \f$V\f$ does not go back to its value as the step goes to zero. Here each inner fit starts from the mode of the current
 * point or from the one predicted from it (set_recursion_mode_kept()), and a trust region of at most 50 trial steps
 * shortens the steps. The search leaves from the reported point, at the lowest inner optimum of its mode and of the starts.
 *
 * The report is replaced only where the search converges, \f$V\f$ is not above the one reported, no start of the recursion
 * has a lower inner optimum at the end, and \f$V\f$ evaluated again there is the same within \f$10^{-9} (1 + |V|)\f$.
 * Otherwise it stays as it was, but for a stop asked during the search, whose status is
 * `optimizer_status::stopped_by_request`. A lower \f$V\f$ alone proves nothing: where the inner curvature becomes singular
 * \f$V\f$ falls without a minimum. Nothing runs when the status is neither `stalled` nor `line_search_failed`, when the
 * report has no mode of its point, or on a model without the starts of a recursion. The criterion is left at another point:
 * evaluate it before reading it.
 * \tparam Criterion Marginal criterion type.
 * \tparam Newton Type of the outer optimizer, whose stopping rule and trace are used.
 * \param r The report of fit_marginal(); the iterations and evaluations of a search taken are added to its own.
 * \param c The criterion.
 * \param outer Options of the outer Newton optimizer, or an `optimizers::chosen_optimizer`, whose limits and trace are used.
 * \return `true` when the report was replaced.
 * \see fit_marginal(), optimizers::trust_region_optimizer, \ref engine
 */
template <class Criterion, class Newton>
bool search_stalled_recursion(marginal_fit_report& r, Criterion& c, const Newton& outer) {
  const auto& newton = detail_marginal_fit::outer_options(outer);
  using enum optimizers::optimizer_status;
  constexpr int most_trials = 50;     // the stalled fits measured that this search repairs needed 5 to 30
  constexpr double agreement = 1e-9;  // of two evaluations of V at one point, relative to 1 + |V|
  if ((r.optimizer.status != stalled && r.optimizer.status != line_search_failed) || r.inner_point_at_optimum.empty() ||
      c.n_recursion_starts() == 0 || !c.recursion_starts())
    return false;
  struct restore {
    Criterion& c;
    ~restore() {
      c.set_recursion_mode_kept(false);
      c.set_recursion_starts(true);
      c.clear_stop_request();
    }
  } const after{c};
  (void)c.value_at_mode(r.optimizer.point, r.inner_point_at_optimum);
  c.set_recursion_starts(true);
  (void)c.value(r.optimizer.point);  // moves to the lowest inner optimum of the starts
  marginal_fit_report last = r;
  bool taken = false;
  if (!c.stop_requested()) {
    optimizers::trust_region_optimizer<std::remove_cvref_t<decltype(newton.stop_rule)>> region;
    region.stop_rule = newton.stop_rule;
    region.max_iterations = std::min(newton.max_iterations, most_trials);
    region.trace = newton.trace;
    c.set_recursion_starts(false);
    c.set_recursion_mode_kept(true);
    const long before = detail_marginal_fit::hessian_evaluations(c);
    std::vector<exponential_end> ends;  // none: the trust region reads the Hessian as it is
    last.optimizer = detail_marginal_fit::search(region, c, r.optimizer.point, ends);
    last.inner_point = c.inner_point();
    detail_marginal_fit::take_hessian_record(last, c, before);
    c.set_recursion_mode_kept(false);
    const double v = last.optimizer.value, room = agreement * (1.0 + std::abs(v));
    if (optimizers::optimizer_succeeded(last.optimizer.status) && last.outer_hessian_available && v <= r.optimizer.value + room) {
      c.set_recursion_starts(true);
      const double again = c.value(last.optimizer.point);
      taken = !c.last_branch_switch() && std::abs(again - v) <= room;
    }
  }
  if (c.stop_requested() || last.optimizer.status == stopped_by_request) {
    r.optimizer.status = stopped_by_request;
    return false;
  }
  if (!taken) return false;
  last.optimizer.iterations += r.optimizer.iterations;
  last.optimizer.value_evaluations += r.optimizer.value_evaluations;
  last.optimizer.gradient_evaluations += r.optimizer.gradient_evaluations;
  last.optimizer.curvature_evaluations += r.optimizer.curvature_evaluations;
  last.criterion_at_optimum = false;
  r = std::move(last);
  return true;
}

}  // namespace laplace::engine
