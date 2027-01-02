#pragma once

// Plain settings structs for choosing an optimizer at run time.
// Includes only standard headers so that host code without Kokkos can include it.

#include <limits>
#include <optional>
#include <string_view>
#include <variant>

namespace laplace::optimizers {

/**
 * \ingroup optimizers_first_order
 * \brief The formula for \f$\beta_k\f$ in conjugate_gradient_optimizer.
 *
 * Selects which update rule combines the current gradient and gradient
 * difference with the previous search direction in nonlinear conjugate
 * gradient optimization.
 *
 * \see \ref optimizers_first_order, conjugate_gradient_optimizer
 */
// Which beta combines the new gradient with the previous direction.
enum class conjugate_gradient_beta {
  fletcher_reeves,     ///< \f$\beta = g_k^\top g_k / g_{k-1}^\top g_{k-1}\f$.
  polak_ribiere_plus,  ///< \f$\beta = \max(0,\, g_k^\top y / g_{k-1}^\top g_{k-1})\f$.
  hestenes_stiefel,    ///< \f$\beta = g_k^\top y / p_{k-1}^\top y\f$.
  dai_yuan,            ///< \f$\beta = g_k^\top g_k / p_{k-1}^\top y\f$.
  hager_zhang          ///< CG_DESCENT's \f$\beta\f$ with the lower bound \f$\eta_k\f$ (default).
};

/**
 * \ingroup optimizers_first_order
 * \brief Step-size formula used by barzilai_borwein_optimizer.
 *
 * Selects how the next trial scale \f$\alpha_{k+1}\f$ is computed from an
 * accepted secant pair \f$(s, y) = (x_{k+1} - x_k,\, g_{k+1} - g_k)\f$
 * satisfying \f$s^\top y > \tau \lVert s\rVert_2 \lVert y\rVert_2\f$
 * (Barzilai and Borwein, 1988):
 * - `long_step`: \f$\alpha_{k+1} = s^\top s / s^\top y\f$.
 * - `short_step`: \f$\alpha_{k+1} = s^\top y / y^\top y\f$.
 * - `alternating`: uses `long_step` at odd iterations and `short_step` at even iterations (default).
 *
 * \see \ref optimizers_first_order, barzilai_borwein_optimizer
 */
// Which Barzilai-Borwein step: s's / s'y, s'y / y'y, or the two alternating.
enum class barzilai_borwein_step { long_step, short_step, alternating };

/**
 * \ingroup optimizers
 * \brief Run-time settings for Newton's method.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct newton_settings {
  static constexpr std::string_view name = "newton";  ///< Name of this optimizer.
  std::optional<double> tolerance;                    ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                  ///< Maximum number of iterations; unset uses the limit or default.
  double max_step = std::numeric_limits<double>::infinity();  ///< Maximum component magnitude of any search direction.
  double eigen_floor = 1e-8;                          ///< Relative eigenvalue floor when the curvature has no Cholesky factor.
  double max_modified_step = 1.0;                     ///< Initial and smallest component bound on an eigenvalue-modified step.
  double modified_step_growth = 4.0;                  ///< Growth factor of the modified-step bound after a full bounded step.
  double sufficient_decrease = 1e-4;                  ///< Armijo sufficient-decrease constant of the line search.
  bool operator==(const newton_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the dense trust-region method.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct trust_region_settings {
  static constexpr std::string_view name = "trust_region";  ///< Name of this optimizer.
  std::optional<double> tolerance;                          ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                        ///< Maximum number of trial steps; unset uses the limit or default.
  double initial_radius = 1.0;                              ///< Initial trust-region radius.
  double max_radius = std::numeric_limits<double>::infinity();  ///< Upper bound on the trust-region radius.
  double acceptance = 1e-4;                                 ///< Minimum actual-to-predicted decrease ratio to accept a step.
  bool operator==(const trust_region_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the BFGS quasi-Newton method.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct bfgs_settings {
  static constexpr std::string_view name = "bfgs";  ///< Name of this optimizer.
  std::optional<double> tolerance;                  ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                ///< Maximum number of iterations; unset uses the limit or default.
  double sufficient_decrease = 1e-4;                ///< Armijo sufficient-decrease constant of the Wolfe line search.
  double curvature = 0.9;                           ///< Strong curvature constant of the Wolfe line search.
  int max_skipped_updates = 5;                      ///< Consecutive skipped curvature updates before resetting the inverse model.
  bool operator==(const bfgs_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the limited-memory BFGS method.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct lbfgs_settings {
  static constexpr std::string_view name = "lbfgs";  ///< Name of this optimizer.
  std::optional<double> tolerance;                   ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                 ///< Maximum number of iterations; unset uses the limit or default.
  int memory = 10;                                   ///< Number of recent curvature pairs kept by the two-loop recursion.
  double sufficient_decrease = 1e-4;                 ///< Armijo sufficient-decrease constant of the Wolfe line search.
  double curvature = 0.9;                            ///< Strong curvature constant of the Wolfe line search.
  bool operator==(const lbfgs_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for nonlinear conjugate gradient.
 *
 * \see \ref optimizers, smooth_optimizer_choice, conjugate_gradient_beta
 */
struct conjugate_gradient_settings {
  static constexpr std::string_view name = "conjugate_gradient";  ///< Name of this optimizer.
  std::optional<double> tolerance;       ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;     ///< Maximum iterations; unset uses the limit or default.
  conjugate_gradient_beta beta = conjugate_gradient_beta::hager_zhang;  ///< Update formula for the conjugate weight.
  int restart_interval = 0;              ///< Directions between periodic restarts; zero restarts every n.
  double powell_restart = 0.2;           ///< Powell orthogonality threshold triggering a restart.
  double sufficient_decrease = 1e-4;     ///< Armijo sufficient-decrease constant of the Wolfe line search.
  double curvature = 0.1;                ///< Strong curvature constant of the Wolfe line search.
  bool operator==(const conjugate_gradient_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the Barzilai-Borwein gradient method.
 *
 * \see \ref optimizers, smooth_optimizer_choice, barzilai_borwein_step
 */
struct barzilai_borwein_settings {
  static constexpr std::string_view name = "barzilai_borwein";  ///< Name of this optimizer.
  std::optional<double> tolerance;                              ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                            ///< Maximum number of iterations; unset uses the limit or default.
  barzilai_borwein_step step = barzilai_borwein_step::alternating;  ///< Step-size formula from accepted secant pairs.
  double min_step = 1e-10;                                      ///< Lower clamp on the trial step scale.
  double max_step = 1e10;                                       ///< Upper clamp on the trial step scale.
  bool operator==(const barzilai_borwein_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for steepest-descent line search.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct gradient_descent_settings {
  static constexpr std::string_view name = "gradient_descent";  ///< Name of this optimizer.
  std::optional<double> tolerance;                              ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                            ///< Maximum number of iterations; unset uses the limit or default.
  double sufficient_decrease = 1e-4;                            ///< Armijo sufficient-decrease constant of the line search.
  bool operator==(const gradient_descent_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for deterministic Adam on the full gradient.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct adam_settings {
  static constexpr std::string_view name = "adam";  ///< Name of this optimizer.
  std::optional<double> tolerance;                  ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                ///< Maximum number of iterations; unset uses the limit or default.
  double learning_rate = 1e-3;                      ///< Step scale multiplying the moment ratio.
  double beta1 = 0.9;                               ///< Exponential decay rate of the first moment.
  double beta2 = 0.999;                             ///< Exponential decay rate of the second moment.
  double epsilon = 1e-8;                            ///< Additive stabilizer in the denominator.
  bool operator==(const adam_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the proximal bundle method.
 *
 * \see \ref optimizers, smooth_optimizer_choice
 */
struct bundle_settings {
  static constexpr std::string_view name = "bundle";  ///< Name of this optimizer.
  std::optional<double> tolerance;                    ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;                  ///< Maximum number of trial points; unset uses the limit or default.
  double initial_step = 1.0;                          ///< Euclidean length of the first trial step.
  int max_bundle_size = 0;                            ///< Maximum cuts retained; zero selects n + 2.
  double serious_fraction = 0.1;                      ///< Sufficient-decrease fraction required for a serious step.
  bool operator==(const bundle_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for the Nelder-Mead simplex method.
 *
 * \see \ref optimizers, smooth_optimizer_choice, default_search_size
 */
struct nelder_mead_settings {
  static constexpr std::string_view name = "nelder_mead";  ///< Name of this optimizer.
  std::optional<double> tolerance;         ///< Stopping tolerance as a length in the units of x.
  std::optional<int> max_iterations;       ///< Maximum simplex iterations; unset uses the limit or default.
  double initial_step = 0.1;               ///< Multiplier for the initial simplex edges.
  bool adaptive_coefficients = true;       ///< Whether to use dimension-dependent coefficients for n at least 2.
  int max_restarts = 3;                    ///< Maximum right-angled simplex rebuilds on degeneracy.
  bool operator==(const nelder_mead_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for derivative-free compass search.
 *
 * \see \ref optimizers, smooth_optimizer_choice, default_search_size
 */
struct compass_settings {
  static constexpr std::string_view name = "compass";  ///< Name of this optimizer.
  std::optional<double> tolerance;                     ///< Stopping tolerance as a length in the units of x.
  std::optional<int> max_iterations;                   ///< Maximum number of polls; unset uses the limit or default.
  double initial_step = 0.1;                           ///< Multiplier setting the initial poll step.
  double expansion = 2.0;                              ///< Step multiplier applied after a successful poll.
  double contraction = 0.5;                            ///< Step multiplier applied after a failed poll.
  bool operator==(const compass_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for one-dimensional Brent minimization.
 *
 * \see \ref optimizers, smooth_optimizer_choice, default_search_size
 */
struct brent_settings {
  static constexpr std::string_view name = "brent";  ///< Name of this optimizer.
  std::optional<double> tolerance;                   ///< Stopping tolerance as a length in the units of x.
  std::optional<int> max_iterations;                 ///< Maximum number of reduction steps; unset uses the limit or default.
  double initial_step = 1.0;                         ///< Length of the first bracketing trial step.
  int max_expansions = 50;                           ///< Maximum golden expansions allowed while bracketing.
  bool operator==(const brent_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for proximal Newton on a composite objective.
 *
 * \see \ref optimizers, kinked_optimizer_choice
 */
struct proximal_newton_settings {
  static constexpr std::string_view name = "proximal_newton";  ///< Name of this optimizer.
  std::optional<double> tolerance;       ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;     ///< Maximum outer iterations; unset uses the limit or default.
  int max_inner_sweeps = 1000;           ///< Maximum inner sweeps or iterations per subproblem.
  double inner_fraction = 0.01;          ///< Target ratio of inner stationarity measure to outer decrement.
  int max_backtracks = 60;               ///< Maximum step halvings per Armijo line search.
  bool operator==(const proximal_newton_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Run-time settings for accelerated proximal gradient on a composite objective.
 *
 * \see \ref optimizers, kinked_optimizer_choice
 */
struct proximal_gradient_settings {
  static constexpr std::string_view name = "proximal_gradient";  ///< Name of this optimizer.
  std::optional<double> tolerance;       ///< Stopping tolerance as a decrease in the units of the objective.
  std::optional<int> max_iterations;     ///< Maximum iterations; unset uses the limit or default.
  double shrink = 0.5;                   ///< Backtracking multiplier applied to the proximal step.
  int max_backtracks = 100;              ///< Maximum step shrinkings per iteration before failing.
  bool operator==(const proximal_gradient_settings&) const = default;
};

/**
 * \ingroup optimizers
 * \brief Variant selecting one smooth or derivative-free optimizer and its settings at run time.
 *
 * \see \ref optimizers, optimizer_name()
 */
using smooth_optimizer_choice = std::variant<newton_settings, trust_region_settings, bfgs_settings, lbfgs_settings,
    conjugate_gradient_settings, barzilai_borwein_settings, gradient_descent_settings, adam_settings, bundle_settings,
    nelder_mead_settings, compass_settings, brent_settings>;

/**
 * \ingroup optimizers
 * \brief Variant selecting one composite-objective optimizer and its settings at run time.
 *
 * \see \ref optimizers, optimizer_name()
 */
using kinked_optimizer_choice = std::variant<proximal_newton_settings, proximal_gradient_settings>;

/**
 * \ingroup optimizers
 * \brief Variant selecting any optimizer: those of `smooth_optimizer_choice`, then those of `kinked_optimizer_choice`.
 *
 * For a search whose function may have kinks or not, such as the fit of the coefficients of a model.
 * \see \ref optimizers, optimizer_name(), smooth_choice_of()
 */
using any_optimizer_choice = std::variant<newton_settings, trust_region_settings, bfgs_settings, lbfgs_settings,
    conjugate_gradient_settings, barzilai_borwein_settings, gradient_descent_settings, adam_settings, bundle_settings,
    nelder_mead_settings, compass_settings, brent_settings, proximal_newton_settings, proximal_gradient_settings>;

/**
 * \ingroup optimizers
 * \brief The same choice as a `smooth_optimizer_choice`; empty for an optimizer of a function with kinks.
 * \param choice Any optimizer with its settings.
 * \return The choice, or nothing when it holds `proximal_newton_settings` or `proximal_gradient_settings`.
 * \see \ref optimizers, any_optimizer_choice
 */
inline std::optional<smooth_optimizer_choice> smooth_choice_of(const any_optimizer_choice& choice) {
  return std::visit(
      [](const auto& settings) -> std::optional<smooth_optimizer_choice> {
        if constexpr (requires { smooth_optimizer_choice(settings); }) return smooth_optimizer_choice(settings);
        else return std::nullopt;
      },
      choice);
}

/**
 * \ingroup optimizers
 * \brief Default search-size tolerance in the units of \f$x\f$ for Nelder-Mead, compass, and Brent when unset.
 *
 * \see \ref optimizers, nelder_mead_settings, compass_settings, brent_settings
 */
inline constexpr double default_search_size = 1e-3;

/**
 * \ingroup optimizers
 * \brief Returns the name of the optimizer currently held in a choice variant.
 *
 * \tparam Choice Variant of optimizer settings structs such as `smooth_optimizer_choice` or `kinked_optimizer_choice`.
 * \param choice Active optimizer choice.
 * \return Name of the active optimizer.
 * \see \ref optimizers, smooth_optimizer_choice, kinked_optimizer_choice
 */
template <class Choice>
constexpr std::string_view optimizer_name(const Choice& choice) {
  return std::visit([](const auto& settings) { return settings.name; }, choice);
}

}  // namespace laplace::optimizers
