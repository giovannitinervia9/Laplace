#pragma once

// Run-time choice of an optimizer on an objective behind virtual members.
// Newton and proximal Newton can also be built directly with make_optimizer().

#include "laplace/optimizers/newton.hpp"
#include "laplace/optimizers/objective.hpp"
#include "laplace/optimizers/optimizer_choice.hpp"
#include "laplace/optimizers/proximal_newton.hpp"
#include "laplace/optimizers/report.hpp"
#include "laplace/optimizers/stop_request.hpp"

#include <concepts>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>

namespace laplace::optimizers {

namespace detail {

// Curvature objective whose curvature_type is dense_curvature_matrix.
template <class O>
concept dense_curvature_objective =
    curvature_objective<O> && std::same_as<typename O::curvature_type, dense_curvature_matrix>;

}  // namespace detail

/**
 * \ingroup optimizers
 * \brief Default stopping tolerance and iteration cap applied where optimizer settings leave them unset.
 *
 * \see \ref optimizers, run_optimizer(), make_optimizer(), chosen_optimizer
 */
struct optimizer_limits {
  double tolerance = 1e-6;            ///< Default decrease tolerance; not read by Nelder-Mead, compass, or Brent.
  std::optional<int> max_iterations;  ///< Default iteration cap; empty leaves the optimizer's own default.
};

/**
 * \ingroup optimizers
 * \brief Abstract virtual interface for a smooth objective passed to `run_optimizer()`.
 *
 * Models `curvature_objective` with `dense_curvature_matrix`, `component_step_objective`, and `stoppable_objective`.
 *
 * \see \ref optimizers, smooth_objective_view, run_optimizer()
 */
class smooth_objective_interface {
 public:
  using curvature_type = dense_curvature_matrix;  ///< Curvature matrix type exposed through this interface.

  /**
   * \ingroup optimizers
   * \brief Virtual destructor.
   */
  virtual ~smooth_objective_interface() = default;

  /**
   * \ingroup optimizers
   * \brief Evaluates the objective value at `x`.
   *
   * \param x Point at which to evaluate the objective.
   * \return Objective value \f$f(x)\f$.
   */
  virtual double value(const optimizer_point& x) = 0;

  /**
   * \ingroup optimizers
   * \brief Evaluates the objective value and writes the gradient at `x`.
   *
   * \param x Point at which to evaluate the objective.
   * \param g Output vector receiving \f$\nabla f(x)\f$.
   * \return Objective value \f$f(x)\f$.
   */
  virtual double value_gradient(const optimizer_point& x, const optimizer_vector& g) = 0;

  /**
   * \ingroup optimizers
   * \brief Reports whether this objective provides a dense matrix of second derivatives.
   *
   * \return `true` if `value_gradient_curvature()` is supported, `false` otherwise.
   */
  virtual bool has_dense_curvature() const = 0;

  /**
   * \ingroup optimizers
   * \brief Evaluates the objective value, gradient, and dense symmetric curvature at `x`.
   *
   * \param x Point at which to evaluate the objective.
   * \param g Output vector receiving \f$\nabla f(x)\f$.
   * \param H Output matrix receiving the dense symmetric curvature \f$H(x)\f$.
   * \return Objective value \f$f(x)\f$.
   */
  virtual double value_gradient_curvature(const optimizer_point& x, const optimizer_vector& g,
                                          dense_curvature_matrix& H) = 0;

  /// \brief Whether the objective bounds single coordinates; Newton then works in the units of the others.
  virtual bool has_component_steps() const = 0;

  /**
   * \ingroup optimizers
   * \brief Returns the maximum step length allowed for coordinate `i` in one iteration.
   *
   * \param i Coordinate index.
   * \return Positive step bound, or infinity when coordinate `i` is unbounded.
   */
  virtual double max_component_step(int i) const = 0;

  /**
   * \ingroup optimizers
   * \brief Reports whether a stop request has reached this objective.
   *
   * \return `true` if the run should stop, `false` otherwise.
   */
  virtual bool stop_requested() const = 0;
};

/**
 * \ingroup optimizers
 * \brief Abstract virtual interface for a composite objective passed to `run_optimizer()`.
 *
 * Models `composite_objective` and `stoppable_objective`.
 *
 * \see \ref optimizers, kinked_objective_view, run_optimizer()
 */
class kinked_objective_interface {
 public:
  /**
   * \ingroup optimizers
   * \brief Virtual destructor.
   */
  virtual ~kinked_objective_interface() = default;

  /**
   * \ingroup optimizers
   * \brief Evaluates the smooth part of the objective at `x`.
   *
   * \param x Point at which to evaluate the smooth part.
   * \return Smooth objective value \f$s(x)\f$.
   */
  virtual double value(const optimizer_point& x) = 0;

  /**
   * \ingroup optimizers
   * \brief Evaluates the smooth part and writes its gradient at `x`.
   *
   * \param x Point at which to evaluate the smooth part.
   * \param g Output vector receiving \f$\nabla s(x)\f$.
   * \return Smooth objective value \f$s(x)\f$.
   */
  virtual double value_gradient(const optimizer_point& x, const optimizer_vector& g) = 0;

  /**
   * \ingroup optimizers
   * \brief Evaluates the nonsmooth penalty sum at `x`.
   *
   * \param x Point at which to evaluate the nonsmooth part.
   * \return Nonsmooth value \f$r(x)\f$.
   */
  virtual double nonsmooth_value(const optimizer_point& x) = 0;

  /**
   * \ingroup optimizers
   * \brief Applies the proximal operator of the nonsmooth part with step `t`.
   *
   * \param v Input point.
   * \param t Positive proximal step size.
   * \param z Output vector receiving \f$\operatorname{prox}_{t r}(v)\f$.
   */
  virtual void nonsmooth_prox(const optimizer_point& v, double t, const optimizer_vector& z) = 0;

  /**
   * \ingroup optimizers
   * \brief Returns the number of separable nonsmooth blocks.
   *
   * \return Number of blocks.
   */
  virtual int nonsmooth_block_count() = 0;

  /**
   * \ingroup optimizers
   * \brief Returns the weak-convexity constant of block `b`.
   *
   * \param b Block index.
   * \return Nonnegative weak-convexity constant \f$\rho_b\f$.
   */
  virtual double weak_convexity_constant(int b) = 0;

  /**
   * \ingroup optimizers
   * \brief Reports whether a stop request has reached this objective.
   *
   * \return `true` if the run should stop, `false` otherwise.
   */
  virtual bool stop_requested() const = 0;
};

/**
 * \ingroup optimizers
 * \brief Non-owning view adapting a `gradient_objective` to `smooth_objective_interface`.
 *
 * \tparam O Concrete objective type satisfying `gradient_objective`.
 * \see \ref optimizers, smooth_objective_interface
 */
template <gradient_objective O>
class smooth_objective_view final : public smooth_objective_interface {
 public:
  /**
   * \ingroup optimizers
   * \brief Constructs a view referencing `objective`.
   *
   * \param objective Concrete objective to forward calls to.
   */
  explicit smooth_objective_view(O& objective) : objective_(objective) {}

  /// \brief Forwards `value(x)` to the underlying objective.
  double value(const optimizer_point& x) override { return objective_.value(x); }

  /// \brief Forwards `value_gradient(x, g)` to the underlying objective.
  double value_gradient(const optimizer_point& x, const optimizer_vector& g) override {
    return objective_.value_gradient(x, g);
  }

  /// \brief Returns `true` when `O` provides a `dense_curvature_matrix`.
  bool has_dense_curvature() const override { return detail::dense_curvature_objective<O>; }

  /// \brief Forwards `value_gradient_curvature(x, g, H)` when available, otherwise throws `std::logic_error`.
  double value_gradient_curvature(const optimizer_point& x, const optimizer_vector& g,
                                  dense_curvature_matrix& H) override {
    if constexpr (detail::dense_curvature_objective<O>) {
      return objective_.value_gradient_curvature(x, g, H);
    } else {
      throw std::logic_error("smooth_objective_view: objective has no dense curvature matrix");
    }
  }

  /// \brief Returns `true` when `O` models `component_step_objective`.
  bool has_component_steps() const override { return component_step_objective<O>; }

  /// \brief Forwards `max_component_step(i)` when `O` models `component_step_objective`, otherwise returns infinity.
  double max_component_step(int i) const override {
    if constexpr (component_step_objective<O>) {
      return objective_.max_component_step(i);
    } else {
      return std::numeric_limits<double>::infinity();
    }
  }

  /// \brief Forwards `stop_requested()` through `detail::stop_requested()`.
  bool stop_requested() const override { return detail::stop_requested(objective_); }

 private:
  O& objective_;
};

/**
 * \ingroup optimizers
 * \brief Non-owning view adapting a `composite_objective` to `kinked_objective_interface`.
 *
 * \tparam O Concrete objective type satisfying `composite_objective`.
 * \see \ref optimizers, kinked_objective_interface
 */
template <composite_objective O>
class kinked_objective_view final : public kinked_objective_interface {
 public:
  /**
   * \ingroup optimizers
   * \brief Constructs a view referencing `objective`.
   *
   * \param objective Concrete composite objective to forward calls to.
   */
  explicit kinked_objective_view(O& objective) : objective_(objective) {}

  /// \brief Forwards `value(x)` to the underlying objective.
  double value(const optimizer_point& x) override { return objective_.value(x); }

  /// \brief Forwards `value_gradient(x, g)` to the underlying objective.
  double value_gradient(const optimizer_point& x, const optimizer_vector& g) override {
    return objective_.value_gradient(x, g);
  }

  /// \brief Forwards `nonsmooth_value(x)` to the underlying objective.
  double nonsmooth_value(const optimizer_point& x) override { return objective_.nonsmooth_value(x); }

  /// \brief Forwards `nonsmooth_prox(v, t, z)` to the underlying objective.
  void nonsmooth_prox(const optimizer_point& v, double t, const optimizer_vector& z) override {
    objective_.nonsmooth_prox(v, t, z);
  }

  /// \brief Forwards `nonsmooth_block_count()` to the underlying objective.
  int nonsmooth_block_count() override { return objective_.nonsmooth_block_count(); }

  /// \brief Forwards `weak_convexity_constant(b)` to the underlying objective.
  double weak_convexity_constant(int b) override { return objective_.weak_convexity_constant(b); }

  /// \brief Forwards `stop_requested()` through `detail::stop_requested()`.
  bool stop_requested() const override { return detail::stop_requested(objective_); }

 private:
  O& objective_;
};

/**
 * \ingroup optimizers
 * \brief Builds a `newton_optimizer<>` configured from `settings` and `limits`.
 *
 * \param settings Newton settings struct.
 * \param limits Fallback tolerance and iteration limit when unset in `settings`.
 * \return Configured `newton_optimizer<>`.
 * \see \ref optimizers, newton_settings, optimizer_limits
 */
inline newton_optimizer<> make_optimizer(const newton_settings& settings, const optimizer_limits& limits = {}) {
  newton_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  if (settings.max_iterations) {
    opt.max_iterations = *settings.max_iterations;
  } else if (limits.max_iterations) {
    opt.max_iterations = *limits.max_iterations;
  }
  opt.max_step = settings.max_step;
  opt.eigen_floor = settings.eigen_floor;
  opt.max_modified_step = settings.max_modified_step;
  opt.modified_step_growth = settings.modified_step_growth;
  opt.line_search.sufficient_decrease = settings.sufficient_decrease;
  return opt;
}

/**
 * \ingroup optimizers
 * \brief Builds a `proximal_newton_optimizer<>` configured from `settings` and `limits`.
 *
 * \param settings Proximal Newton settings struct.
 * \param limits Fallback tolerance and iteration limit when unset in `settings`.
 * \return Configured `proximal_newton_optimizer<>`.
 * \see \ref optimizers, proximal_newton_settings, optimizer_limits
 */
inline proximal_newton_optimizer<> make_optimizer(const proximal_newton_settings& settings,
                                                  const optimizer_limits& limits = {}) {
  proximal_newton_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  if (settings.max_iterations) {
    opt.max_iterations = *settings.max_iterations;
  } else if (limits.max_iterations) {
    opt.max_iterations = *limits.max_iterations;
  }
  opt.max_inner_sweeps = settings.max_inner_sweeps;
  opt.inner_fraction = settings.inner_fraction;
  opt.max_backtracks = settings.max_backtracks;
  return opt;
}

/**
 * \ingroup optimizers
 * \brief Runs the chosen smooth optimizer on an objective behind `smooth_objective_interface`.
 *
 * Throws `std::invalid_argument` if Newton or trust-region is chosen on an objective without dense curvature, or if Brent
 * is chosen on a starting point whose length is not 1.
 *
 * \param choice Variant holding the chosen optimizer settings.
 * \param objective Objective to minimize.
 * \param x0 Starting point.
 * \param limits Default tolerance and iteration cap where `choice` leaves them unset.
 * \param trace Optional per-iteration trace callback.
 * \return Summary `optimizer_report` of the run.
 * \see \ref optimizers, smooth_optimizer_choice, smooth_objective_interface
 */
optimizer_report run_optimizer(const smooth_optimizer_choice& choice, smooth_objective_interface& objective,
                               const optimizer_point& x0, const optimizer_limits& limits = {},
                               const optimizer_trace& trace = {});

/**
 * \ingroup optimizers
 * \brief Runs the proximal gradient optimizer on an objective behind `kinked_objective_interface`.
 *
 * \param settings Proximal gradient settings.
 * \param objective Composite objective to minimize.
 * \param x0 Starting point.
 * \param limits Default tolerance and iteration cap where `settings` leaves them unset.
 * \param trace Optional per-iteration trace callback.
 * \return Summary `optimizer_report` of the run.
 * \see \ref optimizers, proximal_gradient_settings, kinked_objective_interface
 */
optimizer_report run_optimizer(const proximal_gradient_settings& settings, kinked_objective_interface& objective,
                               const optimizer_point& x0, const optimizer_limits& limits = {},
                               const optimizer_trace& trace = {});

/**
 * \ingroup optimizers
 * \brief Optimizer wrapper holding a run-time `smooth_optimizer_choice`, limits, and trace.
 *
 * When `choice` holds `newton_settings`, `run()` executes `newton_optimizer<>` directly on `objective` so that a sparse
 * curvature remains sparse. For every other choice it wraps `objective` in a `smooth_objective_view` and calls
 * `run_optimizer()`.
 *
 * \see \ref optimizers, smooth_optimizer_choice, run_optimizer(), make_optimizer()
 */
struct chosen_optimizer {
  smooth_optimizer_choice choice;  ///< Chosen smooth optimizer and its settings (`newton_settings{}` by default).
  optimizer_limits limits;         ///< Default tolerance and iteration cap applied where `choice` leaves them unset.
  optimizer_trace trace;           ///< Optional per-iteration trace callback.

  /**
   * \ingroup optimizers
   * \brief Minimizes `objective` starting from `x0` using `choice`, `limits`, and `trace`.
   *
   * \tparam O Objective type satisfying `curvature_objective`.
   * \param objective Objective to minimize.
   * \param x0 Starting point.
   * \return Summary `optimizer_report` of the run.
   */
  template <curvature_objective O>
  optimizer_report run(O& objective, const optimizer_point& x0) const {
    if (const auto* newton = std::get_if<newton_settings>(&choice)) {
      newton_optimizer<> opt = make_optimizer(*newton, limits);
      opt.trace = trace;
      return opt.run(objective, x0);
    }
    smooth_objective_view<O> view(objective);
    return run_optimizer(choice, view, x0, limits, trace);
  }
};

}  // namespace laplace::optimizers
