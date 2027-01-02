// Single compiled unit running any chosen optimizer on an objective behind virtual members.

#include "laplace/optimizers/chosen_optimizer.hpp"

#include "laplace/optimizers/adam.hpp"
#include "laplace/optimizers/barzilai_borwein.hpp"
#include "laplace/optimizers/bfgs.hpp"
#include "laplace/optimizers/brent.hpp"
#include "laplace/optimizers/bundle.hpp"
#include "laplace/optimizers/compass.hpp"
#include "laplace/optimizers/conjugate_gradient.hpp"
#include "laplace/optimizers/gradient_descent.hpp"
#include "laplace/optimizers/lbfgs.hpp"
#include "laplace/optimizers/nelder_mead.hpp"
#include "laplace/optimizers/proximal_gradient.hpp"
#include "laplace/optimizers/trust_region.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace laplace::optimizers {

namespace {

template <class Opt, class Settings>
void apply_max_iterations(Opt& opt, const Settings& settings, const optimizer_limits& limits) {
  if (settings.max_iterations) {
    opt.max_iterations = *settings.max_iterations;
  } else if (limits.max_iterations) {
    opt.max_iterations = *limits.max_iterations;
  }
}

newton_optimizer<> configured(const newton_settings& settings, const optimizer_limits& limits) {
  return make_optimizer(settings, limits);
}

trust_region_optimizer<> configured(const trust_region_settings& settings, const optimizer_limits& limits) {
  trust_region_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.initial_radius = settings.initial_radius;
  opt.max_radius = settings.max_radius;
  opt.acceptance = settings.acceptance;
  return opt;
}

// A smooth_objective_interface without max_component_step(): newton_optimizer chooses its modified step at compile time from
// the presence of that member, which the interface always has and the objective behind it may not have.
struct unbounded_curvature_objective {
  using curvature_type = dense_curvature_matrix;
  smooth_objective_interface& objective;
  double value(const optimizer_point& x) { return objective.value(x); }
  double value_gradient(const optimizer_point& x, const optimizer_vector& g) { return objective.value_gradient(x, g); }
  double value_gradient_curvature(const optimizer_point& x, const optimizer_vector& g, dense_curvature_matrix& H) {
    return objective.value_gradient_curvature(x, g, H);
  }
  bool stop_requested() const { return objective.stop_requested(); }
};

bfgs_optimizer<> configured(const bfgs_settings& settings, const optimizer_limits& limits) {
  bfgs_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.line_search.sufficient_decrease = settings.sufficient_decrease;
  opt.line_search.curvature = settings.curvature;
  opt.max_skipped_updates = settings.max_skipped_updates;
  return opt;
}

lbfgs_optimizer<> configured(const lbfgs_settings& settings, const optimizer_limits& limits) {
  lbfgs_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.memory = settings.memory;
  opt.line_search.sufficient_decrease = settings.sufficient_decrease;
  opt.line_search.curvature = settings.curvature;
  return opt;
}

conjugate_gradient_optimizer<> configured(
    const conjugate_gradient_settings& settings, const optimizer_limits& limits) {
  conjugate_gradient_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.beta = settings.beta;
  opt.restart_interval = settings.restart_interval;
  opt.powell_restart = settings.powell_restart;
  opt.line_search.sufficient_decrease = settings.sufficient_decrease;
  opt.line_search.curvature = settings.curvature;
  return opt;
}

barzilai_borwein_optimizer<> configured(const barzilai_borwein_settings& settings, const optimizer_limits& limits) {
  barzilai_borwein_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.step = settings.step;
  opt.alpha_min = settings.min_step;
  opt.alpha_max = settings.max_step;
  return opt;
}

gradient_descent_optimizer<> configured(const gradient_descent_settings& settings, const optimizer_limits& limits) {
  gradient_descent_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.line_search.sufficient_decrease = settings.sufficient_decrease;
  return opt;
}

adam_optimizer<> configured(const adam_settings& settings, const optimizer_limits& limits) {
  adam_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.learning_rate = settings.learning_rate;
  opt.beta1 = settings.beta1;
  opt.beta2 = settings.beta2;
  opt.epsilon = settings.epsilon;
  return opt;
}

bundle_optimizer<> configured(const bundle_settings& settings, const optimizer_limits& limits) {
  bundle_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.initial_step = settings.initial_step;
  opt.max_bundle_size = settings.max_bundle_size;
  opt.serious_fraction = settings.serious_fraction;
  return opt;
}

nelder_mead_optimizer<> configured(const nelder_mead_settings& settings, const optimizer_limits& limits) {
  nelder_mead_optimizer<> opt;
  opt.stop_rule.absolute_tolerance = settings.tolerance.value_or(default_search_size);
  apply_max_iterations(opt, settings, limits);
  opt.initial_step = settings.initial_step;
  opt.adaptive_coefficients = settings.adaptive_coefficients;
  opt.max_restarts = settings.max_restarts;
  return opt;
}

compass_optimizer<> configured(const compass_settings& settings, const optimizer_limits& limits) {
  compass_optimizer<> opt;
  opt.stop_rule.absolute_tolerance = settings.tolerance.value_or(default_search_size);
  apply_max_iterations(opt, settings, limits);
  opt.initial_step = settings.initial_step;
  opt.expansion = settings.expansion;
  opt.contraction = settings.contraction;
  return opt;
}

brent_optimizer<> configured(const brent_settings& settings, const optimizer_limits& limits) {
  brent_optimizer<> opt;
  opt.stop_rule.absolute_tolerance = settings.tolerance.value_or(default_search_size);
  apply_max_iterations(opt, settings, limits);
  opt.initial_step = settings.initial_step;
  opt.max_expansions = settings.max_expansions;
  return opt;
}

proximal_gradient_optimizer<> configured(const proximal_gradient_settings& settings, const optimizer_limits& limits) {
  proximal_gradient_optimizer<> opt;
  opt.stop_rule.tolerance = settings.tolerance.value_or(limits.tolerance);
  apply_max_iterations(opt, settings, limits);
  opt.shrink = settings.shrink;
  opt.max_backtracks = settings.max_backtracks;
  return opt;
}

void fill_nan(const optimizer_vector& g) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < g.extent(0); ++i) g(i) = nan;
}

// Wraps a smooth_objective_interface and refuses trial points beyond max_component_step(i) from centre.
class step_bounded_objective final : public smooth_objective_interface {
 public:
  step_bounded_objective(smooth_objective_interface& base, const optimizer_point& x0)
      : objective(base), centre(x0.extent(0)) {
    for (std::size_t i = 0; i < centre.size(); ++i) centre[i] = x0(i);
  }

  double value(const optimizer_point& x) override {
    if (exceeds_bound(x)) return std::numeric_limits<double>::infinity();
    return objective.value(x);
  }

  double value_gradient(const optimizer_point& x, const optimizer_vector& g) override {
    if (exceeds_bound(x)) {
      fill_nan(g);
      return std::numeric_limits<double>::infinity();
    }
    return objective.value_gradient(x, g);
  }

  bool has_dense_curvature() const override { return objective.has_dense_curvature(); }

  double value_gradient_curvature(const optimizer_point& x, const optimizer_vector& g,
                                  dense_curvature_matrix& H) override {
    if (exceeds_bound(x)) {
      fill_nan(g);
      return std::numeric_limits<double>::infinity();
    }
    return objective.value_gradient_curvature(x, g, H);
  }

  bool has_component_steps() const override { return objective.has_component_steps(); }

  double max_component_step(int i) const override { return objective.max_component_step(i); }

  bool stop_requested() const override { return objective.stop_requested(); }

  smooth_objective_interface& objective;
  std::vector<double> centre;

 private:
  bool exceeds_bound(const optimizer_point& x) const {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < centre.size(); ++i) {
      const double limit = objective.max_component_step(static_cast<int>(i));
      // the second term is the rounding of x itself
      if (std::abs(x(i) - centre[i]) > limit * (1.0 + 1e-12) + 4.0 * eps * std::abs(centre[i])) return true;
    }
    return false;
  }
};

}  // namespace

optimizer_report run_optimizer(const smooth_optimizer_choice& choice, smooth_objective_interface& objective,
                               const optimizer_point& x0, const optimizer_limits& limits,
                               const optimizer_trace& trace) {
  return std::visit(
      [&](const auto& settings) -> optimizer_report {
        using Settings = std::decay_t<decltype(settings)>;
        if constexpr (std::is_same_v<Settings, newton_settings> || std::is_same_v<Settings, trust_region_settings>) {
          if (!objective.has_dense_curvature()) {
            throw std::invalid_argument("the optimizer " + std::string(settings.name) +
                                        " needs a dense matrix of second derivatives, which this objective does not have");
          }
        }
        if constexpr (std::is_same_v<Settings, brent_settings>) {
          if (x0.extent(0) != 1) {
            throw std::invalid_argument("the optimizer brent searches over one number, and this objective has " +
                                        std::to_string(x0.extent(0)));
          }
        }
        auto opt = configured(settings, limits);
        if constexpr (std::is_same_v<Settings, newton_settings>) {
          opt.trace = trace;
          if (objective.has_component_steps()) return opt.run(objective, x0);
          unbounded_curvature_objective unbounded{objective};
          return opt.run(unbounded, x0);
        } else {
          step_bounded_objective bounded(objective, x0);
          opt.trace = [&](const optimizer_trace_point& p) {
            for (std::size_t i = 0; i < bounded.centre.size(); ++i) bounded.centre[i] = p.point(i);
            return trace ? trace(p) : optimizer_request::proceed;
          };
          return opt.run(bounded, x0);
        }
      },
      choice);
}

optimizer_report run_optimizer(const proximal_gradient_settings& settings, kinked_objective_interface& objective,
                               const optimizer_point& x0, const optimizer_limits& limits,
                               const optimizer_trace& trace) {
  auto opt = configured(settings, limits);
  opt.trace = trace;
  return opt.run(objective, x0);
}

}  // namespace laplace::optimizers
