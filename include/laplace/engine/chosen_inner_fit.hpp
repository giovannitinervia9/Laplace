#pragma once

// The inner fit with an optimizer chosen at run time: that optimizer runs first, and the Newton fit of fit_inner() starts
// where it ended.

#include <laplace/engine/inner_fit.hpp>
#include <laplace/optimizers/chosen_optimizer.hpp>

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_inner_fit
 * \brief The optimizer that runs before the Newton fit of the inner objective.
 * \see fit_inner_with(), laplace_marginal_criterion::set_inner_optimizer(), \ref engine
 */
struct inner_optimizer_options {
  optimizers::any_optimizer_choice choice;  ///< the optimizer and its settings
  optimizers::optimizer_limits limits;      ///< the tolerance and the iterations where `choice` leaves them unset
};

namespace detail_chosen_inner {

// An objective as a function of its coordinates that are not held (`is_held(j)`; all of them without that member), so that a
// method that reads no gradient does not move the others.
template <class Objective>
class free_coordinates_objective final : public optimizers::smooth_objective_interface {
 public:
  free_coordinates_objective(Objective& objective, const optimizers::optimizer_point& x0)
      : objective_(objective), x_("laplace::engine::free_coordinates::x", x0.extent(0)),
        g_("laplace::engine::free_coordinates::g", x0.extent(0)) {
    Kokkos::deep_copy(x_, x0);
    for (int j = 0; j < static_cast<int>(x0.extent(0)); ++j) {
      if constexpr (requires { objective.is_held(j); }) {
        if (objective.is_held(j)) continue;
      }
      free_.push_back(j);
    }
  }
  int size() const { return static_cast<int>(free_.size()); }
  optimizers::optimizer_vector free_part(const optimizers::optimizer_point& x) const {
    optimizers::optimizer_vector w("laplace::engine::free_coordinates::w", free_.size());
    for (int k = 0; k < size(); ++k) w(k) = x(free_[static_cast<std::size_t>(k)]);
    return w;
  }
  // every coordinate, with the free ones at w; valid until the next call
  const optimizers::optimizer_vector& whole(const optimizers::optimizer_point& w) {
    for (int k = 0; k < size(); ++k) x_(free_[static_cast<std::size_t>(k)]) = w(k);
    return x_;
  }

  double value(const optimizers::optimizer_point& w) override { return objective_.value(whole(w)); }
  double value_gradient(const optimizers::optimizer_point& w, const optimizers::optimizer_vector& g) override {
    const double f = objective_.value_gradient(whole(w), g_);
    for (int k = 0; k < size(); ++k) g(k) = g_(free_[static_cast<std::size_t>(k)]);
    return f;
  }
  bool has_dense_curvature() const override { return true; }
  double value_gradient_curvature(const optimizers::optimizer_point& w, const optimizers::optimizer_vector& g,
                                  optimizers::dense_curvature_matrix& H) override {
    const int n = static_cast<int>(x_.extent(0));
    if (!full_) full_.emplace("laplace::engine::free_coordinates::H", n, n);
    const double f = objective_.value_gradient_curvature(whole(w), g_, *full_);
    for (int k = 0; k < size(); ++k) g(k) = g_(free_[static_cast<std::size_t>(k)]);
    if constexpr (std::is_same_v<typename Objective::curvature_type, optimizers::sparse_curvature_matrix>) {  // the lower triangle, column by column
      std::vector<int> place(static_cast<std::size_t>(n), -1);
      for (int k = 0; k < size(); ++k) place[static_cast<std::size_t>(free_[static_cast<std::size_t>(k)])] = k;
      for (int c = 0; c < size(); ++c)
        for (int r = 0; r < size(); ++r) H(r, c) = 0.0;
      for (int c = 0; c < n; ++c) {
        const int at = place[static_cast<std::size_t>(c)];
        if (at < 0) continue;
        for (int q = full_->col_ptr[static_cast<std::size_t>(c)]; q < full_->col_ptr[static_cast<std::size_t>(c) + 1]; ++q) {
          const int row = place[static_cast<std::size_t>(full_->row_idx[static_cast<std::size_t>(q)])];
          if (row >= 0) H(row, at) = H(at, row) = full_->values[static_cast<std::size_t>(q)];
        }
      }
    } else {
      for (int c = 0; c < size(); ++c)
        for (int r = 0; r < size(); ++r)
          H(r, c) = (*full_)(free_[static_cast<std::size_t>(r)], free_[static_cast<std::size_t>(c)]);
    }
    return f;
  }
  bool has_component_steps() const override { return optimizers::component_step_objective<Objective>; }
  double max_component_step(int k) const override {
    if constexpr (optimizers::component_step_objective<Objective>)
      return objective_.max_component_step(free_[static_cast<std::size_t>(k)]);
    else
      return std::numeric_limits<double>::infinity();
  }
  bool stop_requested() const override { return optimizers::detail::stop_requested(objective_); }

 private:
  Objective& objective_;
  optimizers::optimizer_vector x_, g_;
  std::optional<typename Objective::curvature_type> full_;
  std::vector<int> free_;
};

inline optimizers::optimizer_vector copy_of(const optimizers::optimizer_point& x) {
  optimizers::optimizer_vector out("laplace::engine::chosen_inner_fit::x", x.extent(0));
  Kokkos::deep_copy(out, x);
  return out;
}

// A search over the coordinates that are not held. `trace` and the report have every coordinate at their points; the
// gradients are those of the free ones. With no free coordinate the start is the end, and nothing is evaluated but its value.
template <class Objective>
optimizers::optimizer_report search_free_coordinates(const optimizers::smooth_optimizer_choice& choice, Objective& objective,
                                                     const optimizers::optimizer_point& x0,
                                                     const optimizers::optimizer_limits& limits,
                                                     const optimizers::optimizer_trace& trace) {
  using namespace optimizers;
  free_coordinates_objective<Objective> view(objective, x0);
  if (view.size() == 0) {
    optimizer_report r;
    r.point = copy_of(x0);
    r.value = objective.value(x0), r.value_evaluations = 1;
    r.status = std::isfinite(r.value) ? optimizer_status::converged : optimizer_status::start_not_admissible;
    r.decrement = 0.0;
    return r;
  }
  optimizer_trace whole;
  if (trace)
    whole = [&](const optimizer_trace_point& p) {
      optimizer_trace_point q = p;
      q.point = copy_of(view.whole(p.point));
      return trace(q);
    };
  optimizer_report r = run_optimizer(choice, view, view.free_part(x0), limits, whole);
  r.point = copy_of(view.whole(r.point));
  return r;
}

}  // namespace detail_chosen_inner

/**
 * \ingroup engine_inner_fit
 * \brief The inner fit with the optimizer of `options` first, and then fit_inner() from the point where it ended.
 *
 * Nothing runs first when `options` is null or holds Newton (proximal Newton for an objective with kinks): `newton` is then
 * the whole fit, and the caller has given it the settings (optimizers::make_optimizer()). Otherwise the chosen optimizer
 * moves the coordinates that are not held, and Newton ends the fit: it has `newton`'s own rule, budget and polishing step,
 * and makes no iteration where its rule holds already. Where the first search found no finite value Newton starts from `x0`.
 *
 * In the report `first_search` is the report of the chosen optimizer, whose gradient has the coordinates that are not held
 * (all of them with kinks), `optimizer` that of Newton, and `kernels` counts both. The trace of `newton` is called by both searches,
 * with every coordinate; a stop asked during the first is the status of the fit, and Newton does not run.
 *
 * Throws `std::invalid_argument` when the optimizer does not fit the objective. With kinks the value and the gradient of
 * the objective are those of the smooth part, and a method for smooth functions would leave out the penalty with kinks.
 *
 * \tparam Objective row_model_objective or row_model_composite_objective.
 * \tparam Newton Newton optimizer, proximal Newton for the composite objective.
 * \param objective Inner objective.
 * \param x0 Start, of every coordinate.
 * \param newton Options of the Newton fit that ends the search.
 * \param options The chosen optimizer; null for none.
 * \return The report of the fit.
 * \see fit_inner(), optimizers::any_optimizer_choice, \ref engine
 */
template <class Objective, class Newton>
inner_fit_report fit_inner_with(Objective& objective, const optimizers::optimizer_point& x0, const Newton& newton,
                                const inner_optimizer_options* options) {
  using namespace optimizers;
  constexpr bool kinked = detail_inner_polish::is_row_model_composite_objective<Objective>::value;
  if (options == nullptr) return fit_inner(objective, x0, newton);
  const any_optimizer_choice& choice = options->choice;
  const std::optional<smooth_optimizer_choice> smooth = smooth_choice_of(choice);
  const std::string name(optimizer_name(choice));
  if (kinked && smooth)
    throw std::invalid_argument("fit_inner_with: the optimizer " + name + " would leave out the penalty with kinks; "
                                "proximal_newton and proximal_gradient can be used");
  if (!kinked && !smooth)
    throw std::invalid_argument("fit_inner_with: the optimizer " + name + " is for an objective with a penalty with kinks");
  if (std::holds_alternative<newton_settings>(choice) || std::holds_alternative<proximal_newton_settings>(choice))
    return fit_inner(objective, x0, newton);

  if (static_cast<int>(x0.extent(0)) != detail_inner_start::model_access::of(objective).n_coordinates())
    return fit_inner(objective, x0, newton);  // which refuses it
  objective.reset_counts();
  optimizer_report first;
  if constexpr (kinked) {
    kinked_objective_view<Objective> view(objective);
    first = run_optimizer(std::get<proximal_gradient_settings>(choice), view, x0, options->limits, newton.trace);
  } else {
    first = detail_chosen_inner::search_free_coordinates(*smooth, objective, x0, options->limits, newton.trace);
  }
  const optimizer_vector from = detail_chosen_inner::copy_of(std::isfinite(first.value) ? optimizer_point(first.point) : x0);
  const row_kernel_counts of_first = objective.counts();
  inner_fit_report r;
  if (first.status == optimizer_status::stopped_by_request) {
    r.optimizer = first;
    r.optimizer.point = from;
    r.optimizer.gradient = {};
    r.kernels = of_first;
  } else {
    r = fit_inner(objective, from, newton);
    r.kernels += of_first;
  }
  r.first_search = std::move(first);
  return r;
}

}  // namespace laplace::engine
