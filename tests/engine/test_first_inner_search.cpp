// The inner fit with an optimizer chosen at run time (engine/chosen_inner_fit.hpp): it runs first, over the coordinates that are
// not held, and Newton goes on from its end to the same point as alone.
#include <doctest/doctest.h>

#include <laplace/engine/chosen_inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace engine_test;

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  return nt;
}

template <class Objective>
double gradient_norm(Objective& objective, const lo::optimizer_point& x) {
  lo::optimizer_vector g("g", x.extent(0));
  objective.value_gradient(x, g);
  double m = 0.0;
  for (std::size_t j = 0; j < g.extent(0); ++j) m = std::max(m, std::abs(g(j)));
  return m;
}

}  // namespace

TEST_CASE("engine, first inner search: the held coordinates stay, and the end is that of Newton") {
  const auto s = gauss_spec(1000, 20, 22);
  const auto m = le::build_row_model(s, 2);
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x0[2] = -0.25, x0[3] = 0.5;
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> objective(
      m, {group_gaussian_prior(s, 0, -1, 0.5)}, {}, le::row_curvature::observed_else_expected, {2, 3});
  const auto newton = le::fit_inner(objective, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(newton.optimizer.status));
  CHECK(!newton.first_search);
  for (const lo::any_optimizer_choice& choice :
       {lo::any_optimizer_choice(lo::trust_region_settings{}), lo::any_optimizer_choice(lo::bfgs_settings{}),
        lo::any_optimizer_choice(lo::lbfgs_settings{}), lo::any_optimizer_choice(lo::conjugate_gradient_settings{}),
        lo::any_optimizer_choice(lo::nelder_mead_settings{.max_iterations = 50}),
        lo::any_optimizer_choice(lo::compass_settings{.max_iterations = 20})}) {
    CAPTURE(std::string(lo::optimizer_name(choice)));
    const le::inner_optimizer_options options{choice, {}};
    const auto r = le::fit_inner_with(objective, point(x0), tight(), &options);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    REQUIRE(r.first_search);
    CHECK(r.first_search->value <= objective.value(point(x0)));
    for (const auto& end : {r.optimizer.point, r.first_search->point}) {
      CHECK(end(2) == -0.25);
      CHECK(end(3) == 0.5);
    }
    CHECK(gradient_norm(objective, r.optimizer.point) <= 1e-10);
    for (std::size_t j = 0; j < x0.size(); ++j) CHECK(std::abs(r.optimizer.point(j) - newton.optimizer.point(j)) <= 1e-7);
    // the kernels of both are counted
    CHECK(r.kernels.calls[0] + r.kernels.calls[1] > newton.kernels.calls[0] + newton.kernels.calls[1]);
  }
  // Newton by name is Newton alone
  const le::inner_optimizer_options named{lo::newton_settings{}, {}};
  const auto same = le::fit_inner_with(objective, point(x0), tight(), &named);
  CHECK(!same.first_search);
  CHECK(same.optimizer.value == newton.optimizer.value);
}

TEST_CASE("engine, first inner search: a stop asked during it ends the fit") {
  const auto s = gauss_spec(1000, 20, 22);
  const auto m = le::build_row_model(s, 2);
  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> objective(m, {group_gaussian_prior(s, 0, -1, 0.5)});
  auto newton = tight();
  int calls = 0;
  newton.trace = [&](const lo::optimizer_trace_point& p) {
    CHECK(p.point.extent(0) == x0.size());
    return ++calls == 2 ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
  };
  const le::inner_optimizer_options options{lo::lbfgs_settings{}, {}};
  const auto r = le::fit_inner_with(objective, point(x0), newton, &options);
  CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
  CHECK(calls == 2);
}

TEST_CASE("engine, first inner search: one for penalties with kinks is refused without them") {
  const auto prior = group_gaussian_prior(gauss_spec(100, 5, 3), 0, -1, 0.5);
  const auto smooth = gauss_spec(100, 5, 3);
  const auto of_smooth = le::build_row_model(smooth, 2);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> objective(of_smooth, {prior});
  const le::inner_optimizer_options proximal{lo::proximal_gradient_settings{}, {}};
  const std::vector<double> start(static_cast<std::size_t>(of_smooth.n_coordinates()), 0.0);
  CHECK_THROWS_AS((void)le::fit_inner_with(objective, point(start), tight(), &proximal), std::invalid_argument);
}
