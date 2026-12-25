// The derivative of the inner curvature along the criterion (laplace_marginal_criterion::curvature_derivative()) on
// score-driven recursions, one of them with its coefficients on the stationary chart, against differences over refits.
// Host code: the kernels are launched by the library's functions.

#include "recursion_models.hpp"
#include "curvature_derivative_checks.hpp"

namespace {

using namespace engine_test;
using namespace curvature_derivative_test;
using criterion = le::laplace_marginal_criterion<recursive_distribs>;

void check_recursion(const std::string& what, const le::row_model& m, const std::vector<le::penalty_term>& pen, int outer,
                     const std::vector<double>& u, const std::vector<double>& x0, bool silent) {
  auto make = [&](const std::vector<double>& x) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{outer},
                                         std::vector<int>{}, x, tight());
    c->set_recursion_starts(false);
    return c;
  };
  auto crit = make(x0);
  REQUIRE(std::isfinite(crit->value(vec(u))));
  check_differences(what, *crit, u, 1e-3, make);
  if (silent) check_asked_against_silent(what, u, make, x0);
}

}  // namespace

TEST_CASE("curvature derivative: a recursion with group effects") {
  std::vector<double> truth;
  const auto s = gas_simulated_spec(10, 60, true, 1, &truth, false);
  check_recursion("recursion", le::build_row_model(s, 2, 16), {group_gaussian_prior(s, 0, 0, 1.0)}, 2, {std::log(0.3), -0.2},
                  truth, true);
}

TEST_CASE("curvature derivative: a recursion on the stationary chart") {
  std::vector<double> truth;
  auto s = gaspq_simulated_spec(8, 60, 1, 2, 1, false, 3, &truth);
  const auto& step = s.reduction.recursion.step_slot;
  s.charts.push_back({le::row_chart_kind::pacf_ar, {step[1], step[2]}});
  // partial autocorrelations of the coefficients on their free scale: xi_2 = p_2, xi_1 = p_1 (1 - p_2)
  const double p2 = truth[static_cast<std::size_t>(step[2])], p1 = truth[static_cast<std::size_t>(step[1])] / (1.0 - p2);
  truth[static_cast<std::size_t>(step[1])] = std::atanh(p1), truth[static_cast<std::size_t>(step[2])] = std::atanh(p2);
  const auto m = le::build_row_model(s, 2, 16);
  truth.resize(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  check_recursion("stationary chart", m, {group_gaussian_prior(s, 0, 0, 1.0)}, step[1],
                  {std::log(0.3), truth[static_cast<std::size_t>(step[1])]}, truth, false);
}
