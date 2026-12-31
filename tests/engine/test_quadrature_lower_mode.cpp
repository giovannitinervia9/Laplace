// quadrature_criterion::groups_at_a_lower_mode() on groups whose effect has two modes: one of them held at the lower one.
#include "quadrature_common.hpp"

using namespace quadrature_test;

// Three rows of 0 and 1 with the cauchit link at b - 30, b + 30 and b + 30, the first of them 1: the integrand has a mode at a
// positive effect, which the first row asks for, and a higher one at a negative effect, for the other two.
TEST_CASE("engine quadrature: a group at its lower mode") {
  using list = le::distrib_list<ld::bernoulli_distrib, ld::gaussian1_distrib>;
  const std::vector<std::vector<double>> y = {{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}}, x = {{-1.0, 1.0, 1.0}, {-1.0, 1.0, 1.0}};
  const auto spec = one_predictor_spec(0, cauchit_link(), 1, y, x);
  const auto model = le::build_row_model(spec, 1, 7);
  const std::vector<double> u = {std::log(40.0), 0.0, 30.0};
  const auto evaluate = [&](std::vector<double> x0, std::vector<double>* higher, std::vector<double>* mode) {
    auto setup = build_penalty(spec, {margin_law::gaussian}, coupling_kind::separate, true);
    le::quadrature_criterion<list> c(model, std::move(setup.penalties), std::move(setup.hyper), {0, 1}, {}, std::move(x0), tight());
    c.integrate_by_points(std::move(setup.effects), 15);
    const double v = c.value(vec(u));
    *mode = c.inner_point();
    return std::pair{v, c.groups_at_a_lower_mode(higher)};
  };
  std::vector<double> higher, mode, again;
  const auto [at_lower, count] = evaluate({0.0, 30.0, 35.0, -35.0}, &higher, &mode);
  MESSAGE("effects ", mode[2], " and ", mode[3], ", V ", at_lower);
  CHECK(mode[2] > 0.0);
  CHECK(mode[3] < 0.0);
  CHECK(count == 1);
  REQUIRE(higher.size() == mode.size());
  CHECK(higher[2] < 0.0);
  CHECK(higher[3] == mode[3]);  // the group at its higher mode is left where it is
  const auto [at_higher, none] = evaluate(higher, nullptr, &again);
  MESSAGE("effects ", again[2], " and ", again[3], ", V ", at_higher);
  CHECK(none == 0);
  CHECK(std::abs(again[2] - again[3]) < 1e-9);
  CHECK(at_higher < at_lower);
}
