// Inner-fit tests from nonlinear_start_values() on Poisson, Gamma, and Gaussian log-sigma models.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/nonlinear_start.hpp>

#include "nonlinear_start_cases.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace nonlinear_start_test;

// Largest difference measured on gcc: 1.2e-13.
constexpr double bound_fit = 1e-9;

lo::optimizer_vector to_point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> fit_newton() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-12;
  return nt;
}

void run_law_suite(const char* label, nl_response_law law) {
  const auto& table = le::nonlinear_model_table();
  REQUIRE(table.size() == 12);
  for (const auto& entry : table) {
    const auto c = make_case(entry.kind, law);
    const auto m = le::build_row_model(c.spec, c.n_params);
    const auto starts = le::nonlinear_start_values<nl_distribs>(m, c.spec, c.curve);
    REQUIRE(!starts.empty());

    le::row_model_objective<nl_distribs> obj(m, c.penalties, {}, le::row_curvature::observed_else_expected);
    const auto nt = fit_newton();
    const auto r_starts = le::fit_inner_from_starts(obj, starts, nt);
    const auto r_truth = le::fit_inner(obj, to_point(c.x_true), nt);

    INFO("law: ", std::string(label), " kind: ", entry.name);
    CHECK(lo::optimizer_succeeded(r_starts.optimizer.status));
    CHECK(lo::optimizer_succeeded(r_truth.optimizer.status));
    const double diff = r_starts.optimizer.value - r_truth.optimizer.value;
    std::printf("MEASURE %s %s %.6g %d\n", label, entry.name.c_str(), diff, r_starts.optimizer.iterations);
    CHECK(diff <= bound_fit);
  }
}

}  // namespace

TEST_CASE("nonlinear start fit: poisson 12 table curves") {
  run_law_suite("poisson", nl_response_law::poisson);
}

TEST_CASE("nonlinear start fit: gamma1 12 table curves") {
  run_law_suite("gamma1", nl_response_law::gamma1);
}

TEST_CASE("nonlinear start fit: gaussian log sigma 12 table curves") {
  run_law_suite("gaussian_sigma", nl_response_law::gaussian_sigma);
}
