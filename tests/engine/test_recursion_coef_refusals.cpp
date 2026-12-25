// The coefficient terms a recursion refuses, their columns in the built model, the starts, and the refusal of the
// outer passes and of the marginal criterion.
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_coef_models.hpp"

#include <functional>

using namespace recursion_coef_test;

namespace {

void refused(const char* what, const std::function<void(le::row_model_spec&)>& change, le::row_model_spec s) {
  change(s);
  std::string message;
  try {
    (void)le::build_row_model(s, 2, 16);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(what, ": ", message);
  CHECK(message.find(what) != std::string::npos);
}

}  // namespace

TEST_CASE("engine: coefficient terms refused by build_row_model") {
  const le::row_model_spec s = pq_coef_spec(0.0, false);
  using S = le::row_model_spec;
  refused("must name a coefficient", [](S& m) { m.reduction.recursion.coefficient_terms[0].coefficient = 3; }, s);
  refused("must name a coefficient", [](S& m) { m.reduction.recursion.coefficient_terms[0].coefficient = -1; }, s);
  refused("term covariate", [](S& m) { m.reduction.recursion.coefficient_terms[0].covariate = 2; }, s);
  refused("term covariate", [](S& m) { m.reduction.recursion.coefficient_terms[0].covariate = -2; }, s);
  refused("term slot", [](S& m) { m.reduction.recursion.coefficient_terms[0].slot = 11; }, s);
  refused("term slot", [](S& m) { m.reduction.recursion.coefficient_terms[0].slot = -1; }, s);
  refused("n_units * n_coefficient_covariates", [](S& m) { m.reduction.recursion.coefficient_covariates.pop_back(); }, s);
  refused("must be non-negative", [](S& m) { m.reduction.recursion.n_coefficient_covariates = -1; }, s);
  refused("must be finite", [](S& m) { m.reduction.recursion.coefficient_covariates[3] = std::nan(""); }, s);
  refused("a chart on a coefficient", [](S& m) {
    le::row_coordinate_chart c;
    c.kind = le::row_chart_kind::pacf_ar;
    c.slots = {6};
    m.charts = {c};
  }, s);
  refused("gas and regime2", [](S& m) { m.reduction.recursion.coefficient_terms = {{0, -1, 0}}; },
          gas_reference_spec(false));
  // a chart on coefficients without terms beside a coefficient that has them
  le::row_model_spec ok = s;
  ok.reduction.recursion.coefficient_terms = {{0, 1, 7}, {0, 0, 8}};
  le::row_coordinate_chart c;
  c.kind = le::row_chart_kind::pacf_ar;
  c.slots = {6};
  ok.charts = {c};
  CHECK(le::build_row_model(ok, 2, 16).chart_instances.size() == 1);
}

TEST_CASE("engine: coefficient terms in the built model and its starts") {
  const le::row_model_spec s = pq_coef_spec(0.0, false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  REQUIRE(m.rec.n_coefficient_terms == 3);
  const auto begin = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.coefficient_begin);
  const auto term = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.coefficient_term);
  const int expected_begin[4] = {0, 2, 2, 3};
  for (int e = 0; e < 4; ++e) CHECK(begin(e) == expected_begin[e]);
  const int expected_term[3][2] = {{1, 7}, {-1, 10}, {0, 8}};
  for (int q = 0; q < 3; ++q)
    for (int k = 0; k < 2; ++k) CHECK(term(q, k) == expected_term[q][k]);
  // every start sets kappa_1 and xi_1 on their own slots and leaves kappa_2 and the terms at zero
  const auto starts = le::row_model_start_values<recursive_distribs>(m);
  REQUIRE(starts.size() == 4);
  for (std::size_t k = 0; k < 4; ++k) {
    CHECK(starts[k][4] == le::row_recursion_start_values[k][0]);
    CHECK(starts[k][6] == le::row_recursion_start_values[k][1]);
    for (std::size_t j : {5, 7, 8, 10, 12}) CHECK(starts[k][j] == 0.0);
  }
}

TEST_CASE("engine: the outer passes and the criterion refuse coefficient terms") {
  const le::row_model_spec s = pq_coef_spec(0.0, false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const model_reference ref = read_model(reference_file, "pq_d0");
  const std::vector<double> W(static_cast<std::size_t>(m.n_coordinates()) * m.n_coordinates(), 0.0);
  CHECK_THROWS_WITH_AS(outer4_test::run_outer_tau<recursive_distribs>(m, ref.x0, W),
                       doctest::Contains("coefficient_terms"), std::invalid_argument);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 1, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  CHECK_THROWS_WITH_AS((le::laplace_marginal_criterion<recursive_distribs>(m, pen, hyper, {}, {}, ref.x0)),
                       doctest::Contains("coefficient_terms"), std::invalid_argument);
}
