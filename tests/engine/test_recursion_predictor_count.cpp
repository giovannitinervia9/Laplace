// Predictor count limits of recursive models on the vector route: build refusals above 8, dispatch refusals above a
// law's recursion_max_predictors, and the compile-time limits of the test laws.
#include "recursion_outer4_common.hpp"
#include "regime_k_common.hpp"

#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

le::row_model_spec with_predictors(le::row_model_spec spec, int R) {
  const std::vector<double> one(spec.y.size(), 1.0);
  spec.n_predictors = R;
  for (int k = 2; k < R; ++k) spec.design.push_back(le::design_column(k, one, spec.n_global++));
  spec.param_value = {0, R};
  return spec;
}

}  // namespace

TEST_CASE("engine recursion: gas_pq with 5 predictors builds and is refused by dispatch for a 4-predictor law") {
  using List = engine_test::recursive_distribs;
  const le::row_model m = le::build_row_model(
      with_predictors(engine_test::gaspq_reference_spec("p1q2_given_level", 0.0), 5),
      engine_test::held_student::n_params);
  const std::vector<double> x(static_cast<std::size_t>(m.n_coordinates()), 0.1);
  const auto message = doctest::Contains("no pass is compiled for 5 linear predictors");
  CHECK_THROWS_WITH_AS(outer4_test::run_list<List>(m, x, le::row_quantity::value), message, std::invalid_argument);
  CHECK_THROWS_WITH_AS(outer4_test::run_list<List>(m, x, le::row_quantity::observed_information), message,
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(le::recursion_path<List>(m, x), message, std::invalid_argument);
}

TEST_CASE("engine recursion: gas_pq with 9 predictors is refused when built") {
  CHECK_THROWS_WITH_AS(
      le::build_row_model(with_predictors(engine_test::gaspq_reference_spec("p1q2_given_level", 0.0), 9),
                          engine_test::held_student::n_params),
      doctest::Contains("at most 8 linear predictors"), std::invalid_argument);
}

TEST_CASE("engine recursion: compile-time recursion_max_predictors limits") {
  static_assert(le::recursion_max_predictors<engine_test::held_student> == 4);
  static_assert(le::recursion_max_predictors<ld::poisson_distrib> == 4);
  static_assert(le::recursion_max_predictors<ld::student_t1_distrib> == 6);
  static_assert(le::recursion_max_predictors<regime_test::poisson_mixture> == 5);
  static_assert(le::recursion_max_predictors<regime_k_test::poisson_mixture3> == 8);
  static_assert(le::recursion_max_predictors<regime_k_test::poisson_mixture4> == 8);
  CHECK(le::recursion_max_predictors<engine_test::held_student> == 4);
}
