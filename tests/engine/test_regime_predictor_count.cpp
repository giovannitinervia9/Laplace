// The number of linear predictors of a hidden Markov chain on the vector route: two states take at most 4, and a
// dispatch that has no pass for the model's number refuses instead of running another one.
#include "recursion_outer4_common.hpp"
#include "regime_k_common.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/inner_fit.hpp>

using namespace regime_k_test;

namespace {

// Two Gaussian states, a location and a log-scale each: predictors 0, 1 the locations, 2 the state, 3, 4 the
// log-scales. Coordinates: the four intercepts, then gamma_01 and gamma_10.
le::row_model_spec two_state_gaussian_spec() {
  const regime_data d = read_data("engine_regime_inner_data.csv");
  const std::vector<double> one(d.y.size(), 1.0);
  le::row_model_spec m;
  m.n_predictors = 5;
  m.y = d.y;
  m.n_global = 6;
  m.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(3, one, 2),
              le::design_column(4, one, 3)};
  m.nodes = {engine_test::link_node(3), engine_test::link_node(4)};  // values 5, 6
  m.distrib_instance = le::make_row_distrib_instance(ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>{});
  m.param_value = {0, 5, 1, 6, 2};
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = 2;
  r.filtered_predictors = {2};
  r.step_slot = {4, 5};
  return m;
}

}  // namespace

TEST_CASE("engine regime: two states with 5 linear predictors are refused") {
  CHECK_THROWS_WITH_AS(le::build_row_model(two_state_gaussian_spec(), 5),
                       doctest::Contains("at most 4 linear predictors with two states"), std::invalid_argument);
}

TEST_CASE("engine regime: a number of predictors without a compiled pass is refused by every dispatch") {
  using List = regime_test::regime_distribs;
  le::row_model m = le::build_row_model(regime2_vector_spec(), regime_test::poisson_mixture::n_params);
  const int N = m.n_coordinates();
  const std::vector<double> x(static_cast<std::size_t>(N), 0.1);
  m.view.R = 5;  // what the check of build_row_model() keeps out
  const auto message = doctest::Contains("no pass is compiled for 5 linear predictors");
  CHECK_THROWS_WITH_AS(run<List>(m, x, le::row_quantity::value), message, std::invalid_argument);
  CHECK_THROWS_WITH_AS(run<List>(m, x, le::row_quantity::observed_information), message, std::invalid_argument);
  CHECK_THROWS_WITH_AS(le::recursion_path<List>(m, x), message, std::invalid_argument);
  const Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  CHECK_THROWS_WITH_AS(le::detail_recursion::recursive_vector_level_paths(m, regime_test::poisson_mixture{}, xd), message,
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(
      outer4_test::run_outer_tau<List>(m, x, std::vector<double>(static_cast<std::size_t>(N) * N, 0.0)), message,
      std::invalid_argument);
}
