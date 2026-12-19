// Tests of the two routes of the recursion's outer passes: the scratch route equals the stack route,
// and the passes above the stack capacities (34 local slots, 5 directions) against differences.
// Host code: the kernels are launched by the library's functions.
// The checks run in test_recursion_outer_route_<distrib>.cpp, one distrib per unit.

#include "recursion_outer_route_common.hpp"

using namespace outer_route_test;

TEST_CASE("engine: recursion outer scratch route equals the stack route") {
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params("t"), 16);
    scratch_equals_stack_student(std::string("t d=1"), m, truth);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("poisson", 6, 40, 0.37, 31, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params("poisson"), 16);
    scratch_equals_stack_poisson(std::string("poisson d=0.37"), m, truth);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, true, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);
    scratch_equals_stack_student(std::string("crossed"), m, truth);
  }
}

TEST_CASE("engine: recursion outer with 5 directions against differences") {
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<double> x = perturbed_point(truth);
    route_differences_student(std::string("t 5 dirs"), m, x, 5, false);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, true, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);
    const std::vector<double> x = perturbed_point(truth);
    route_differences_student(std::string("crossed 5 dirs"), m, x, 5, false);
  }
}

TEST_CASE("engine: recursion outer with 34 local slots against differences") {
  std::vector<double> truth;
  le::row_model_spec s = score_simulated_spec("poisson", 6, 40, 0.37, 31, &truth);
  const int n = static_cast<int>(s.y.size());
  for (int j = 0; j < 30; ++j) {
    std::vector<double> c_j(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k)
      c_j[static_cast<std::size_t>(k)] =
          0.05 * std::sin(0.37 * static_cast<double>(j + 1) * static_cast<double>(k + 1));
    s.design.push_back(le::design_column(0, c_j, 4 + j));
  }
  s.n_global = 34;
  truth.insert(truth.end(), 30, 0.0);

  const le::row_model m = le::build_row_model(s, 1, 16);
  REQUIRE(m.view.n_local() == 34);
  const std::vector<double> x = perturbed_point(truth);
  route_differences_poisson(std::string("poisson 34 slots"), m, x, 2, true);
}
