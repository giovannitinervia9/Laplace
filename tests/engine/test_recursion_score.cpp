// Tests for the scaled score u = K^{-d} dl/deta_G of recursive row models:
// mpmath reference (t, gamma, poisson), d = 0 equivalence to the scaled route at d = 1e-300,
// finite differences, expected-information host twin, inner fit, scratch vs stack route,
// refusals, and generic expected information (skewnormal).
// Host code: the kernels are launched by the library's functions.
// The bodies of the per-model cases are in test_recursion_score_<distrib>.cpp, one distrib per unit, and the
// generic information case in test_recursion_score_generic.cpp.

#include "recursion_score_common.hpp"

using namespace score_test;

TEST_CASE("engine: recursion scaled score against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  score_reference_map ref;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    if (c[2] != "x0") ref[{c[0], c[1], c[2], std::stoi(c[3]), std::stoi(c[4])}] = v;
  }
  run_score_case(score_case::mpmath, &ref);
}

TEST_CASE("engine: recursion scaled score at d = 0 equals the unscaled route") {
  run_score_case(score_case::d0);
}

TEST_CASE("engine: recursion scaled score gradient against differences") {
  run_score_case(score_case::gradient);
}

TEST_CASE("engine: recursion scaled score observed information against differences") {
  run_score_case(score_case::observed);
}

TEST_CASE("engine: recursion scaled score expected information against a host twin") {
  run_score_case(score_case::expected);
}

TEST_CASE("engine: recursion scaled score inner fit") {
  run_score_case(score_case::fit);
}

TEST_CASE("engine: recursion scaled score scratch route equals stack route") {
  run_score_case(score_case::scratch);
}

TEST_CASE("engine: recursion scaled score refusals") {
  {
    auto s = score_reference_spec("t", std::numeric_limits<double>::quiet_NaN());
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = score_reference_spec("t", std::numeric_limits<double>::infinity());
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
    std::vector<double> x = read_score_x0("t");
    x[2] = 800.0;
    const auto v = run_list<recursive_distribs>(m, x, le::row_quantity::value);
    CHECK(std::isinf(v.value));
    CHECK(v.value > 0.0);
  }
}
