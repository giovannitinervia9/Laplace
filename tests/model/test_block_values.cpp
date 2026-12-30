// The numbers of the hyperparameters of a block: the three scales, the standard deviations and correlations of every
// structure and back, and the starts.
#include "block_common.hpp"

#include <algorithm>

using namespace block_test;

namespace {

std::vector<lm::structure_description> correlations(int d) {
  std::vector<lm::structure_description> all = {lm::ar1_correlation(), lm::compound_symmetry_correlation(),
                                                lm::toeplitz_correlation(), lm::unstructured_correlation(),
                                                lm::matrix_log_correlation()};
  if (d > 2) all.push_back(lm::graph_correlation({{1, 2}, {2, 3}}));
  else all.push_back(lm::graph_correlation({{1, 2}}));
  return all;
}

// every structure but the factors, whose parameters are not a function of the matrix
std::vector<lm::structure_description> structures(int d) {
  std::vector<lm::structure_description> all = {lm::diagonal_structure(), lm::scaled_identity_structure(),
                                                lm::unstructured_structure(), lm::matrix_log_structure()};
  for (const auto& r : correlations(d))
    for (const auto& s : {r, lm::scaled_structure(r), lm::common_scale_structure(r), lm::correlation_inverse_structure(r)})
      all.push_back(s);
  return all;
}

// the scales over an inverse, for the laws whose matrix is a precision
std::vector<lm::structure_description> scaled_inverses(int d) {
  std::vector<lm::structure_description> all;
  for (const auto& r : correlations(d))
    for (const auto& s : {lm::scaled_structure(lm::correlation_inverse_structure(r)),
                          lm::common_scale_structure(lm::correlation_inverse_structure(r))})
      all.push_back(s);
  return all;
}

std::string text(const lm::structure_description& s) {
  return s.correlation.empty() ? s.name : s.name + "(" + text(s.correlation.front()) + ")";
}

double largest(const lm::block_covariance& a, const lm::block_covariance& b) {
  double worst = 0.0;
  for (std::size_t k = 0; k < a.sd.size(); ++k) worst = std::fmax(worst, std::fabs(a.sd[k] / b.sd[k] - 1.0));
  for (std::size_t k = 0; k < a.correlation.size(); ++k)
    worst = std::fmax(worst, std::fabs(a.correlation[k] - b.correlation[k]));
  return worst;
}

lm::distrib_description over(const std::string& law, const lm::structure_description& s) {
  lm::distrib_description d = lm::named_distrib(law);
  d.structure = s;
  return d;
}

}  // namespace

TEST_CASE("block values: a natural value comes back from the free scale and from the number of the engine") {
  std::vector<lm::block_law_table> tables;
  for (const char* law : {"gaussian1", "gaussian2", "gaussian3", "skewnormal", "student_t1", "student_t2", "pseudohuber"})
    tables.push_back(describe(lm::named_distrib(law), 3));
  tables.push_back(describe(lm::elastic_net_law({lm::hold_value(1.0), lm::hold_value(0.5)}), 3));
  tables.push_back(describe(lm::scad_law({lm::hold_value(1.0), lm::hold_value(3.7)}), 3));
  tables.push_back(describe(lm::mcp_law({lm::hold_value(1.0), lm::hold_value(3.0)}), 3));
  tables.push_back(describe(lm::quadratic_law("S"), 3));
  tables.push_back(describe(lm::mvgaussian_distrib(lm::known_precision("K")), 3));
  for (const auto& s : structures(3)) tables.push_back(describe(over("mvgaussian", s), 3));
  double worst = 0.0, worst_engine = 0.0;
  for (const auto& t : tables)
    for (const auto& h : t.hyperparameters)
      for (const double u : {-2.0, -0.3, 0.0, 0.4, 3.0}) {
        const double v = lm::hyperparameter_natural_value(h, u);
        CHECK(v > h.lower);
        CHECK(v < h.upper);
        const double back = lm::hyperparameter_natural_value(h, lm::hyperparameter_free_value(h, v));
        worst = std::fmax(worst, std::fabs(back - v) / std::fmax(std::fabs(v), 1e-3));
        // the engine reaches the same number from the outer coordinate and from the held value
        const double from_outer = lm::engine_hyperparameter(h).map.inverse(u), held = lm::hyperparameter_engine_value(h, v);
        worst_engine = std::fmax(worst_engine, std::fabs(held - from_outer) / std::fmax(1.0, std::fabs(held)));
      }
  print_error("natural -> free -> natural", worst);
  print_error("engine value, held against outer", worst_engine);
  CHECK(worst <= 2e-15);         // 3.8e-16 measured
  CHECK(worst_engine <= 2e-14);  // 4.3e-15 measured
}

TEST_CASE("block values: standard deviations and correlations of every structure, and back") {
  double worst = 0.0;
  for (const int d : {2, 3, 4})
    for (const std::string law : {"mvgaussian", "mvgaussian2"}) {
      auto all = structures(d);
      if (law == "mvgaussian2")
        for (const auto& s : scaled_inverses(d)) all.push_back(s);
      for (const auto& s : all) {
        const auto t = describe(over(law, s), d);
        const auto free = some_free(t.hyperparameters.size());
        const auto c = lm::covariance_of_block(t, free);
        std::vector<double> back(free.size(), 0.0);
        lm::set_block_covariance(t, c, back);
        const double error = largest(lm::covariance_of_block(t, back), c);
        if (!(error <= 1e-14)) print_error(law + " " + text(s) + " " + std::to_string(d), error);
        INFO(law, " ", text(s), " ", d, " ", error);
        CHECK(error <= 1e-14);  // 1.6e-15 measured
        worst = std::fmax(worst, error);
      }
    }
  print_error("covariance -> free -> covariance", worst);
}

TEST_CASE("block values: the scales over an inverse are the standard deviations") {
  const std::vector<double> sd = {500.0, 0.005, 2.0};
  double worst = 0.0;
  for (const auto& r : correlations(3)) {
    CAPTURE(r.name);
    const auto t = describe(over("mvgaussian2", lm::scaled_structure(lm::correlation_inverse_structure(r))), 3);
    auto free = some_free(t.hyperparameters.size());
    for (std::size_t k = 0; k < 3; ++k) free[k] = lm::hyperparameter_free_value(t.hyperparameters[k], sd[k]);
    const auto c = lm::covariance_of_block(t, free);
    std::vector<double> back(free.size(), 0.0);
    lm::set_block_covariance(t, c, back);
    const auto again = lm::covariance_of_block(t, back);
    for (std::size_t k = 0; k < 3; ++k) {
      worst = std::fmax(worst, std::fmax(std::fabs(c.sd[k] / sd[k] - 1.0), std::fabs(again.sd[k] / sd[k] - 1.0)));
      CHECK(c.sd[k] == doctest::Approx(sd[k]).epsilon(1e-12));
      CHECK(again.sd[k] == doctest::Approx(sd[k]).epsilon(1e-12));
    }
  }
  print_error("scales over an inverse, standard deviations", worst);
  const auto one = describe(
      over("mvgaussian2", lm::scaled_structure(lm::correlation_inverse_structure(lm::ar1_correlation()))), 1);
  REQUIRE(one.hyperparameters.size() == 1);
  const auto c = lm::covariance_of_block(one, {lm::hyperparameter_free_value(one.hyperparameters[0], 1.7)});
  CHECK(c.sd[0] == doctest::Approx(1.7).epsilon(1e-13));
}

TEST_CASE("block values: the hyperparameters mean what they are called") {
  const std::vector<double> sd = {0.5, 2.0, 1.25};
  for (const auto& r : correlations(3)) {
    CAPTURE(r.name);
    const auto t = describe(over("mvgaussian", lm::scaled_structure(r)), 3);
    auto free = some_free(t.hyperparameters.size());
    for (std::size_t k = 0; k < 3; ++k) {
      CHECK(t.hyperparameters[k].name == "sd[" + t.coordinates[k] + "]");
      free[k] = lm::hyperparameter_free_value(t.hyperparameters[k], sd[k]);
    }
    const auto c = lm::covariance_of_block(t, free);
    for (std::size_t k = 0; k < 3; ++k) CHECK(c.sd[k] == doctest::Approx(sd[k]).epsilon(1e-13));
  }
  // two coordinates: every correlation has one parameter, which is the correlation itself
  for (const auto& r : correlations(2)) {
    CAPTURE(r.name);
    const auto t = describe(over("mvgaussian", lm::common_scale_structure(r)), 2);
    REQUIRE(t.hyperparameters.size() == 2);
    CHECK(t.hyperparameters[0].name == "sd");
    CHECK(t.hyperparameters[1].name == "correlation");
    const auto c = lm::covariance_of_block(
        t, {lm::hyperparameter_free_value(t.hyperparameters[0], 1.7), lm::hyperparameter_free_value(t.hyperparameters[1], -0.6)});
    CHECK(c.sd[1] == doctest::Approx(1.7).epsilon(1e-13));
    CHECK(c.correlation[1] == doctest::Approx(-0.6).epsilon(1e-13));
  }
  const auto equal = describe(over("mvgaussian", lm::compound_symmetry_correlation()), 4);
  const auto c = lm::covariance_of_block(equal, {lm::hyperparameter_free_value(equal.hyperparameters[0], 0.3)});
  CHECK(c.correlation[1] == doctest::Approx(0.3).epsilon(1e-13));
  // the precision forms: with a diagonal matrix the root of the precision is the inverse of the standard deviation
  const auto precision = describe(over("mvgaussian2", lm::diagonal_structure()), 2);
  CHECK(precision.hyperparameters[0].name == "root_precision[a]");
  CHECK(lm::covariance_of_block(precision, {std::log(4.0), 0.0}).sd[0] == doctest::Approx(0.25).epsilon(1e-13));
}

TEST_CASE("block values: the standard deviations of a power exponential count its shape") {
  lm::distrib_description law = over("mvpowerexp", lm::diagonal_structure());
  law.hold("sd", 1.0).hold("beta", 0.5);
  const auto t = describe(law, 1);
  // one coordinate with beta = 1/2: density proportional to exp(-|y| / 2), whose standard deviation is 2 sqrt(2)
  auto free = lm::block_start_values(t, {1.0});
  CHECK(lm::covariance_of_block(t, free).sd[0] == doctest::Approx(2.0 * std::sqrt(2.0)).epsilon(1e-13));
  lm::set_block_covariance(t, {{3.0}, {1.0}}, free);
  CHECK(lm::hyperparameter_natural_value(t.hyperparameters[1], free[1]) == doctest::Approx(0.5).epsilon(1e-14));
  CHECK(lm::covariance_of_block(t, free).sd[0] == doctest::Approx(3.0).epsilon(1e-13));
}

TEST_CASE("block values: the standard deviations of a Student t") {
  const auto t = describe(over("mvstudent", lm::diagonal_structure()), 2);
  REQUIRE(t.hyperparameters.size() == 3);
  const auto free_of = [&](double s0, double s1, double nu) {
    return std::vector<double>{lm::hyperparameter_free_value(t.hyperparameters[0], s0),
                               lm::hyperparameter_free_value(t.hyperparameters[1], s1),
                               lm::hyperparameter_free_value(t.hyperparameters[2], nu)};
  };
  const auto c = lm::covariance_of_block(t, free_of(0.5, 2.0, 5.0));
  const double factor = std::sqrt(5.0 / 3.0);
  CHECK(c.sd[0] == doctest::Approx(0.5 * factor).epsilon(1e-15));
  CHECK(c.sd[1] == doctest::Approx(2.0 * factor).epsilon(1e-15));

  const auto infinite = lm::covariance_of_block(t, free_of(0.5, 2.0, 2.0));
  CHECK((std::isinf(infinite.sd[0]) && infinite.sd[0] > 0.0));
  CHECK((std::isinf(infinite.sd[1]) && infinite.sd[1] > 0.0));

  std::vector<double> back = free_of(1.0, 1.0, 5.0);
  lm::set_block_covariance(t, c, back);
  CHECK(lm::hyperparameter_natural_value(t.hyperparameters[0], back[0]) == doctest::Approx(0.5).epsilon(1e-14));
  CHECK(lm::hyperparameter_natural_value(t.hyperparameters[1], back[1]) == doctest::Approx(2.0).epsilon(1e-14));
  CHECK(lm::hyperparameter_natural_value(t.hyperparameters[2], back[2]) == doctest::Approx(5.0).epsilon(1e-14));
  CHECK(largest(lm::covariance_of_block(t, back), c) <= 1e-14);

  std::vector<double> low = free_of(0.5, 2.0, 1.5);
  try {
    lm::set_block_covariance(t, c, low);
    FAIL("not refused");
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(lm::model_error_code::not_applicable));
  }

  const auto start = lm::block_start_values(t, {0.5, 2.0});
  CHECK(lm::hyperparameter_natural_value(t.hyperparameters[2], start[2]) == doctest::Approx(5.0).epsilon(1e-15));
}

TEST_CASE("block values: the starts give the standard deviation asked for and no correlation") {
  for (const int d : {1, 3, 4})
    for (const char* law : {"mvgaussian", "mvgaussian2"}) {
      std::vector<lm::structure_description> all = {lm::factor_structure(1), lm::diagonal_structure(),
                                                    lm::scaled_identity_structure(), lm::unstructured_structure(),
                                                    lm::matrix_log_structure()};
      if (d > 1) all.push_back(lm::factor_structure(2));
      for (const auto& r : correlations(3)) {
        if (d == 1 && r.name == "graph_correlation") continue;
        all.push_back(lm::scaled_structure(r));
        all.push_back(lm::common_scale_structure(r));
      }
      for (const auto& s : all) {
        CAPTURE(law);
        CAPTURE(text(s));
        CAPTURE(d);
        const auto t = describe(over(law, s), d);
        const auto c = lm::covariance_of_block(t, lm::block_start_values(t, std::vector<double>(t.coordinates.size(), 0.4)));
        for (std::size_t i = 0; i < c.sd.size(); ++i) {
          CHECK(c.sd[i] == doctest::Approx(0.4).epsilon(1e-13));
          for (std::size_t j = 0; j < i; ++j) CHECK(std::fabs(c.correlation[i * c.sd.size() + j]) < 1e-14);
        }
      }
    }
  const auto start = [](const lm::distrib_description& law, std::size_t k, const std::vector<double>& ratios = {}) {
    const auto t = describe(law, 3);
    return lm::hyperparameter_natural_value(t.hyperparameters[k], lm::block_start_values(t, {0.4, 0.4, 0.4}, ratios)[k]);
  };
  CHECK(start(lm::ridge_law(), 0) == doctest::Approx(0.4));
  CHECK(start(lm::named_distrib("gaussian2"), 0) == doctest::Approx(0.16));
  CHECK(start(lm::named_distrib("gaussian3"), 0) == doctest::Approx(6.25));
  CHECK(start(lm::named_distrib("student_t2"), 0) == doctest::Approx(0.4));
  CHECK(start(lm::named_distrib("student_t2"), 1) == doctest::Approx(5.0));
  CHECK(start(lm::named_distrib("skewnormal"), 1) == doctest::Approx(0.0));
  CHECK(start(lm::mvgaussian_distrib(lm::known_precision("K")), 0) == doctest::Approx(0.4));
  CHECK(start(lm::mvgaussian_distrib(lm::random_walk_structure(1)), 0) == doctest::Approx(0.4));
  CHECK(start(lm::quadratic_law("S"), 0, {12.5}) == doctest::Approx(12.5));
  CHECK(start(lm::lasso_law({.lambda = lm::hold_value(3.0)}), 0) == doctest::Approx(3.0));
  CHECK(start(lm::lasso_law({.lambda = lm::candidate_values({2.0, 1.0})}), 0) == doctest::Approx(2.0));
  CHECK(start(lm::lasso_law({.lambda = lm::candidate_values(lm::log_grid(0.1, 10.0, 5))}), 0) == doctest::Approx(0.1));
}

TEST_CASE("block values: the derivative of the natural value in the free coordinate") {
  std::vector<lm::block_law_table> tables;
  for (const char* law : {"gaussian1", "skewnormal", "student_t2"}) tables.push_back(describe(lm::named_distrib(law), 3));
  tables.push_back(describe(lm::elastic_net_law({lm::hold_value(1.0), lm::hold_value(0.5)}), 3));
  tables.push_back(describe(lm::scad_law({lm::hold_value(1.0), lm::hold_value(3.7)}), 3));
  tables.push_back(describe(over("mvgaussian", lm::scaled_structure(lm::ar1_correlation())), 3));
  tables.push_back(describe(over("mvgaussian", lm::unstructured_structure()), 3));
  tables.push_back(describe(lm::mvgaussian_distrib(lm::known_precision("K")), 3));
  double worst = 0.0;
  for (const auto& t : tables)
    for (const auto& h : t.hyperparameters)
      for (const double u : {-2.0, -0.3, 0.0, 0.4, 3.0}) {
        const auto value = [&](double x) { return lm::hyperparameter_natural_value(h, x); };
        const auto central = [&](double e) { return (value(u + e) - value(u - e)) / (2.0 * e); };
        const double reference = (4.0 * central(1e-3) - central(2e-3)) / 3.0;  // error of order 4 in the step
        const double error = std::fabs(lm::hyperparameter_natural_derivative(h, u) / reference - 1.0);
        INFO(h.name, " ", u, " ", error);
        CHECK(error <= 1e-10);
        worst = std::fmax(worst, error);
      }
  print_error("natural derivative against differences", worst);
}

TEST_CASE("block values: the starts take a standard deviation per coordinate") {
  // an intercept and a slope of very different units: the variances are 1e10 apart
  const std::vector<double> sd = {500.0, 0.005, 2.0};
  const double common = std::sqrt((500.0 * 500.0 + 0.005 * 0.005 + 4.0) / 3.0);
  double worst = 0.0;
  const auto check = [&](const std::string& law, const lm::structure_description& s, const std::vector<double>& expected) {
    const auto t = describe(over(law, s), 3);
    const auto c = lm::covariance_of_block(t, lm::block_start_values(t, sd));
    for (std::size_t i = 0; i < 3; ++i) {
      const double error = std::fabs(c.sd[i] / expected[i] - 1.0);
      INFO(law, " ", text(s), " ", i, " ", error);
      CHECK(error <= 1e-13);
      worst = std::fmax(worst, error);
      for (std::size_t j = 0; j < i; ++j) CHECK(std::fabs(c.correlation[i * 3 + j]) < 1e-13);
    }
  };
  for (const char* law : {"mvgaussian", "mvgaussian2"}) {
    for (const auto& s : {lm::diagonal_structure(), lm::unstructured_structure(), lm::matrix_log_structure(),
                          lm::factor_structure(1), lm::factor_structure(2)})
      check(law, s, sd);
    for (const auto& r : correlations(3)) {
      check(law, lm::scaled_structure(r), sd);
      check(law, lm::common_scale_structure(r), {common, common, common});
      check(law, r, {1.0, 1.0, 1.0});
      if (std::string(law) == "mvgaussian2") {
        check(law, lm::scaled_structure(lm::correlation_inverse_structure(r)), sd);
        check(law, lm::common_scale_structure(lm::correlation_inverse_structure(r)), {common, common, common});
      }
    }
    check(law, lm::scaled_identity_structure(), {common, common, common});
  }
  print_error("start, a standard deviation per coordinate", worst);

  const auto natural = [&](const lm::block_law_table& t) {
    std::vector<double> v;
    const auto free = lm::block_start_values(t, sd);
    for (std::size_t k = 0; k < free.size(); ++k)
      v.push_back(lm::hyperparameter_natural_value(t.hyperparameters[k], free[k]));
    return v;
  };
  // one law for all the coefficients has the root mean square, of the coefficients times their weights
  CHECK(natural(describe(lm::ridge_law(), 3))[0] == doctest::Approx(common).epsilon(1e-13));
  CHECK(natural(describe(lm::mvgaussian_distrib(lm::known_precision("K")), 3))[0] == doctest::Approx(common).epsilon(1e-13));
  CHECK(natural(describe(lm::ridge_law(), 3, 0, {0.002, 200.0, 0.5}))[0] == doctest::Approx(1.0).epsilon(1e-13));
  // one law per coordinate has its own
  const auto each = natural(lm::describe_block_law(
      {{lm::ridge_law(), lm::named_distrib("gaussian2"), lm::ridge_law()}, labels(3), 0, {1.0, 1.0, 3.0}}));
  CHECK(each[0] == doctest::Approx(500.0).epsilon(1e-13));
  CHECK(each[1] == doctest::Approx(0.005 * 0.005).epsilon(1e-13));
  CHECK(each[2] == doctest::Approx(6.0).epsilon(1e-13));
}
