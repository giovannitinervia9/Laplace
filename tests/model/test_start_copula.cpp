// lowered_start_values() on two Gaussian margins joined by a Gaussian copula.
#include <doctest/doctest.h>

#include "start_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/unstructured.hpp>

using namespace start_test;

namespace {

using correlation = laplace::pdmat::unstructured_corr_pdmat;
using copula = laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvgaussian1_distrib<correlation>, gaussian_law>;

le::row_model build_copula(lm::lowered_model& low) {
  static const start_operations<copula> operations;
  low.spec.distrib = 0;
  low.spec.distrib_instance = le::make_row_distrib_instance(copula(correlation(2), {0, 0}));
  le::row_model m = le::build_row_model(low.spec, 5, 8);
  le::attach_law(m, operations);
  return m;
}

lm::model_description margins(const lm::term_sum& first) {
  lm::model_description d;
  d.response({"y", "less"}, lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")},
                                               lm::unstructured_correlation()));
  d.parameter("y.mu") = first;
  return d;
}

lm::data_table two_columns() {
  lm::data_table t = curve_table();
  numbers v = column(t, "w");
  for (double& x : v) x = 3.0 - 2.0 * x;
  t.add_column("less", std::move(v));
  return t;
}

double mean_of(const numbers& v) {
  double sum = 0.0;
  for (const double x : v) sum += x;
  return sum / static_cast<double>(v.size());
}

}  // namespace

TEST_CASE("starts: the margins of a copula") {
  const auto data = two_columns();
  const auto d = margins(lm::intercept_term() + lm::linear_term("t"));
  auto low = lowered(d, data);
  const auto starts = lm::lowered_start_values(low, lm::lower_penalties(d, data, low), build_copula);
  const le::row_model m = build_copula(low);
  CHECK(starts == le::row_model_start_values<le::law_table>(m));
  REQUIRE(starts.size() == 1);
  CHECK(starts[0].at(static_cast<std::size_t>(coordinate(low, "y.mu"))) == doctest::Approx(mean_of(column(data, "y"))).epsilon(1e-14));
  CHECK(starts[0].at(static_cast<std::size_t>(coordinate(low, "less.mu"))) ==
        doctest::Approx(mean_of(column(data, "less"))).epsilon(1e-14));
  CHECK(starts[0].at(static_cast<std::size_t>(coordinate(low, "correlation"))) == 0.0);  // not read from the sample
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("starts: a formula in a margin of a copula") {
  const auto data = two_columns();
  const auto start = [&](std::optional<double> b) {
    const auto d = margins(lm::formula_term("a + b * t", {{"a", lm::intercept_term(), {}, 2.0}, {"b", lm::intercept_term(), {}, b}}));
    const auto low = lowered(d, data);
    const auto starts = lm::lowered_start_values(low, lm::lower_penalties(d, data, low), build_copula);
    return std::pair(low, starts.at(0));
  };
  const auto [low, x] = start(0.5);
  CHECK(x.at(static_cast<std::size_t>(coordinate(low, "y.mu.a"))) == doctest::Approx(2.0).epsilon(1e-14));
  CHECK(x.at(static_cast<std::size_t>(coordinate(low, "y.mu.b"))) == doctest::Approx(0.5).epsilon(1e-14));
  CHECK(x.at(static_cast<std::size_t>(coordinate(low, "less.mu"))) == doctest::Approx(mean_of(column(data, "less"))).epsilon(1e-14));
  try {
    start({});
    FAIL("no error");
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(code::missing_statement));
    CHECK(std::string(e.what()) == "equation of `y.mu`, term `formula(a + b * t)`: the data give no starting value for `b` (the "
                                   "search takes a response of one column). Give the `start` of each of these parameters");
  }
}
#endif
