// fit() with a smooth whose part without a penalty is on the criterion, and the restricted likelihood of one whose part is
// integrated: against the direct minimization of tools/reference/model_smooth_free_part.py, and when the explanatory variable is
// mirrored.
#include "fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

constexpr double bound_likelihood = 1e-10;
constexpr double bound_estimate = 1e-5;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

struct free_part_reference {
  struct one_fit {
    double log_likelihood, sigma;
    numbers log_lambda, mean;
  };
  numbers x, w, y;
  std::vector<int> level;                          // from zero
  std::map<std::pair<std::string, int>, one_fit> fits;  // by case and order of the differences

  free_part_reference() {
    std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_smooth_free_part.csv");
    REQUIRE(in.good());
    for (std::string line; std::getline(in, line);) {
      std::istringstream cells(line);
      std::string kind, cell;
      std::getline(cells, kind, ',');
      numbers v;
      while (std::getline(cells, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
      if (kind == "data") {
        const auto n = static_cast<std::size_t>(v.at(0));
        REQUIRE(v.size() == 1 + 4 * n);
        for (std::size_t i = 0; i < n; ++i) {
          x.push_back(v[1 + i]), level.push_back(static_cast<int>(v[1 + n + i]) - 1);
          w.push_back(v[1 + 2 * n + i]), y.push_back(v[1 + 3 * n + i]);
        }
        continue;
      }
      const auto curves = static_cast<std::ptrdiff_t>(v.at(1));
      REQUIRE(v.size() == 4 + static_cast<std::size_t>(curves) + x.size());
      fits[{kind, static_cast<int>(v.at(0))}] = {v.at(2), v.at(3), numbers(v.begin() + 4, v.begin() + 4 + curves),
                                                 numbers(v.begin() + 4 + curves, v.end())};
    }
    REQUIRE(fits.size() == 8);
  }

  lm::data_table table(bool mirrored) const {
    numbers at = x;
    for (double& v : at)
      if (mirrored) v = 1.0 - v;
    lm::data_table t;
    t.add_column("y", y), t.add_column("w", w), t.add_column("x", std::move(at));
    t.add_factor("g", level, labels{"a", "b"});
    return t;
  }
};

lm::plain_term curve(int order, const std::string& by = {}) {
  return lm::smooth_term("x", {.dimension = 7, .penalty = lm::difference_penalty(order), .range = lm::value_range{0.0, 1.0}, .by = by});
}

lm::model_description with_mean(lm::term_sum mean) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mean);
  return m;
}

void check_fits(const std::string& kind, int order, const lm::model_description& m) {
  const free_part_reference r;
  const auto& expected = r.fits.at({kind, order});
  for (const bool mirrored : {false, true}) {
    const std::string name = kind + ", order " + std::to_string(order) + (mirrored ? ", mirrored" : "");
    const lm::fitted_model f = lm::fit(m, r.table(mirrored), tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    REQUIRE(f.log_likelihood().kind == lm::likelihood_kind::marginal);
    check_close(name + ": log-likelihood", f.log_likelihood().value, expected.log_likelihood, bound_likelihood);
    check_close(name + ": sigma", f.row_table().numbers("sigma")[0], expected.sigma, bound_estimate);
    const numbers lambda = f.hyper_table().numbers("estimate");
    REQUIRE(lambda.size() == expected.log_lambda.size());
    for (std::size_t l = 0; l < lambda.size(); ++l)
      check_close(name + ": log lambda", std::log(lambda[l]), expected.log_lambda[l], 10.0 * bound_estimate);
    for (std::size_t i = 0; i < r.x.size(); i += 7)
      check_close(name + ": mean", f.row_table().numbers("mu")[i], expected.mean[i], bound_estimate);
  }
}

lm::term_sum on(lm::plain_term t) { return lm::term_sum(std::move(t.role(lm::on_criterion))); }

}  // namespace

TEST_CASE("fit: maximum likelihood with a smooth maximizes over its curves without a penalty") {
  for (const int order : {1, 2, 3}) check_fits("ml", order, with_mean(on(lm::intercept_term()) + on(curve(order))));
}

TEST_CASE("fit: maximum likelihood with a curve for each level, and with one that multiplies a number") {
  check_fits("ml_levels", 2, with_mean(on(lm::intercept_term()) + on(lm::linear_term("g")) + on(curve(2, "g"))));
  check_fits("ml_number", 2, with_mean(on(lm::linear_term("w")) + on(curve(2, "w"))));
}

TEST_CASE("fit: the restricted likelihood measures the curves without a penalty over the rows") {
  for (const int order : {2, 3}) check_fits("reml", order, with_mean(lm::intercept_term() + curve(order)));
  check_fits("reml_levels", 2, with_mean(lm::intercept_term() + lm::linear_term("g") + curve(2, "g")));
}

// The constant is that of each smooth alone: the coefficients of other terms, before and after it, are in the same rows.
TEST_CASE("fit: the constant of the restricted likelihood of a smooth beside other terms") {
  const free_part_reference r;
  const lm::data_table t = r.table(false);
  const auto constant = [&](lm::term_sum mean) { return lm::fit(with_mean(std::move(mean)), t).criterion().free_part_constant; };
  const lm::plain_term other = lm::smooth_term("w", {.dimension = 6});
  const double x = constant(lm::intercept_term() + curve(3)), w = constant(lm::intercept_term() + other);
  CHECK(std::fabs(x) > 0.1);
  CHECK(std::fabs(w) > 0.1);
  check_close("a smooth and a random effect after it", constant(lm::intercept_term() + curve(3) + lm::random_term("g")), x, 1e-13);
  check_close("a smooth between two terms", constant(lm::intercept_term() + lm::linear_term("w") + curve(3) + lm::linear_term("g")), x, 1e-13);
  check_close("two smooths", constant(lm::intercept_term() + curve(3) + other), x + w, 1e-13);
}

TEST_CASE("fit: fits with the free part of a smooth on the criterion and integrated are not compared") {
  const free_part_reference r;
  const lm::data_table t = r.table(false);
  const lm::fitted_model ml = lm::fit(with_mean(on(lm::intercept_term()) + on(curve(2))), t, tight),
                         mixed = lm::fit(with_mean(on(lm::intercept_term()) + curve(2)), t, tight),
                         line = lm::fit(with_mean(on(lm::intercept_term())), t, tight);
  const std::string part = "the part without a penalty of `" + lm::term_identifier(curve(2)) + "` in the equation of `mu`";
  const lm::result_table c = lm::information_criterion_comparison({{"ml", ml}, {"mixed", mixed}});
  CHECK(c.text("no_marginal_because") == labels{"", "only one of the two fits integrates " + part});
  CHECK(error_of([&] { lm::likelihood_ratio_test(mixed, ml); }).code() == lm::model_error_code::not_applicable);
  // the constant of the restricted likelihood is in the criteria, and not in the value that is minimized
  CHECK(ml.log_likelihood().value == -ml.criterion().value);
  CHECK(mixed.criterion().free_part_constant != 0.0);
  CHECK(mixed.log_likelihood().value == mixed.criterion().free_part_constant - mixed.criterion().value);
  check_close("statistic", lm::likelihood_ratio_test(line, ml).numbers("statistic")[0],
              2.0 * (ml.log_likelihood().value - line.log_likelihood().value), 1e-12);
}

TEST_CASE("fit tables: a smooth whose free part is on the criterion") {
  const free_part_reference r;
  const lm::data_table t = r.table(false);
  const lm::fitted_model f = lm::fit(with_mean(on(lm::intercept_term()) + on(curve(3))), t, tight);
  CHECK(f.criterion().free_part_constant == 0.0);
  const lm::result_table c = f.coefficient_table();
  const auto at = [&](const std::string& label) {
    const auto& all = c.text("label");
    const auto found = std::ranges::find(all, label);
    REQUIRE(found != all.end());
    return static_cast<std::size_t>(found - all.begin());
  };
  CHECK(at("free[2]") == at("free[1]") + 1);
  CHECK(at("basis[4]") == at("free[2]") + 4);
  CHECK(c.text("role")[at("free[1]")] == "on_criterion");
  CHECK(c.text("role")[at("basis[1]")] == "integrated");
  CHECK(c.numbers("standard_error")[at("free[1]")] > 0.0);
  // the curve and its errors at the rows are those of the fitted mean without the constant
  const lm::result_table s = f.term_table("mu", "smooth(x)", t);
  for (std::size_t i = 0; i < r.x.size(); i += 7) {
    check_close("curve", s.numbers("estimate")[i] + c.numbers("estimate")[at("intercept")], f.row_table().numbers("mu")[i], 1e-12);
    CHECK(s.numbers("standard_error")[i] > 0.0);
  }
}
