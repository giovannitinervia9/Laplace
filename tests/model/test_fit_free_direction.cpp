// Fits whose curvature has a free direction report estimates_not_determined in the certificate, give NaN standard
// errors to the undetermined coefficients, and keep the standard errors of the determined ones.
#include "fit_common.hpp"

#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

lm::data_table free_direction_data() {
  const int n = 200;
  numbers y, x, z;
  std::vector<int> g;
  y.reserve(n), x.reserve(n), z.reserve(n), g.reserve(n);
  for (int i = 0; i < n; ++i) {
    const double xi = std::sin(1.7 * i);
    const double zi = 1.0 + std::cos(0.9 * i * i);
    const int gi = (i * i + i / 3) % 4;
    const double yi = std::floor(std::exp(0.5 + 0.4 * xi + 0.2 * zi + 0.2 * gi) + 0.5 + 0.45 * std::cos(2.9 * i));
    x.push_back(xi), z.push_back(zi), g.push_back(gi), y.push_back(yi);
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_column("z", std::move(z));
  t.add_factor("g", std::move(g), labels{"a", "b", "c", "d"});
  return t;
}

}  // namespace

TEST_CASE("fit: a random constant with a very large held deviation beside the intercept") {
  const lm::data_table t = free_direction_data();
  const auto fit_with_sd = [&](double sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                        lm::random_term("g", {.hyper = {{"sd[1]", lm::hold_value(sd)}}});
    return lm::fit(m, t);
  };

  const lm::fitted_model ref = fit_with_sd(1e3);
  CAPTURE(ref.certificate().reason);
  CHECK(ref.certificate().reason_code == "converged");
  const numbers ref_se = ref.coefficient_table().numbers("standard_error");
  REQUIRE(ref_se.size() == 6);
  for (double v : ref_se) CHECK(std::isfinite(v));

  const std::string expected_reason =
      "The data and the penalties do not determine these coefficients apart: "
      "mu, intercept, intercept; mu, random(g), g[a]; mu, random(g), g[b]; mu, random(g), g[c]; mu, random(g), g[d].";
  for (const double sd : {1e9, 1e7}) {
    CAPTURE(sd);
    const lm::fitted_model f = fit_with_sd(sd);
    CHECK(f.certificate().reason_code == "estimates_not_determined");
    CHECK(f.certificate().reason == expected_reason);
    const numbers se = f.coefficient_table().numbers("standard_error");
    REQUIRE(se.size() == 6);
    CHECK(std::isnan(se[0]));
    for (std::size_t j = 2; j <= 5; ++j) CHECK(std::isnan(se[j]));
    CHECK(std::isfinite(se[1]));
    CHECK(std::abs(se[1] - ref_se[1]) <= 1e-5 * ref_se[1]);
  }
}

#if defined(LAPLACE_TEST_HAS_FORMULA)
TEST_CASE("fit: a formula that repeats a linear term") {
  const lm::data_table t = free_direction_data();
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::linear_term("z") +
                      lm::formula_term("b * z", {{"b", lm::intercept_term(), {}, 0.1}});
  const lm::fitted_model f = lm::fit(m, t);
  CHECK(f.certificate().reason_code == "estimates_not_determined");
  const lm::result_table table = f.coefficient_table();
  const numbers se = table.numbers("standard_error");
  const labels& equation = table.text("equation");
  const labels& term = table.text("term");
  const labels& label = table.text("label");
  std::ostringstream out;
  for (std::size_t j = 0; j < se.size(); ++j)
    out << (j == 0 ? "" : "; ") << j << ": " << equation[j] << ", " << term[j] << ", " << label[j] << " = " << se[j];
  INFO(out.str());
  REQUIRE(se.size() == 4);
  for (std::size_t j = 0; j < se.size(); ++j) {
    CAPTURE(j);
    const bool is_z_or_b = (equation[j] == "mu" && label[j] == "z") || equation[j] != "mu";
    if (is_z_or_b) CHECK(std::isnan(se[j]));
    else CHECK(std::isfinite(se[j]));
  }
}
#endif
