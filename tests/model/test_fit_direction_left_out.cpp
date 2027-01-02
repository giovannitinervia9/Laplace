// Fits by the marginal criterion where a direction is free at every point: it is left out, at any number of threads, and the value is not compared.
#include "fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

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

bool left_out(const lm::fitted_model& f) {
  for (const auto& e : f.certificate().events)
    if (e.name == "free_directions_left_out" && e.count == 1) return true;
  return false;
}

lm::fitted_model fit_with_sd(const lm::data_table& t, double sd, bool with_x = true) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const auto effects = lm::random_term("g", {.hyper = {{"sd[1]", lm::hold_value(sd)}}});
  m.parameter("mu") = with_x ? lm::intercept_term() + lm::linear_term("x") + effects : lm::intercept_term() + effects;
  return lm::fit(m, t);
}

}  // namespace

TEST_CASE("fit: effects with a very large held deviation beside an integrated constant") {
  const lm::data_table t = free_direction_data();

  const lm::fitted_model ref = fit_with_sd(t, 1e3);
  CAPTURE(ref.certificate().reason);
  REQUIRE(ref.certificate().reason_code == "converged");
  REQUIRE_FALSE(left_out(ref));
  const lm::result_table ref_table = ref.coefficient_table();
  const numbers ref_est = ref_table.numbers("estimate");
  const numbers ref_se = ref_table.numbers("standard_error");
  REQUIRE(ref_se.size() == 7);
  for (const double e : ref_se) CHECK(std::isfinite(e));

  for (const double sd : {1e6, 1e7, 1e9}) {
    const lm::fitted_model f = fit_with_sd(t, sd);
    CAPTURE(sd);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().reason_code == "estimates_not_determined");
    CHECK(left_out(f));
    CHECK(f.certificate().reason.find("is not to be compared with that of another model") != std::string::npos);
    CHECK(std::isfinite(f.criterion().value));
    const lm::result_table table = f.coefficient_table();
    const numbers est = table.numbers("estimate");
    const numbers se = table.numbers("standard_error");
    REQUIRE(se.size() == 7);
    REQUIRE((table.text("label")[1] == "x" && table.text("equation")[2] == "sigma"));
    for (std::size_t j = 0; j < se.size(); ++j) {
      CAPTURE(j);
      CHECK(std::isnan(se[j]) == (j != 1 && j != 2));
    }
    CHECK(std::abs(se[1] - ref_se[1]) <= 1e-4 * ref_se[1]);
    CHECK(std::abs(est[1] - ref_est[1]) <= 1e-4 * ref_se[1]);
  }
}

#if defined(LAPLACE_TEST_HAS_FORMULA)
TEST_CASE("fit: a formula that repeats a linear term, on the marginal criterion") {
  const lm::data_table t = free_direction_data();

  lm::model_description m_ref;
  m_ref.response("y", lm::named_distrib("gaussian1"));
  m_ref.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::linear_term("z");
  const lm::fitted_model ref = lm::fit(m_ref, t);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::linear_term("z") +
                      lm::formula_term("b * z", {{"b", lm::intercept_term(), {}, 0.1}});
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().reason_code == "estimates_not_determined");
  CHECK(left_out(f));
  const lm::result_table table = f.coefficient_table();
  const numbers se = table.numbers("standard_error");
  const labels& equation = table.text("equation");
  const labels& term = table.text("term");
  const labels& label = table.text("label");
  std::ostringstream out;
  for (std::size_t j = 0; j < se.size(); ++j)
    out << (j == 0 ? "" : "; ") << j << ": " << equation[j] << ", " << term[j] << ", " << label[j] << " = " << se[j];
  INFO(out.str());
  bool saw_z = false, saw_b = false;
  for (std::size_t j = 0; j < se.size(); ++j) {
    CAPTURE(j);
    const bool is_z = equation[j] == "mu" && label[j] == "z";
    const bool is_b = equation[j] != "mu" && equation[j] != "sigma";
    if (is_z) saw_z = true;
    if (is_b) saw_b = true;
    if (is_z || is_b) CHECK(std::isnan(se[j]));
  }
  CHECK(saw_z);
  CHECK(saw_b);
  for (const std::string& name : {"intercept", "x"}) {
    CAPTURE(name);
    const double se_f = coefficient(f, "mu", name, "standard_error");
    const double se_ref = coefficient(ref, "mu", name, "standard_error");
    CHECK(std::isfinite(se_ref));
    CHECK(std::isfinite(se_f));
    CHECK(std::abs(se_f - se_ref) <= 1e-4 * se_ref);
  }
}
#endif

TEST_CASE("fit: a smooth that starts with a very large weight is not left out") {
  const lm::data_table t = free_direction_data();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("z");
  const lm::fitted_model f = lm::fit(m, t, {.starts = {{"mu", "smooth(z)", "lambda", std::exp(22.0)}}});
  CAPTURE(f.certificate().reason);
  CHECK_FALSE(left_out(f));
}

TEST_CASE("fit: the value of a criterion with a direction left out is not compared") {
  const lm::data_table t = free_direction_data();
  const lm::fitted_model a = fit_with_sd(t, 1e3);
  const lm::fitted_model b = fit_with_sd(t, 1e9);

  const lm::result_table c = lm::information_criterion_comparison({{"a", a}, {"b", b}});
  const numbers maic = c.numbers("marginal_aic");
  REQUIRE(maic.size() == 2);
  CHECK(std::isfinite(maic[0]));
  CHECK(std::isnan(maic[1]));
  const labels& why = c.text("no_marginal_because");
  REQUIRE(why.size() == 2);
  CHECK(why[1].find("leaves out directions") != std::string::npos);

  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(fit_with_sd(t, 1e9, false), b); });
  CAPTURE(std::string(e.what()));
  CHECK(std::string(e.what()).find("leaves out directions") != std::string::npos);
}

TEST_CASE("fit: a candidate whose criterion leaves a direction out is not compared with the others") {
  lm::data_table t = free_direction_data();
  numbers far;  // the means of the groups are far apart: by the value alone the deviation of 1e9 would be chosen
  for (int i = 0; i < 200; ++i) far.push_back(30.0 * ((i * i + i / 3) % 4) + std::cos(2.9 * i));
  t.add_column("far", std::move(far));
  lm::model_description m;
  m.response("far", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                      lm::random_term("g", {.hyper = {{"sd[1]", lm::candidate_values({1e-3, 1e9})}}});
  lm::fit_options o;
  o.selection = lm::marginal_criterion_rule();
  const lm::fitted_model f = lm::fit(m, t, o);
  const lm::result_table& s = f.selection_table();
  REQUIRE(s.row_count() == 2);
  const std::size_t small = s.numbers("chosen")[0] == 1.0 ? 0 : 1, large = 1 - small;
  const numbers criterion = s.numbers("marginal_criterion"), rule = s.numbers("rule_value");
  CAPTURE(s.text("state")[small]);
  CAPTURE(s.text("state")[large]);
  CAPTURE(criterion[small]);
  CAPTURE(criterion[large]);
  CHECK(s.numbers("mu, random(g), sd[1]")[small] == 1e-3);
  CHECK(rule[small] == criterion[small]);
  CHECK(criterion[large] < criterion[small]);
  CHECK(std::isnan(rule[large]));
  CHECK(s.text("reason")[small].empty());
  CHECK(s.text("reason")[large].starts_with("Its criterion is that of a smaller model"));
  CHECK_FALSE(left_out(f));
}
