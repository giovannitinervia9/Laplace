// term_test_table(): the statistics and the p-values against tools/reference/model_term_tests.py, and the rows without a test.
#include "fit_common.hpp"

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

constexpr double bound_wald = 1e-8;
constexpr double bound_score = 1e-6;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

struct term_test_reference {
  struct one_test {
    double statistic, degrees, p_value;
  };
  numbers x, y, count, level_response, line_response, gamma, negbin, student;
  std::vector<int> group, id;  // from zero
  std::map<std::pair<std::string, std::string>, one_test> tests;

  term_test_reference() {
    std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_term_tests.csv");
    REQUIRE(in.good());
    for (std::string line; std::getline(in, line);) {
      std::istringstream cells(line);
      std::string kind, cell;
      std::getline(cells, kind, ',');
      if (kind == "data") {
        numbers v;
        while (std::getline(cells, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
        const auto n = static_cast<std::size_t>(v.at(0));
        REQUIRE(v.size() == 1 + 10 * n);
        for (std::size_t i = 0; i < n; ++i) {
          x.push_back(v[1 + i]);
          group.push_back(static_cast<int>(v[1 + n + i]) - 1);
          id.push_back(static_cast<int>(v[1 + 2 * n + i]) - 1);
          y.push_back(v[1 + 3 * n + i]);
          count.push_back(v[1 + 4 * n + i]);
          level_response.push_back(v[1 + 5 * n + i]);
          line_response.push_back(v[1 + 6 * n + i]);
          gamma.push_back(v[1 + 7 * n + i]);
          negbin.push_back(v[1 + 8 * n + i]);
          student.push_back(v[1 + 9 * n + i]);
        }
        continue;
      }
      std::string term;
      std::getline(cells, term, ',');
      numbers v;
      while (std::getline(cells, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
      REQUIRE(v.size() == 3);
      tests[{kind, term}] = {v[0], v[1], v[2]};
    }
    REQUIRE(tests.size() == 12);
  }

  lm::data_table table() const {
    labels ids;
    for (int k = 1; k <= 12; ++k) ids.push_back("id" + std::to_string(k));
    lm::data_table t;
    t.add_column("x", numbers(x));
    t.add_column("y", numbers(y));
    t.add_column("count", numbers(count));
    t.add_column("level", numbers(level_response));
    t.add_column("line", numbers(line_response));
    t.add_column("gamma", numbers(gamma));
    t.add_column("negbin", numbers(negbin));
    t.add_column("student", numbers(student));
    t.add_factor("group", std::vector<int>(group), labels{"a", "b", "c"});
    t.add_factor("id", std::vector<int>(id), std::move(ids));
    return t;
  }
};

std::size_t row(const lm::result_table& t, const std::string& equation, const std::string& term) {
  const labels &eq = t.text("equation"), &tm = t.text("term");
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (eq[i] == equation && tm[i] == term) return i;
  REQUIRE_MESSAGE(false, ("no row for " + equation + " / " + term));
  return 0;
}

void check_test_row(const std::string& what, const lm::result_table& t, std::size_t r,
                    const term_test_reference::one_test& expected, double bound, const std::string& method,
                    const std::string& reference, const std::string& kind) {
  check_close(what + ": statistic", t.numbers("statistic")[r], expected.statistic, bound);
  check_close(what + ": degrees", t.numbers("reference_degrees_of_freedom")[r], expected.degrees, 1e-12);
  check_close(what + ": p_value", t.numbers("p_value")[r], expected.p_value, bound);
  CHECK(t.text("method")[r] == method);
  CHECK(t.text("reference")[r] == reference);
  CHECK(t.text("no_test_because")[r].empty());
  CHECK(t.text("kind")[r] == kind);
}

void check_no_test(const lm::result_table& t, std::size_t r, const std::string& words) {
  const std::string& why = t.text("no_test_because")[r];
  CAPTURE(why);
  CHECK(why.find(words) != std::string::npos);
  CHECK(std::isnan(t.numbers("statistic")[r]));
  CHECK(std::isnan(t.numbers("reference_degrees_of_freedom")[r]));
  CHECK(std::isnan(t.numbers("p_value")[r]));
}

lm::model_description gaussian_mean(lm::term_sum mean) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mean);
  return m;
}

lm::term_sum on(lm::plain_term t) { return lm::term_sum(std::move(t.role(lm::on_criterion))); }

}  // namespace

TEST_CASE("term tests: coefficients without a penalty") {
  const term_test_reference r;
  lm::fit_options ml = tight;
  ml.method = lm::fit_method::penalized_likelihood;
  const lm::model_description m =
      gaussian_mean(lm::intercept_term() + lm::linear_term("x") + lm::linear_term("group"));
  const lm::fitted_model f = lm::fit(m, r.table(), ml);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table t = f.term_test_table();

  check_test_row("wald intercept", t, row(t, "mu", "intercept"), r.tests.at({"wald", "intercept"}), bound_wald, "wald",
                 "chi-squared(1)", "intercept");
  check_test_row("wald x", t, row(t, "mu", "linear(x)"), r.tests.at({"wald", "x"}), bound_wald, "wald", "chi-squared(1)",
                 "linear");
  check_test_row("wald group", t, row(t, "mu", "linear(group)"), r.tests.at({"wald", "group"}), bound_wald, "wald",
                 "chi-squared(2)", "linear");

  const std::size_t s = row(t, "sigma", "intercept");
  CHECK(t.text("method")[s] == "wald");
  CHECK(t.text("no_test_because")[s].empty());
  CHECK(std::isfinite(t.numbers("statistic")[s]));
  CHECK(std::isfinite(t.numbers("p_value")[s]));
}

TEST_CASE("term tests: a whole curve, and effects of a grouping") {
  const term_test_reference r;
  const lm::data_table data = r.table();
  const auto curve = [] {
    return lm::smooth_term(
        "x", {.dimension = 7, .penalty = lm::difference_penalty(2), .range = lm::value_range{0.0, 1.0}});
  };

  for (const bool criterion : {false, true}) {
    const std::string tag = criterion ? " (on_criterion)" : " (default)";
    const lm::model_description ms =
        gaussian_mean(criterion ? on(lm::intercept_term()) + on(curve()) : lm::intercept_term() + curve());
    const lm::fitted_model fs = lm::fit(ms, data, tight);
    REQUIRE(fs.certificate().state == lm::certificate_state::converged);
    const lm::result_table ts = fs.term_test_table();
    check_test_row("score_smooth" + tag, ts, row(ts, "mu", "smooth(x)"), r.tests.at({"score_smooth", "x"}), bound_score,
                   "score", "ratio of quadratic forms", "smooth");

    const lm::model_description mr = gaussian_mean(
        criterion ? on(lm::intercept_term()) + on(lm::linear_term("x")) + lm::random_term("id")
                  : lm::intercept_term() + lm::linear_term("x") + lm::random_term("id"));
    const lm::fitted_model fr = lm::fit(mr, data, tight);
    REQUIRE(fr.certificate().state == lm::certificate_state::converged);
    const lm::result_table tr = fr.term_test_table();
    check_test_row("score_random" + tag, tr, row(tr, "mu", "random(id)"), r.tests.at({"score_random", "id"}), bound_score,
                   "score", "ratio of quadratic forms", "random");
  }
}

TEST_CASE("term tests: a penalty that the estimate makes very strong") {
  const term_test_reference r;
  const auto mean_of = [](const std::string& response, lm::term_sum mean) {
    lm::model_description m;
    m.response(response, lm::named_distrib("gaussian1"));
    m.parameter("mu") = std::move(mean);
    return m;
  };
  const lm::fitted_model groups =
      lm::fit(mean_of("level", lm::intercept_term() + lm::linear_term("x") + lm::random_term("id")), r.table(), tight);
  const lm::fitted_model curve = lm::fit(
      mean_of("line", lm::intercept_term() + lm::smooth_term("x", {.dimension = 7,
                                                                  .penalty = lm::difference_penalty(2),
                                                                  .range = lm::value_range{0.0, 1.0}})),
      r.table(), tight);
  // the case is what its name says: no degrees of freedom but those of the line
  const auto degrees = [](const lm::fitted_model& f, const std::string& term) {
    const lm::result_table t = f.degrees_of_freedom_table();
    return t.numbers("degrees_of_freedom")[row(t, "mu", term)];
  };
  CHECK(degrees(groups, "random(id)") < 0.01);
  CHECK(degrees(curve, "smooth(x)") < 1.01);
  const lm::result_table tg = groups.term_test_table(), tc = curve.term_test_table();
  check_test_row("no variance", tg, row(tg, "mu", "random(id)"), r.tests.at({"no_variance", "id"}), bound_score, "score",
                 "ratio of quadratic forms", "random");
  check_test_row("a line", tc, row(tc, "mu", "smooth(x)"), r.tests.at({"a_line", "x"}), bound_score, "score",
                 "ratio of quadratic forms", "smooth");
}

TEST_CASE("term tests: a count") {
  const term_test_reference r;
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                      lm::random_term("id", {.law = lm::named_distrib("gaussian1").hold("sigma", 0.4)});
  const lm::fitted_model f = lm::fit(m, r.table(), tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table t = f.term_test_table();
  check_test_row("poisson", t, row(t, "mu", "random(id)"), r.tests.at({"poisson", "id"}), bound_score, "score",
                 "weighted chi-squared", "random");
}

TEST_CASE("term tests: a Gaussian response whose sigma has an explanatory variable") {
  const term_test_reference r;
  const auto fitted = [&](const std::string& grouping) {
    lm::model_description m =
        gaussian_mean(lm::intercept_term() + lm::linear_term("x") +
                      lm::random_term(grouping, {.law = lm::named_distrib("gaussian1").hold("sigma", 0.4)}));
    m.parameter("sigma") = on(lm::intercept_term()) + on(lm::linear_term("x"));
    return lm::fit(m, r.table(), tight).term_test_table();
  };
  const lm::result_table t = fitted("group");
  check_test_row("varying sigma", t, row(t, "mu", "random(group)"), r.tests.at({"varying_sigma", "group"}), bound_score,
                 "score", "weighted chi-squared", "random");
  // 12 coefficients on 60 rows, and no correction for the estimate of sigma
  const lm::result_table many = fitted("id");
  check_no_test(many, row(many, "mu", "random(id)"), "12 coefficients on 60 rows");
}

TEST_CASE("term tests: the correction for a dispersion estimated with the term in the model") {
  const term_test_reference r;
  const auto check = [&](const std::string& name, const std::string& law, std::vector<std::string> others) {
    lm::model_description m;
    m.response(name, lm::named_distrib(law));
    m.parameter("mu").link(name == "student" ? lm::identity_map() : lm::log_map()) =
        lm::intercept_term() + lm::linear_term("x") +
        lm::random_term("id", {.law = lm::named_distrib("gaussian1").hold("sigma", 0.4)});
    for (const std::string& p : others) m.parameter(p).link(lm::log_map()) = lm::intercept_term();
    lm::fit_options options = tight;
    options.method = lm::fit_method::penalized_likelihood;
    const lm::fitted_model f = lm::fit(m, r.table(), options);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table t = f.term_test_table();
    check_test_row(name, t, row(t, "mu", "random(id)"), r.tests.at({name, "id"}), bound_score, "score",
                   "ratio of quadratic forms", "random");
  };
  check("gamma", "gamma1", {"phi"});
  check("negbin", "negbin2", {"theta"});
  check("student", "student_t1", {"sigma", "nu"});
}

TEST_CASE("term tests: rows without a test") {
  const term_test_reference r;
  const lm::data_table data = r.table();

  {
    const lm::model_description m = gaussian_mean(
        lm::intercept_term() +
        lm::random_term("id", {.law = lm::named_distrib("student_t1").hold("sigma", 0.5).hold("nu", 5.0)}));
    const lm::fitted_model f = lm::fit(m, data);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table t = f.term_test_table();
    check_no_test(t, row(t, "mu", "random(id)"), "not Gaussian");
  }

  {
    const lm::model_description m = gaussian_mean(lm::intercept_term() + lm::linear_term("x").hold(0.0));
    const lm::fitted_model f = lm::fit(m, data);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table t = f.term_test_table();
    check_no_test(t, row(t, "mu", "linear(x)"), "held");
  }

  {
    // two terms of the same groups: the variance of one was estimated with the other in the model
    const lm::model_description m = gaussian_mean(lm::intercept_term() + lm::random_term("id") + lm::random_term("id", {"x"}));
    const lm::fitted_model f = lm::fit(m, data);
    const lm::result_table t = f.term_test_table();
    check_no_test(t, row(t, "mu", "random(id)"), "of the same groups");
    check_no_test(t, row(t, "mu", "random(id: x)"), "likelihood ratio test");
  }

  {
    et::rng rng(61);
    numbers day, cnt;
    for (int i = 0; i < 200; ++i) {
      day.push_back(i);
      double k = 0.0, p = rng.unif();
      for (const double limit = std::exp(-std::exp(1.0 + 0.5 * std::sin(0.1 * i))); p > limit; p *= rng.unif()) k += 1.0;
      cnt.push_back(k);
    }
    lm::data_table series;
    series.add_column("day", std::move(day));
    series.add_column("count", std::move(cnt));
    lm::model_description m;
    m.response("count", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "day"});
    const lm::fitted_model f = lm::fit(m, series);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table t = f.term_test_table();
    check_no_test(t, row(t, "mu.kappa[1]", "intercept"), "recursion");
    check_no_test(t, row(t, "mu.xi[1]", "intercept"), "recursion");
  }
}

TEST_CASE("term tests: the order of the terms does not matter") {
  const term_test_reference r;
  const lm::data_table data = r.table();
  lm::fit_options ml = tight;
  ml.method = lm::fit_method::penalized_likelihood;
  const lm::fitted_model a =
      lm::fit(gaussian_mean(lm::intercept_term() + lm::linear_term("x") + lm::linear_term("group")), data, ml);
  const lm::fitted_model b =
      lm::fit(gaussian_mean(lm::linear_term("group") + lm::linear_term("x") + lm::intercept_term()), data, ml);
  REQUIRE(a.certificate().state == lm::certificate_state::converged);
  REQUIRE(b.certificate().state == lm::certificate_state::converged);
  const lm::result_table ta = a.term_test_table(), tb = b.term_test_table();
  for (const auto& [eq, term] : std::vector<std::pair<std::string, std::string>>{
           {"mu", "intercept"}, {"mu", "linear(x)"}, {"mu", "linear(group)"}, {"sigma", "intercept"}})
    check_close("order " + eq + "/" + term, ta.numbers("statistic")[row(ta, eq, term)],
                tb.numbers("statistic")[row(tb, eq, term)], 1e-8);
}
