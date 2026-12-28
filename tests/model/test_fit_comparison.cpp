// The likelihood ratio test and the table of the information criteria of several fits: against closed forms of a linear
// regression and of a balanced one-way layout, and what is refused.
#include "fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/save_fit.hpp>

#include <numeric>

using namespace fit_test;

namespace {

constexpr int groups = 12, per_group = 10, rows = groups * per_group;

struct grouped {
  numbers y, x, z, other, short_y;
  std::vector<int> g;
  lm::data_table table;
  grouped() {
    et::rng r(77);
    for (int k = 0; k < groups; ++k) {
      const double level = 0.8 * r.norm(), slope = 0.9 * r.norm();
      for (int i = 0; i < per_group; ++i) {
        g.push_back(k), x.push_back(2.0 * r.unif() - 1.0), z.push_back(r.unif());
        y.push_back(1.0 + 0.6 * x.back() + level + slope * x.back() + 0.5 * r.norm());
      }
    }
    other = y, other[3] += 1e-12, short_y = y, short_y[5] = std::numeric_limits<double>::quiet_NaN();
    labels names;
    for (int k = 0; k < groups; ++k) names.push_back("g" + std::to_string(k));
    table.add_column("y", y), table.add_column("x", x), table.add_column("z", z), table.add_column("other", other);
    table.add_column("short_y", short_y), table.add_factor("g", g, names);
  }
  grouped(const grouped&) = delete;
};

lm::term_sum one() { return lm::intercept_term(); }
lm::model_description gaussian(lm::term_sum mu, const std::string& response = "y") {
  lm::model_description m;
  m.response(response, lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  return m;
}
lm::fit_options options(lm::fit_method method) {
  lm::fit_options o;
  o.method = method, o.inner_tolerance = 1e-12, o.outer_tolerance = 1e-13;
  return o;
}
lm::fitted_model marginal(lm::term_sum mu, const grouped& d) {
  return lm::fit(gaussian(std::move(mu)), d.table, options(lm::fit_method::marginal_laplace));
}
lm::fitted_model likelihood(lm::term_sum mu, const grouped& d, const std::string& response = "y") {
  return lm::fit(gaussian(std::move(mu), response), d.table, options(lm::fit_method::penalized_likelihood));
}

// the residual sum of squares of y on the constant and on x, or on the constant alone
double residual_squares(const numbers& y, const numbers& x, bool slope) {
  const double n = static_cast<double>(y.size());
  const double my = std::accumulate(y.begin(), y.end(), 0.0) / n, mx = std::accumulate(x.begin(), x.end(), 0.0) / n;
  double yy = 0.0, xy = 0.0, xx = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i)
    yy += (y[i] - my) * (y[i] - my), xy += (x[i] - mx) * (y[i] - my), xx += (x[i] - mx) * (x[i] - mx);
  return slope ? yy - xy * xy / xx : yy;
}

double tail_1(double v) { return std::erfc(std::sqrt(0.5 * v)); }  // of the chi-squared with 1 degree of freedom
double tail_2(double v) { return std::exp(-0.5 * v); }

struct test_row {
  double statistic, coefficients, hyperparameters, p;
  std::string reference, reason, estimation;
};
test_row test_of(const lm::fitted_model& smaller, const lm::fitted_model& larger) {
  const lm::result_table t = lm::likelihood_ratio_test(smaller, larger);
  REQUIRE(t.row_count() == 1);
  return {t.numbers("statistic")[0], t.numbers("added_coefficients")[0], t.numbers("added_hyperparameters")[0],
          t.numbers("p_value")[0], t.text("reference")[0], t.text("no_p_value_because")[0], t.text("estimation")[0]};
}

void refused(const std::string& name, const lm::fitted_model& smaller, const lm::fitted_model& larger, const std::string& text) {
  CAPTURE(name);
  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(smaller, larger); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find(text) != std::string::npos);
}

}  // namespace

TEST_CASE("fit comparison: a coefficient of a linear regression") {
  const grouped d;
  const lm::fitted_model small = likelihood(one(), d), large = likelihood(one() + lm::linear_term("x"), d);
  const test_row t = test_of(small, large);
  const double v = rows * std::log(residual_squares(d.y, d.x, false) / residual_squares(d.y, d.x, true));
  check_close("regression: statistic", t.statistic, v, 1e-10);
  check_close("regression: p-value", t.p, tail_1(v), 1e-10);
  CHECK(t.coefficients == 1.0);
  CHECK(t.hyperparameters == 0.0);
  CHECK(t.reference == "chi-squared(1)");
  CHECK(t.estimation == "ml");
  CHECK(t.reason.empty());

  // however the columns are divided into terms, and with the coefficient held at zero in place of absent
  const lm::fitted_model both = likelihood(one() + lm::linear_term({"x", "z"}), d);
  const test_row two = test_of(small, both), last = test_of(large, both);
  CHECK(two.reference == "chi-squared(2)");
  check_close("regression: two at once", two.p, tail_2(two.statistic), 1e-12);
  check_close("regression: one after the other", last.statistic, two.statistic - t.statistic, 1e-9);
  const lm::fitted_model held = likelihood(one() + lm::linear_term("x").hold(0.0), d);
  check_close("regression: held at zero", test_of(held, large).statistic, v, 1e-10);
  CHECK(test_of(both, likelihood(one() + lm::linear_term("z") + lm::linear_term("x"), d)).reason ==
        "the two models estimate the same numbers");

  refused("the other way round", large, small, "has the coefficient `x` in the equation of `mu`, which the larger one does not have");
  refused("held at another value", small, likelihood(one() + lm::linear_term("x").hold(0.5) + lm::linear_term("z"), d),
          "holds the coefficient `x`");
  refused("another response", small, likelihood(one() + lm::linear_term("x"), d, "other"), "different responses");
  refused("fewer rows", small, [&] {
    lm::fit_options o = options(lm::fit_method::penalized_likelihood);
    o.missing = lm::missing_rule::drop_rows;
    return lm::fit(gaussian(one() + lm::linear_term("x"), "short_y"), d.table, o);
  }(), "different rows");
  refused("a restricted likelihood", small, marginal(one() + lm::linear_term("x"), d), "only one of the two integrates");
  refused("a penalty", small, likelihood(one() + lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.5)}}}), d),
          "a penalized likelihood has no likelihood ratio test");
  refused("only one has an offset", small, likelihood(one() + lm::linear_term("x") + lm::offset_term("z"), d), "offset");
}

TEST_CASE("fit comparison: one variance, and a variance with a covariance") {
  const grouped d;
  const lm::fitted_model none = marginal(one(), d), level = marginal(one() + lm::random_term("g"), d);
  const test_row t = test_of(none, level);
  // the restricted likelihood of the balanced layout, from the mean squares between and within the groups
  const double total = residual_squares(d.y, d.x, false);
  double between = 0.0;
  const double mean = std::accumulate(d.y.begin(), d.y.end(), 0.0) / rows;
  for (int k = 0; k < groups; ++k) {
    const double m = std::accumulate(d.y.begin() + k * per_group, d.y.begin() + (k + 1) * per_group, 0.0) / per_group;
    between += per_group * (m - mean) * (m - mean);
  }
  const double v = (rows - 1) * std::log(total / (rows - 1)) - (groups - 1) * std::log(between / (groups - 1)) -
                   (rows - groups) * std::log((total - between) / (rows - groups));
  check_close("one variance: statistic", t.statistic, v, 1e-10);
  check_close("one variance: p-value", t.p, 0.5 * tail_1(v), 1e-10);
  CHECK(t.reference == "0.5 chi-squared(0) + 0.5 chi-squared(1)");
  CHECK(t.coefficients == 0.0);
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.estimation == "reml");

  const auto line = [] { return one() + lm::linear_term("x"); };
  const lm::fitted_model a = marginal(line() + lm::random_term("g"), d);
  const lm::fitted_model b = marginal(line() + lm::random_term("g", {"1", "x"}), d);
  const test_row slope = test_of(a, b);
  CHECK(slope.reference == "0.5 chi-squared(1) + 0.5 chi-squared(2)");
  CHECK(slope.hyperparameters == 2.0);
  check_close("a slope: p-value", slope.p, 0.5 * (tail_1(slope.statistic) + tail_2(slope.statistic)), 1e-12);
  CHECK(slope.statistic > 0.0);
  const test_row diagonal =
      test_of(marginal(line() + lm::random_term("g", {"1"}, {.structure = lm::diagonal_structure()}), d),
              marginal(line() + lm::random_term("g", {"1", "x"}, {.structure = lm::diagonal_structure()}), d));
  CHECK(diagonal.reference == "0.5 chi-squared(0) + 0.5 chi-squared(1)");

  const test_row both = test_of(marginal(line(), d), b);
  CHECK(std::isnan(both.p));
  CHECK(both.reference.empty());
  CHECK(both.reason.find("more than one variance") != std::string::npos);
  CHECK(both.statistic > slope.statistic);

  refused("the coefficients that are integrated", level, a, "integrates `x` in the equation of `mu`");
  refused("effects that the larger one does not have", a, marginal(line() + lm::random_term("g", {"x"}), d), "has the effects");
}

TEST_CASE("fit comparison: a model with nothing to integrate against one with effects") {
  const grouped d;
  const auto constant_out = [] { return lm::intercept_term().role(lm::on_criterion); };
  const auto line = [&] { return constant_out() + lm::linear_term("x").role(lm::on_criterion); };
  const auto effects = [] { return lm::random_term("g"); };
  const lm::fitted_model plain = likelihood(one(), d), level = marginal(constant_out() + effects(), d);
  REQUIRE(plain.criterion().kind == lm::criterion_kind::penalized_likelihood);
  REQUIRE(level.criterion().kind == lm::criterion_kind::laplace_marginal);
  const test_row t = test_of(plain, level);
  // the likelihood of the balanced layout, from the sums of squares between and within the groups
  const double total = residual_squares(d.y, d.x, false), mean = std::accumulate(d.y.begin(), d.y.end(), 0.0) / rows;
  double between = 0.0;
  for (int k = 0; k < groups; ++k) {
    const double m = std::accumulate(d.y.begin() + k * per_group, d.y.begin() + (k + 1) * per_group, 0.0) / per_group;
    between += per_group * (m - mean) * (m - mean);
  }
  const double v = rows * std::log(total / rows) - groups * std::log(between / groups) -
                   (rows - groups) * std::log((total - between) / (rows - groups));
  check_close("no integral: statistic", t.statistic, v, 1e-10);
  check_close("no integral: from the likelihoods", t.statistic, 2.0 * (level.log_likelihood().value - plain.log_likelihood().value), 1e-12);
  check_close("no integral: p-value", t.p, 0.5 * tail_1(v), 1e-10);
  CHECK(t.reference == "0.5 chi-squared(0) + 0.5 chi-squared(1)");
  CHECK(t.estimation == "ml");
  CHECK(t.coefficients == 0.0);
  CHECK(t.hyperparameters == 1.0);

  // the same model with every coefficient on the marginal criterion, and in either place of the test
  const lm::fitted_model same = marginal(constant_out(), d), larger = likelihood(one() + lm::linear_term("x"), d);
  check_close("no integral: the two criteria", plain.criterion().value, same.criterion().value, 1e-12);
  const double x_added = rows * std::log(total / residual_squares(d.y, d.x, true));
  check_close("no integral: the larger model", test_of(same, larger).statistic, x_added, 1e-10);
  check_close("no integral: the smaller model", test_of(plain, marginal(line(), d)).statistic, x_added, 1e-10);
  CHECK(test_of(larger, marginal(line() + effects(), d)).reference == "0.5 chi-squared(0) + 0.5 chi-squared(1)");

  // the options of the criterion are of the integral, which one of the two does not have
  lm::fit_options expected = options(lm::fit_method::marginal_laplace);
  expected.determinant_information = lm::information_kind::expected;
  const lm::fitted_model other = lm::fit(gaussian(constant_out() + effects()), d.table, expected);
  check_close("no integral: other options", test_of(plain, other).statistic, v, 1e-10);
  const lm::fitted_model reml = marginal(one() + effects(), d);
  refused("a restricted likelihood", plain, reml, "only one of the two integrates `intercept` in the equation of `mu`");
  refused("effects in the smaller model", level, larger, "has the effects");

  const lm::result_table c = lm::information_criterion_comparison(
      {{"plain", plain}, {"level", level}, {"other", other}, {"same", same}, {"reml", reml}, {"larger", larger}}, 12.0);
  const labels& why = c.text("no_marginal_because");
  for (const std::size_t row : {0, 1, 3, 5}) CHECK(why[row].empty());
  CHECK(why[2] == "the fits have other options of the criterion");  // than the second
  CHECK(why[4] == "only one of the two fits integrates `intercept` in the equation of `mu`");
  const std::pair<std::string, double> prices[] = {{"marginal_aic", 2.0}, {"marginal_bic", std::log(12.0)}};
  for (const auto& [name, price] : prices) {
    check_close(name, c.numbers(name)[0], price * 2.0 - 2.0 * plain.log_likelihood().value, 1e-12);
    check_close(name + " on the criterion", c.numbers(name)[0], c.numbers(name)[3], 1e-12);
    check_close(name + " of the larger", c.numbers(name)[5], price * 3.0 - 2.0 * larger.log_likelihood().value, 1e-12);
    CHECK(std::isnan(c.numbers(name)[4]));
  }
}

TEST_CASE("fit comparison: counts with nothing to integrate against counts with effects") {
  et::rng r(78);
  numbers y, x;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 20; ++k) {
    names.push_back("g" + std::to_string(k));
    const double level = 0.5 * r.norm();
    for (int i = 0; i < 6; ++i) {
      g.push_back(k), x.push_back(2.0 * r.unif() - 1.0);
      double count = 0.0, p = r.unif();
      for (const double limit = std::exp(-std::exp(0.7 + 0.4 * x.back() + level)); p > limit; p *= r.unif()) count += 1.0;
      y.push_back(count);
    }
  }
  lm::data_table data;
  data.add_column("y", y), data.add_column("x", x), data.add_factor("g", g, names);
  const auto fit_of = [&](lm::term_sum mu, std::optional<lm::fit_method> method = {}) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = std::move(mu);
    lm::fit_options o;
    o.method = method, o.inner_tolerance = 1e-12, o.outer_tolerance = 1e-13;
    return lm::fit(m, data, o);
  };
  const auto line = [](lm::coordinate_role role) { return lm::intercept_term().role(role) + lm::linear_term("x").role(role); };
  const lm::fitted_model plain = fit_of(one() + lm::linear_term("x"));
  REQUIRE(plain.criterion().kind == lm::criterion_kind::penalized_likelihood);  // chosen by the library
  const lm::fitted_model level = fit_of(line(lm::on_criterion) + lm::random_term("g"));
  const test_row t = test_of(plain, level);
  check_close("counts: statistic", t.statistic, 2.0 * (level.log_likelihood().value - plain.log_likelihood().value), 1e-12);
  CHECK(t.statistic > 1.0);
  check_close("counts: p-value", t.p, 0.5 * tail_1(t.statistic), 1e-12);
  CHECK(t.reference == "0.5 chi-squared(0) + 0.5 chi-squared(1)");
  CHECK(t.estimation == "ml");
  const lm::fitted_model same = fit_of(line(lm::on_criterion));
  REQUIRE(same.criterion().kind == lm::criterion_kind::laplace_marginal);
  check_close("counts: the two criteria", plain.criterion().value, same.criterion().value, 1e-12);
  double by_hand = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double eta = coefficient(plain, "mu", "intercept") + coefficient(plain, "mu", "x") * x[i];
    by_hand += y[i] * eta - std::exp(eta) - std::lgamma(y[i] + 1.0);
  }
  check_close("counts: the constants of the likelihood", -plain.criterion().value, by_hand, 1e-12);
  refused("a restricted likelihood", plain, fit_of(line(lm::integrated) + lm::random_term("g")), "only one of the two integrates");
}

TEST_CASE("fit comparison: a coefficient on the criterion, a smooth, and a fit that was saved") {
  const grouped d;
  const auto on = [](const char* column) { return lm::linear_term(column).role(lm::on_criterion); };
  const lm::fitted_model a = marginal(one() + lm::random_term("g"), d), b = marginal(one() + on("x") + lm::random_term("g"), d);
  const test_row t = test_of(a, b);
  CHECK(t.reference == "chi-squared(1)");
  check_close("on the criterion: statistic", t.statistic, 2.0 * (a.criterion().value - b.criterion().value), 1e-14);
  check_close("on the criterion: p-value", t.p, tail_1(t.statistic), 1e-12);
  const test_row two = test_of(marginal(one(), d), b);  // a coefficient and a variance
  CHECK(two.estimation == "reml");  // the constant is integrated in both
  CHECK(two.reference == "0.5 chi-squared(1) + 0.5 chi-squared(2)");

  const lm::fitted_model again = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(a));
  CHECK(test_of(again, b).statistic == t.statistic);

  const auto usual = [&](const lm::term_sum& mu) { return lm::fit(gaussian(mu), d.table); };
  refused("a smooth in the smaller model only", usual(one() + lm::smooth_term("x")), a, "`smooth(x)`");
  // the line of a smooth is integrated without a law
  const lm::fitted_model line = usual(one() + lm::linear_term("x") + lm::random_term("g")),
                         curve = usual(one() + lm::smooth_term("x") + lm::random_term("g"));
  const lm::result_table u = lm::information_criterion_comparison({{"line", line}, {"curve", curve}});
  const std::string only_one = "only one of the two fits integrates ", part = "the part without a penalty of `smooth(x)` in the equation of `mu`";
  CHECK(u.text("no_marginal_because") == labels{"", only_one + "`x` in the equation of `mu`, " + part});
  // a smooth against no term of its column: the coefficients without a law of the linear terms are the same
  const lm::fitted_model none = usual(one() + lm::random_term("g"));
  const lm::result_table v = lm::information_criterion_comparison({{"none", none}, {"curve", curve}, {"curve too", curve}});
  CHECK(v.text("no_marginal_because") == labels{"", only_one + part, only_one + part});
  CHECK_FALSE(std::isnan(v.numbers("marginal_aic")[0]));
  for (const char* criterion : {"marginal_aic", "marginal_bic"}) CHECK(std::isnan(v.numbers(criterion)[1]));
  CHECK_FALSE(std::isnan(v.numbers("conditional_aic")[1]));
  refused("a smooth whose line is integrated", none, curve, part);
  const lm::result_table w = lm::information_criterion_comparison({{"curve", curve}, {"curve too", curve}});
  CHECK(w.text("no_marginal_because") == labels{"", ""});
  // on the criterion the smooth can be compared with a model without it
  const auto ml = [&](lm::plain_term t) { return t.role(lm::on_criterion); };
  const lm::fitted_model none_ml = usual(ml(lm::intercept_term()) + lm::random_term("g")),
                         curve_ml = usual(ml(lm::intercept_term()) + ml(lm::smooth_term("x")) + lm::random_term("g"));
  CHECK(lm::information_criterion_comparison({{"none", none_ml}, {"curve", curve_ml}}).text("no_marginal_because") == labels{"", ""});
  const test_row known = test_of(none_ml, curve_ml);
  CHECK(known.estimation == "ml");
  CHECK(known.reason.find("which only the larger model has") != std::string::npos);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("fit comparison: formulas") {
  const grouped d;
  const auto times_x = [&](const lm::term_sum& a) { return one() + lm::formula_term("a * x", {{"a", a, {}, 0.5}}); };
  const lm::fitted_model line = likelihood(one() + lm::linear_term("x"), d), same = likelihood(times_x(one()), d),
                         larger = likelihood(times_x(one() + lm::linear_term("z")), d);
  const test_row t = test_of(same, larger);
  CHECK(t.reference == "chi-squared(1)");
  check_close("a formula: p-value", t.p, tail_1(t.statistic), 1e-12);
  const test_row added = test_of(likelihood(one(), d), same);
  CHECK(std::isnan(added.p));
  CHECK(added.reason.find("which only the larger model has") != std::string::npos);
  refused("another way to write it", same, line, "does not have in the same form");
}
#endif

TEST_CASE("fit comparison: the information criteria side by side") {
  const grouped d;
  const lm::fitted_model a = marginal(one() + lm::linear_term("x"), d),
                         b = marginal(one() + lm::linear_term("x") + lm::random_term("g"), d),
                         c = marginal(one() + lm::random_term("g"), d), l = likelihood(one() + lm::linear_term("x"), d);
  const lm::result_table t = lm::information_criterion_comparison({{"a", a}, {"b", b}, {"c", c}, {"l", l}});
  CHECK(t.text("fit") == labels{"a", "b", "c", "l"});
  const auto same = [&](std::size_t row, const lm::fitted_model& f, int count) {
    const lm::result_table one_fit = f.information_criterion_table();
    REQUIRE(static_cast<int>(one_fit.row_count()) >= count);
    for (int k = 0; k < count; ++k)
      CHECK(t.numbers(one_fit.text("criterion")[static_cast<std::size_t>(k)])[row] == one_fit.numbers("value")[static_cast<std::size_t>(k)]);
  };
  same(0, a, 5), same(1, b, 5), same(2, c, 3), same(3, l, 3);
  const labels& why = t.text("no_marginal_because");
  CHECK(why[0].empty());
  CHECK(why[1].empty());
  CHECK(why[2] == "only one of the two fits integrates `x` in the equation of `mu`");
  CHECK(why[3] == "only one of the two fits integrates `intercept` in the equation of `mu`, `x` in the equation of `mu`");
  for (const std::size_t row : {2, 3}) CHECK(std::isnan(t.numbers("marginal_bic")[row]));
  CHECK(lm::information_criterion_comparison({{"a", a}}, 12.0).numbers("marginal_bic")[0] ==
        a.information_criterion_table(12.0).numbers("value")[4]);

  CHECK(error_of([] { (void)lm::information_criterion_comparison({}); }).code() == code::missing_statement);
  const auto e = error_of([&] { (void)lm::information_criterion_comparison({{"l", l}, {"o", likelihood(one(), d, "other")}}); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find("`l` and `o` have different responses") != std::string::npos);
}

// Samples of the smaller model, 30 groups of 5 rows: the share of p-values below 0.05.
TEST_CASE("fit comparison: the p-values under the smaller model" * doctest::test_suite("slow")) {
  constexpr int samples = 400, levels = 30, each = 5;
  et::rng r(2027);
  const auto share = [&](const std::string& what, bool slope, lm::coordinate_role role, double sd) {
    int below = 0, zero = 0, failed = 0;
    for (int s = 0; s < samples; ++s) {
      numbers y, x;
      std::vector<int> g;
      labels names;
      for (int k = 0; k < levels; ++k) {
        names.push_back("g" + std::to_string(k));
        const double level = sd * r.norm();
        for (int i = 0; i < each; ++i)
          g.push_back(k), x.push_back(2.0 * r.unif() - 1.0), y.push_back(1.0 + 0.5 * x.back() + level + r.norm());
      }
      lm::data_table t;
      t.add_column("y", std::move(y)), t.add_column("x", std::move(x)), t.add_factor("g", std::move(g), names);
      const auto line = [&] { return lm::intercept_term().role(role) + lm::linear_term("x").role(role); };
      const lm::fitted_model small = lm::fit(gaussian(slope ? line() + lm::random_term("g") : line()), t),
                             large = lm::fit(gaussian(line() + lm::random_term("g", slope ? labels{"1", "x"} : labels{"1"})), t);
      if (small.certificate().state == lm::certificate_state::not_converged ||
          large.certificate().state == lm::certificate_state::not_converged) {
        ++failed;
        continue;
      }
      const test_row one_test = test_of(small, large);
      CHECK(one_test.estimation == (role == lm::integrated ? "reml" : "ml"));
      below += one_test.p < 0.05, zero += one_test.p == 1.0;
    }
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%s: below 0.05 %d, p-value one %d, not converged %d, of %d\n", what.c_str(), below, zero, failed, samples);
    CAPTURE(what);
    CHECK(failed <= samples / 50);
    // 0.05 with four standard errors of the share
    CHECK(std::fabs(static_cast<double>(below) / samples - 0.05) <= 4.0 * std::sqrt(0.05 * 0.95 / samples));
  };
  share("a variance, reml", false, lm::integrated, 0.0);
  share("a variance, ml", false, lm::on_criterion, 0.0);
  share("a variance and a covariance, reml", true, lm::integrated, 0.7);
  share("a variance and a covariance, ml", true, lm::on_criterion, 0.7);
}
