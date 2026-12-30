// fit() with jumps at places common to all the rows: against every place tried here one by one.
#include "common_break_point_data.hpp"
#include "save_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <numbers>
#include <numeric>

using namespace common_break_point_test;

namespace {

// Poisson, by inversion
double count(et::rng& r, double mean) {
  double k = 0.0, p = std::exp(-mean), u = r.unif() - p;
  while (u > 0.0) p *= mean / ++k, u -= p;
  return k;
}

struct jump_data {
  numbers y, z;
  lm::data_table table;
  explicit jump_data(bool counts, int n = 60) {
    et::rng r(91);
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      const double eta = z.back() > 3.7 ? 1.9 : 0.8;
      y.push_back(counts ? count(r, std::exp(eta)) : eta + 0.5 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

// The means before and after each place, and minus the log-likelihood up to what the place does not change.
struct best_jump {
  double lower = 0.0, upper = 0.0, before = 0.0, beyond = 0.0, loss = std::numeric_limits<double>::infinity();
};
best_jump search_jump(const jump_data& d, bool counts) {
  const numbers v = distinct(d.z);
  best_jump best;
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {
    double sum[2]{}, n[2]{}, loss = 0.0;
    for (std::size_t i = 0; i < d.z.size(); ++i) sum[d.z[i] > v[k]] += d.y[i], n[d.z[i] > v[k]] += 1.0;
    const double mean[2]{sum[0] / n[0], sum[1] / n[1]};
    for (std::size_t i = 0; i < d.z.size(); ++i) {
      const double m = mean[d.z[i] > v[k]];
      loss += counts ? m - (d.y[i] > 0.0 ? d.y[i] * std::log(m) : 0.0) : (d.y[i] - m) * (d.y[i] - m);
    }
    if (loss < best.loss) best = {v[k], v[k + 1], mean[0], mean[1], loss};
  }
  return best;
}

double log_determinant(const std::vector<numbers>& columns) {  // of the matrix of the products
  const std::size_t p = columns.size();
  numbers a;
  for (const numbers& u : columns)
    for (const numbers& v : columns) a.push_back(std::inner_product(u.begin(), u.end(), v.begin(), 0.0));
  double sum = 0.0;
  for (std::size_t k = 0; k < p; ++k) {
    sum += std::log(a[k * p + k]);
    for (std::size_t r = k + 1; r < p; ++r)
      for (std::size_t c = p; c-- > k;) a[r * p + c] -= a[r * p + k] / a[k * p + k] * a[k * p + c];
  }
  return sum;
}

// A Gaussian mean with one change, by the formula of the restricted likelihood: the place counts as one more column, the change
// of the mean over the interval between the middles of the neighbouring ones, divided by its length.
struct restricted_jump {
  double lower = 0.0, sigma = 0.0, value = std::numeric_limits<double>::infinity();
};
restricted_jump search_restricted(const jump_data& d, bool with_slope) {
  const numbers v = distinct(d.z), unit(d.z.size(), 1.0);
  const auto n = static_cast<double>(d.z.size());
  restricted_jump best;
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {
    const double middle = 0.5 * (v[k] + v[k + 1]), left = 0.5 * (v[k - 1] + v[k]), right = 0.5 * (v[k + 1] + v[k + 2]);
    std::vector<numbers> x{unit, after(d.z, middle)};
    if (with_slope) x.push_back(d.z), x.push_back(beyond(d.z, middle));
    const least_squares fit = regress(x, d.y);
    x.push_back(map(d.z, [&](double z) {
      const double slope = with_slope ? fit.beta[3] * (std::max(z - right, 0.0) - std::max(z - left, 0.0)) : 0.0;
      return (slope - (z > left && z <= right ? fit.beta[1] : 0.0)) / (right - left);
    }));
    const double left_over = n - static_cast<double>(x.size()), s2 = fit.rss / left_over;
    const double value = 0.5 * (left_over * std::log(2.0 * std::numbers::pi * s2) + left_over + log_determinant(x));
    if (value < best.value) best = {v[k], std::sqrt(s2), value};
  }
  return best;
}

void check_place(const lm::fitted_model& f, const best_jump& best) {
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table& t = f.break_point_table();
  REQUIRE(t.row_count() == 1);
  CHECK(t.numbers("between_lower")[0] == best.lower);
  CHECK(t.numbers("between_upper")[0] == best.upper);
  CHECK(t.numbers("position")[0] >= best.lower);
  CHECK(t.numbers("position")[0] < best.upper);
  CHECK(std::isnan(t.numbers("standard_error")[0]));
  CHECK(t.text("note")[0].find("the place has no standard error") != std::string::npos);
}

}  // namespace

TEST_CASE("fit, common break-points: a jump is at the best of all the places") {
  const jump_data d(false);
  const best_jump best = search_jump(d, false);
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  check_place(f, best);
  check_close("jump: level", coefficient(f, "mu", "intercept"), best.before, 1e-8);
  check_close("jump: change", coefficient(f, "mu.change[1]", "intercept"), best.beyond - best.before, 1e-8);
  check_close("jump: sigma", constant(f, "sigma"), std::sqrt(best.loss / static_cast<double>(d.y.size())), 1e-8);
  // the level, the jump, sigma and the place, whose row has no standard error and counts one
  const lm::result_table c = f.coefficient_table();
  CHECK(c.row_count() == 4);
  const std::size_t row = row_of(c, {{"equation", "mu.position[1]"}});
  CHECK(c.numbers("estimate")[row] == f.break_point_table().numbers("position")[0]);
  CHECK(std::isnan(c.numbers("standard_error")[row]));
  CHECK(c.text("role")[row] == "held");
  CHECK(c.text("state")[row] == "between_values");
  CHECK(c.text("held_because")[row] == "Every place between two values of the column is the same fit.");
  const lm::result_table count = f.degrees_of_freedom_table();
  CHECK(count.numbers("coefficients")[row_of(count, {{"equation", "mu.position[1]"}})] == 1.0);
  const std::size_t last = count.row_count() - 1;
  CHECK(count.numbers("coefficients")[last] == doctest::Approx(4.0).epsilon(1e-8));
  CHECK(count.numbers("degrees_of_freedom")[last] == doctest::Approx(4.0).epsilon(1e-8));
  CHECK(count.numbers("corrected_degrees_of_freedom")[last] == doctest::Approx(4.0).epsilon(1e-8));
  CHECK(criterion_number(f, "conditional_aic", "degrees_of_freedom") == doctest::Approx(4.0).epsilon(1e-8));
  const auto& remarks = f.plan().remarks;
  CHECK(std::ranges::any_of(remarks, [](const std::string& r) { return r.starts_with("The place of a jump is taken as known"); }));
}

TEST_CASE("fit, common break-points: a jump in the logarithm of a Poisson mean, saved and read again") {
  const jump_data d(true);
  const best_jump best = search_jump(d, true);
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change), "poisson"), d.table, likelihood_options());
  check_place(f, best);
  check_close("Poisson jump: level", coefficient(f, "mu", "intercept"), std::log(best.before), 1e-8);
  check_close("Poisson jump: change", coefficient(f, "mu.change[1]", "intercept"), std::log(best.beyond / best.before), 1e-8);

  save_test::check_saved(f, &d.table);
  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(save_test::same_table(f.break_point_table(), back.break_point_table()));
  REQUIRE(back.certificate().common_break_points);
  CHECK(back.certificate().common_break_points->places_tried == f.certificate().common_break_points->places_tried);
  lm::data_table grid;
  grid.add_column("z", numbers{1.0, 9.0});
  CHECK(save_test::same_table(f.term_table("mu", "break_point(z)", grid), back.term_table("mu", "break_point(z)", grid)));
}

TEST_CASE("fit, common break-points: a jump with a change of slope") {
  const jump_data d(false);
  const lm::fitted_model f =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_and_jump_change)), d.table, likelihood_options());
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const numbers unit(d.y.size(), 1.0), v = distinct(d.z);
  double lowest = std::numeric_limits<double>::infinity(), lower = 0.0;
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {  // two lines: the place inside a cell changes only their coordinates
    const double rss = regress({unit, d.z, beyond(d.z, v[k]), after(d.z, v[k])}, d.y).rss;
    if (rss < lowest) lowest = rss, lower = v[k];
  }
  CHECK(f.break_point_table().numbers("between_lower")[0] == lower);
  check_close("slope and jump: sigma", constant(f, "sigma"), std::sqrt(lowest / static_cast<double>(d.y.size())), 1e-7);
}

TEST_CASE("fit, common break-points: the marginal criterion takes a jump whose coefficients are on it") {
  const jump_data d(false);
  const best_jump best = search_jump(d, false);
  lm::model_description m = model_of(lm::intercept_term().role(lm::on_criterion) + breaks(lm::jump_change).change(lm::intercept_term().role(lm::on_criterion)));
  const lm::fitted_model f = lm::fit(m, d.table);
  check_place(f, best);
  check_close("jump on the criterion: change", coefficient(f, "mu.change[1]", "intercept"), best.beyond - best.before, 1e-6);
  CHECK(criterion_number(f, "marginal_aic", "degrees_of_freedom") == doctest::Approx(4.0));
}

TEST_CASE("fit, common break-points: the marginal criterion integrates the coefficients of a jump and counts its place") {
  const jump_data d(false);
  for (const bool with_slope : {false, true}) {
    CAPTURE(with_slope);
    const restricted_jump best = search_restricted(d, with_slope);
    const lm::term_sum mean = with_slope ? one() + lm::linear_term("z") + breaks(lm::slope_and_jump_change) : one() + breaks(lm::jump_change);
    const lm::fitted_model f = lm::fit(model_of(mean), d.table);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.criterion().kind == lm::criterion_kind::laplace_marginal);
    CHECK(f.break_point_table().numbers("between_lower")[0] == best.lower);
    check_close("integrated jump: value", f.criterion().value, best.value, 1e-10);
    check_close("integrated jump: sigma", constant(f, "sigma"), best.sigma, 1e-6);
    // sigma, the coefficients and the place
    CHECK(criterion_number(f, "marginal_aic", "degrees_of_freedom") == doctest::Approx(with_slope ? 6.0 : 4.0));
  }
}

TEST_CASE("fit, common break-points: two jumps beside a random intercept, integrated, saved and read again") {
  et::rng r(23);
  numbers y, z, u;
  std::vector<int> g;
  for (int k = 0; k < 8; ++k) u.push_back(0.8 * r.norm());
  for (int i = 0; i < 120; ++i) {
    z.push_back(10.0 * (i + r.unif()) / 120.0), g.push_back(i % 8);
    y.push_back(1.0 + (z.back() > 3.3 ? 1.2 : 0.0) - (z.back() > 6.7 ? 0.9 : 0.0) + u[static_cast<std::size_t>(i % 8)] + 0.4 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z), t.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f", "g", "h"});
  const lm::fitted_model f = lm::fit(model_of(one() + lm::random_term("g") + breaks(lm::jump_change, 2)), t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const numbers place = f.break_point_table().numbers("position");
  CHECK(place[0] == doctest::Approx(3.3).epsilon(0.05));
  CHECK(place[1] == doctest::Approx(6.7).epsilon(0.05));
  // two numbers on the criterion, three coefficients, two places
  CHECK(criterion_number(f, "marginal_aic", "degrees_of_freedom") == doctest::Approx(7.0));
  save_test::check_saved(f, &t);
  // the same predictor as the steps given as data
  lm::data_table with = t;
  with.add_column("first", after(z, place[0])), with.add_column("second", after(z, place[1]));
  const lm::fitted_model known = lm::fit(model_of(one() + lm::random_term("g") + lm::linear_term("first") + lm::linear_term("second")), with);
  CHECK(coefficient(f, "mu.change[1]", "intercept") == doctest::Approx(coefficient(known, "mu", "first")).epsilon(1e-2));
  // each place takes one from what the variance is divided by: 120 less 2 more
  CHECK(constant(f, "sigma") > constant(known, "sigma"));
}

TEST_CASE("fit, common break-points: a jump with effects of a grouping alone does not count its place") {
  et::rng r(29);
  numbers y, z, u;
  std::vector<int> g;
  for (int k = 0; k < 8; ++k) u.push_back(2.0 * r.norm());
  for (int i = 0; i < 160; ++i) {
    z.push_back(10.0 * (i + r.unif()) / 160.0), g.push_back(i % 8);
    y.push_back(1.0 + (z.back() > 4.5 ? u[static_cast<std::size_t>(i % 8)] : 0.0) + 0.4 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z), t.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f", "g", "h"});
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change).change(lm::random_term("g"))), t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  lm::data_table with = t;
  with.add_column("step", after(z, f.break_point_table().numbers("position")[0]));
  const lm::fitted_model known = lm::fit(model_of(one() + lm::random_term("g", lm::column_list("step"))), with);
  // the same criterion as with the step given as data: no coefficient shared by the rows changes at the place
  check_close("jump of effects alone: value", f.criterion().value, known.criterion().value, 1e-9);
  CHECK(constant(f, "sigma") == doctest::Approx(constant(known, "sigma")).epsilon(1e-5));
}

TEST_CASE("fit: common break-point, the likelihood ratio test") {
  const jump_data d(false);
  lm::data_table t = d.table;
  numbers x;
  et::rng r(5);
  for (std::size_t i = 0; i < d.z.size(); ++i) x.push_back(r.norm());
  t.add_column("x", x);
  const auto of = [&](const lm::term_sum& mean) {
    const lm::fitted_model f = lm::fit(model_of(mean), t, likelihood_options());
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    return f;
  };
  const lm::fitted_model level = of(one()), jump = of(one() + breaks(lm::jump_change)),
                         beside = of(one() + lm::linear_term("x") + breaks(lm::jump_change)),
                         both = of(one() + breaks(lm::slope_and_jump_change)), slope = of(one() + breaks());
  // the same jump in both: an ordinary coefficient more
  const lm::result_table a = lm::likelihood_ratio_test(jump, beside);
  CHECK(a.numbers("added_coefficients")[0] == 1.0);
  CHECK(a.text("reference")[0] == "chi-squared(1)");
  const double statistic = 2.0 * (jump.criterion().value - beside.criterion().value);
  CHECK(a.numbers("p_value")[0] == doctest::Approx(std::erfc(std::sqrt(0.5 * statistic))).epsilon(1e-10));
  // nothing to integrate: the same numbers as on the marginal criterion with every coefficient on it, the place counted in both
  const auto out = [] { return lm::intercept_term().role(lm::on_criterion); };
  const lm::fitted_model same = lm::fit(model_of(out() + breaks(lm::jump_change).change(out())), t,
                                        {.method = lm::fit_method::marginal_laplace, .inner_tolerance = 1e-12});
  REQUIRE(same.criterion().kind == lm::criterion_kind::laplace_marginal);
  const lm::result_table side = lm::information_criterion_comparison({{"jump", jump}, {"same", same}});
  CHECK(side.text("no_marginal_because")[1].empty());
  // the intercept, the change, the place and sigma
  check_close("jump, nothing to integrate: marginal AIC", side.numbers("marginal_aic")[0], 8.0 + 2.0 * jump.criterion().value, 1e-12);
  check_close("jump, on the criterion: marginal AIC", side.numbers("marginal_aic")[1], side.numbers("marginal_aic")[0], 1e-9);
  CHECK(lm::likelihood_ratio_test(same, beside).numbers("added_coefficients")[0] == 1.0);
  // a break-point more: the change and its place, and no law
  const lm::result_table b = lm::likelihood_ratio_test(level, jump);
  CHECK(b.numbers("added_coefficients")[0] == 2.0);
  CHECK(b.numbers("statistic")[0] > 0.0);
  CHECK(std::isnan(b.numbers("p_value")[0]));
  CHECK(b.text("no_p_value_because")[0].find("a break-point that only the larger model has") != std::string::npos);
  CHECK(std::isnan(lm::likelihood_ratio_test(level, slope).numbers("p_value")[0]));
  CHECK(lm::likelihood_ratio_test(jump, both).text("no_p_value_because")[0].find("another kind of change") != std::string::npos);
  CHECK(error_of([&] { (void)lm::likelihood_ratio_test(slope, jump); }).code() == lm::model_error_code::not_applicable);
  CHECK(error_of([&] { (void)lm::likelihood_ratio_test(jump, level); }).code() == lm::model_error_code::not_applicable);
}
