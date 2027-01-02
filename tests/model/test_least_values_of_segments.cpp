// The least number of different values of the column before, between and after places common to all the rows: the places of a
// fit against least squares over every admissible place, its confidence sets, and a scale that goes to zero on a few rows.
#include "common_break_point_data.hpp"
#include "save_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

using namespace common_break_point_test;

namespace {

const lm::fitted_quantity place_1{"mu.position[1]", "intercept", "intercept"};

lm::fit_options with_least(int values) {
  lm::fit_options o = likelihood_options();
  o.least_distinct_values_per_segment = values;
  return o;
}

// 40 rows with 30 different values of z, the first ten twice: a jump of `size` after the fifth of them
struct early_change {
  numbers y, z;
  lm::data_table table;
  explicit early_change(double size) {
    et::rng r(7);
    for (int i = 0; i < 40; ++i) {
      z.push_back(i < 20 ? i / 2 : i - 10);
      y.push_back((z.back() > 4.0 ? size : 0.0) + 0.5 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

// the value, by its number from zero, after which a jump has the lowest residual sum of squares, with `least` on each side
std::size_t best_jump(const numbers& z, const numbers& y, std::size_t least) {
  const numbers v = distinct(z), unit(z.size(), 1.0);
  std::size_t best = 0;
  double lowest = std::numeric_limits<double>::infinity();
  for (std::size_t k = least - 1; k + least < v.size(); ++k) {
    const double rss = regress({unit, after(z, v[k])}, y).rss;
    if (rss < lowest) lowest = rss, best = k;
  }
  return best;
}

// 80 rows: a line in the logarithm of sigma with a change of slope at 4, and a mean with a smooth and a lasso
struct scale_data {
  lm::data_table table;
  scale_data() {
    constexpr int n = 80;
    et::rng r(12345);
    numbers y, z, t, x;
    for (int i = 0; i < n; ++i) {
      z.push_back(8.0 * i / (n - 1.0));
      t.push_back(6.283185307179586 * r.unif());
      x.push_back(r.norm()), x.push_back(r.norm());
      const double mu = 1.0 + 0.5 * std::sin(t.back()) + 0.6 * x[x.size() - 2];
      y.push_back(mu + std::exp(-0.6 + 0.05 * z.back() + 0.35 * std::max(0.0, z.back() - 4.0)) * r.norm());
    }
    table.add_column("y", std::move(y)), table.add_column("z", std::move(z)), table.add_column("t", std::move(t));
    table.add_matrix("X", std::move(x), n, 2, lm::matrix_order::row_major);
  }
};

}  // namespace

TEST_CASE("least values of a segment: a jump against every admissible place") {
  const early_change d(1.5);
  const numbers v = distinct(d.z);
  REQUIRE(v.size() == 30);
  numbers y = d.y;
  y[0] = y[1] = 9.0;  // the two rows of the first value
  lm::data_table far = d.table;
  far.remove_column("y"), far.add_column("y", y);
  const auto check = [&](const lm::data_table& table, const numbers& response, int least) {
    CAPTURE(least);
    const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), table, with_least(least));
    CAPTURE(f.certificate().reason);
    CHECK(f.plan().options.least_distinct_values_per_segment == least);
    const std::size_t k = best_jump(d.z, response, static_cast<std::size_t>(least));
    CHECK(f.break_point_table().numbers("between_lower")[0] == v[k]);
    CHECK(f.break_point_table().numbers("between_upper")[0] == v[k + 1]);
    return k;
  };
  CHECK(check(d.table, d.y, 3) == 4);
  CHECK(check(d.table, d.y, 12) >= 11);
  CHECK(check(far, y, 1) == 0);
  CHECK(check(far, y, 2) == 1);

  const lm::fitted_model usual = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  CHECK(usual.plan().options.least_distinct_values_per_segment == 3);
  CHECK(usual.break_point_table().numbers("between_lower")[0] == v[4]);
}

TEST_CASE("least values of a segment: a slope that changes too near the end stops at the last place") {
  numbers y, z;
  et::rng r(3);
  for (int i = 0; i < 50; ++i) z.push_back(i), y.push_back(0.4 * std::max(i - 42.0, 0.0) + 0.1 * r.norm());
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);
  const lm::model_description m = model_of(one() + lm::linear_term("z") + breaks());
  const lm::fitted_model near = lm::fit(m, table, with_least(3));
  CHECK(near.certificate().state == lm::certificate_state::converged);
  check_close("slope: place", near.break_point_table().numbers("position")[0], search_slope(z, y).place, 1e-6);
  const lm::fitted_model held = lm::fit(m, table, with_least(15));
  CAPTURE(held.certificate().reason);
  CHECK(held.certificate().state == lm::certificate_state::boundary);
  const double place = held.break_point_table().numbers("position")[0];
  CHECK(place > 34.0 - 1e-9);  // 15 values, 35 to 49, are beyond it
  CHECK(place < 35.0);
}

TEST_CASE("least values of a segment: the confidence set reaches the places of the fit, saved or not") {
  const early_change d(0.0);
  const numbers v = distinct(d.z);
  const lm::model_description m = model_of(one() + breaks(lm::jump_change));
  for (const int least : {3, 12}) {
    CAPTURE(least);
    const lm::fitted_model f = lm::fit(m, d.table, with_least(least));
    const lm::result_table set = lm::confidence_intervals(f, d.table, {place_1});
    REQUIRE(set.row_count() == 1);  // without a change no place is rejected
    CHECK(set.text("lower_state")[0] == "domain_end");
    CHECK(set.text("upper_state")[0] == "domain_end");
    CHECK(set.numbers("lower")[0] == v[static_cast<std::size_t>(least - 1)]);
    CHECK(set.numbers("upper")[0] == v[v.size() - static_cast<std::size_t>(least)]);
    const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
    CHECK(back.plan() == f.plan());
    CHECK(save_test::same_table(lm::confidence_intervals(back, d.table, {place_1}), set));
  }
}

TEST_CASE("least values of a segment: a scale that goes to zero on the first rows") {
  const scale_data d;
  lm::model_description m = model_of(one() + lm::smooth_term("t", {.dimension = 6, .hyper = {{"lambda", lm::hold_value(1.0)}}}) +
                                     lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(5.0)})));
  m.parameter("sigma") = one() + lm::linear_term("z") + breaks();
  const auto fit_with = [&](std::optional<int> least) {
    return lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood, .least_distinct_values_per_segment = least});
  };
  // the mean passes through the four rows before the place, and their sigma goes to zero
  const lm::fitted_model usual = fit_with({});
  CHECK(usual.certificate().state == lm::certificate_state::unknown);
  CHECK(usual.break_point_table().numbers("position")[0] < 0.4);
  CHECK(usual.certificate().common_break_points->status == "not_located");
  for (const int least : {5, 10, 20}) {
    CAPTURE(least);
    const lm::fitted_model f = fit_with(least);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(std::fabs(f.break_point_table().numbers("position")[0] - 2.9367) < 1e-3);
    CHECK(std::fabs(f.criterion().value - 118.6193) < 1e-3);
  }
}
