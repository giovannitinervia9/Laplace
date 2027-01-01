// predict() and term_table() after a fit with break-points by subject, against curves written here from the tables of the fit.
#include "on_device.hpp"
#include "fit_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

constexpr int subjects = 16, rows = 12;

struct columns {
  numbers y, z, w;
  std::vector<int> subject;  // by level
  labels names;

  lm::data_table table(bool with_response = true, bool with_subject = true) const {
    lm::data_table t;
    if (with_response) t.add_column("y", y);
    t.add_column("z", z);
    t.add_column("w", w);
    if (with_subject) t.add_factor("id", subject, names);
    return t;
  }
};

// a level, a slope, and in each subject a change of slope and a jump at 5 + w plus an effect; `second`: a jump at 8 as well
columns simulated(bool second) {
  et::rng r(311);
  columns d;
  for (int g = 0; g < subjects; ++g) d.names.push_back("s" + std::to_string(g + 1));
  d.names.push_back("without rows");
  for (int g = 0; g < subjects; ++g) {
    const double w = r.unif() - 0.5, level = 1.0 + 0.5 * r.norm(), psi = (second ? 3.0 : 5.0) + w + 0.6 * r.norm();
    for (int j = 0; j < rows; ++j) {
      const double z = 10.0 * (j + r.unif()) / rows;
      double mu = level + 0.2 * z + (z > psi ? 1.5 : 0.0) + (second ? (z > 7.5 + 0.4 * w ? 2.0 : 0.0) : 0.5 * std::max(z - psi, 0.0));
      d.y.push_back(mu + 0.4 * r.norm()), d.z.push_back(z), d.w.push_back(w), d.subject.push_back(g);
    }
  }
  return d;
}

lm::fit_options quick() {
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.points = 256, .max_points = 256, .tolerance = 10.0, .places = 3, .intervals = false};
  return o;
}

struct one_break_point {
  columns d = simulated(false);
  lm::fitted_model f;

  static lm::model_description model() {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::random_term("id") +
                        lm::break_point_term("z", {.kind = lm::slope_and_jump_change})
                            .position(lm::intercept_term() + lm::linear_term("w") + lm::random_term("id"));
    return m;
  }
  one_break_point() : f(lm::fit(model(), d.table(), quick())) {}

  // the shared coefficients, as the test of the curve reads them
  std::array<std::size_t, 6> at() const {
    const auto row = [&](const char* equation, const char* label) {
      return row_of(f.coefficient_table(), {{"equation", equation}, {"label", label}});
    };
    return {row("mu", "intercept"), row("mu", "z"), row("mu.change[1]", "intercept"), row("mu.jump[1]", "intercept"),
            row("mu.position[1]", "intercept"), row("mu.position[1]", "w")};
  }
  static double curve(const std::array<double, 6>& c, double z, double w, double u = 0.0) {
    const double psi = c[4] + c[5] * w + u;
    return c[2] * std::max(z - psi, 0.0) + (z > psi ? c[3] : 0.0);
  }
};
const one_break_point& one() {
  static const one_break_point o;
  return o;
}

// the deviation of a subject in the effect table, in the level or in the position
double deviation(const lm::fitted_model& f, const std::string& equation, const std::string& level) {
  const lm::result_table t = f.effect_table();
  return t.numbers("estimate")[row_of(t, {{"equation", equation}, {"level", level}})];
}

const std::vector<lm::predicted_quantity> both{lm::predicted_link_values(), lm::predicted_parameters()};

}  // namespace

TEST_CASE("break-points on new rows: predict() at the rows of the fit gives their fitted values, in any order" * doctest::skip(on_device)) {
  const one_break_point& o = one();
  REQUIRE(o.f.certificate().state == lm::certificate_state::converged);
  columns back = o.d;
  std::ranges::reverse(back.z), std::ranges::reverse(back.w), std::ranges::reverse(back.subject);
  std::ranges::reverse(back.names);
  for (int& g : back.subject) g = subjects - g;  // the same subjects among levels in another order
  const lm::result_table fitted = o.f.fitted_value_table(both), there = o.f.predict(back.table(false), {.quantities = both});
  for (const char* name : {"link(mu)", "mu", "sigma"})
    for (std::size_t i = 0; i < o.d.z.size(); ++i)
      check_close(name, there.numbers(name)[o.d.z.size() - 1 - i], fitted.numbers(name)[i], 1e-14);
}

TEST_CASE("break-points on new rows: the curve of a subject, of the average one and of a new one" * doctest::skip(on_device)) {
  const one_break_point& o = one();
  const auto at = o.at();
  std::array<double, 6> c{};
  for (std::size_t k = 0; k < 6; ++k) c[k] = o.f.coefficient_table().numbers("estimate")[at[k]];

  columns n;
  n.names = {"s3", "nobody", "without rows"};
  for (const double z : {0.5, 4.0, 5.2, 6.5, 12.0})
    for (const double w : {-0.4, 0.3}) n.z.push_back(z), n.w.push_back(w), n.subject.push_back(0);
  const double level = deviation(o.f, "mu", "s3"), place = deviation(o.f, "mu.position[1]", "s3");
  REQUIRE(std::fabs(place) > 0.01);
  const lm::result_table own = o.f.predict(n.table(false));
  const lm::result_table average = o.f.predict(n.table(false), {.effects = lm::effect_reading::at_zero});
  for (std::size_t i = 0; i < n.z.size(); ++i) {
    const double line = c[0] + c[1] * n.z[i];
    check_close("subject", own.numbers("mu")[i], line + level + o.curve(c, n.z[i], n.w[i], place), 1e-14);
    check_close("average", average.numbers("mu")[i], line + o.curve(c, n.z[i], n.w[i]), 1e-14);
  }

  for (const int unknown : {1, 2}) {  // not in the fit, or without rows in it
    std::ranges::fill(n.subject, unknown);
    const lm::model_error e = error_of([&] { (void)o.f.predict(n.table(false)); });
    CHECK(e.code() == code::unknown_label);
    CHECK(o.f.predict(n.table(false), {.new_levels = lm::new_level_rule::at_zero}).numbers("mu") == average.numbers("mu"));
  }
}

TEST_CASE("break-points on new rows: the table of the term, with standard errors for the average subject" * doctest::skip(on_device)) {
  const one_break_point& o = one();
  const auto at = o.at();
  std::array<double, 6> c{};
  for (std::size_t k = 0; k < 6; ++k) c[k] = o.f.coefficient_table().numbers("estimate")[at[k]];
  const std::string term = "break_point(z)";
  columns n;
  n.names = {"s5"};
  for (const double z : {0.5, 4.0, 6.5, 9.0, 12.0})
    for (const double w : {-0.4, 0.3}) n.z.push_back(z), n.w.push_back(w), n.subject.push_back(0);

  const lm::named_covariance v = o.f.criterion_covariance();
  const std::size_t N = v.names.row_count(), H = o.f.hyper_table().row_count();
  const lm::result_table average = o.f.term_table("mu", term, n.table(false, false));
  int beyond = 0;
  for (std::size_t i = 0; i < n.z.size(); ++i) {
    check_close("average curve", average.numbers("estimate")[i], o.curve(c, n.z[i], n.w[i]), 1e-14);
    // the derivatives of the curve by differences: away from the break-point the jump does not move
    std::array<double, 6> slope{};
    for (std::size_t k = 0; k < 6; ++k) {
      std::array<double, 6> up = c, down = c;
      up[k] += 1e-4, down[k] -= 1e-4;
      slope[k] = (o.curve(up, n.z[i], n.w[i]) - o.curve(down, n.z[i], n.w[i])) / 2e-4;
    }
    double variance = 0.0;
    for (std::size_t a = 0; a < 6; ++a)
      for (std::size_t b = 0; b < 6; ++b) variance += slope[a] * slope[b] * v.values[(H + at[a]) * N + H + at[b]];
    check_close("error of the average curve", average.numbers("standard_error")[i], std::sqrt(variance), 1e-10);
    beyond += variance > 0.0;
  }
  CHECK(beyond >= 4);
  CHECK(beyond < static_cast<int>(n.z.size()));

  CHECK(average.text("covariance")[0] == "conditional");
  CHECK(error_of([&] {
          (void)o.f.term_table("mu", term, n.table(false), lm::covariance_kind::with_criterion_uncertainty);
        }).code() == code::not_applicable);
  const lm::result_table own = o.f.term_table("mu", term, n.table(false));
  const double place = deviation(o.f, "mu.position[1]", "s5");
  for (std::size_t i = 0; i < n.z.size(); ++i) {
    check_close("curve of a subject", own.numbers("estimate")[i], o.curve(c, n.z[i], n.w[i], place), 1e-14);
    CHECK(std::isfinite(own.numbers("standard_error")[i]));
    if (n.z[i] <= c[4] + c[5] * n.w[i] + place) CHECK(own.numbers("standard_error")[i] == 0.0);
  }

  // the other terms of the model, and those of the equations of the break-point
  const numbers& error = o.f.coefficient_table().numbers("standard_error");
  const lm::result_table line = o.f.term_table("mu", "linear(z)", n.table(false));
  const lm::result_table inner = o.f.term_table("mu.position[1]", "linear(w)", n.table(false));
  for (std::size_t i = 0; i < n.z.size(); ++i) {
    check_close("line", line.numbers("estimate")[i], c[1] * n.z[i], 1e-14);
    check_close("error of the line", line.numbers("standard_error")[i], error[at[1]] * n.z[i], 1e-14);
    check_close("error in the position", inner.numbers("standard_error")[i], error[at[5]] * std::fabs(n.w[i]), 1e-14);
  }

  n.names = {"nobody"};
  CHECK(error_of([&] { (void)o.f.term_table("mu", term, n.table(false)); }).code() == code::unknown_label);
  lm::data_table without_w;
  without_w.add_column("z", n.z);
  CHECK(error_of([&] { (void)o.f.term_table("mu", term, without_w); }).code() == code::unknown_name);
  const lm::model_error e = error_of([&] { (void)o.f.term_table("mu", "break_point(w)", n.table(false)); });
  CHECK(std::string(e.what()).find("`" + term + "`") != std::string::npos);
}

TEST_CASE("break-points on new rows: two break-points, with jumps and with changes of slope" * doctest::skip(on_device)) {
  const columns d = simulated(true);
  for (const lm::break_point_change kind : {lm::jump_change, lm::slope_change}) {
    CAPTURE(static_cast<int>(kind));
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") +
                        lm::break_point_term("z", {.kind = kind, .count = 2}).position(lm::intercept_term() + lm::random_term("id"));
    lm::fit_options o = quick();
    o.iteration_budget = 2;  // the tables hold at any estimate
    o.starts = {{"mu.position[1]", "intercept", "intercept", 3.0}, {"mu.position[2]", "intercept", "intercept", 7.5}};
    const lm::fitted_model f = lm::fit(m, d.table(), o);
    const lm::result_table fitted = f.fitted_value_table(), there = f.predict(d.table(false));
    const lm::result_table& s = f.subject_break_points();
    const lm::result_table own = f.term_table("mu", "break_point(z)", d.table(false));
    REQUIRE(s.row_count() == 2 * subjects);
    for (std::size_t i = 0; i < d.z.size(); ++i) {
      check_close("fitted", there.numbers("mu")[i], fitted.numbers("mu")[i], 1e-14);
      double v = 0.0;
      for (std::size_t k = 0; k < 2; ++k) {
        const std::size_t r = k * subjects + static_cast<std::size_t>(d.subject[i]);
        const double after = d.z[i] - s.numbers("position")[r];
        v += s.numbers("change")[r] * (kind == lm::jump_change ? (after > 0.0 ? 1.0 : 0.0) : std::max(after, 0.0));
      }
      check_close("term", own.numbers("estimate")[i], v, 1e-14);
    }
  }
}
