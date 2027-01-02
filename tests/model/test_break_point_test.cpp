// Tests of break_point_test(): score and bootstrap against least squares, one and two changes, jumps, refusals, a stop, and a
// Poisson model with random effects.
#include "common_break_point_data.hpp"

#include <laplace/engine/break_point_scan.hpp>
#include <laplace/model/break_point_test.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace common_break_point_test;

namespace {

struct line_data {
  numbers y, z;
  lm::data_table table;
  explicit line_data(int n = 80, double sd = 0.35, unsigned seed = 31) {
    et::rng r(seed);
    for (int i = 0; i < n; ++i) {
      z.push_back(20.0 * (i + r.unif()) / n);
      y.push_back(1.0 + 0.5 * z.back() + sd * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

struct jump_sample {
  numbers y, z;
  lm::data_table table;
  explicit jump_sample(unsigned seed) {
    et::rng r(seed);
    constexpr int n = 60;
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      y.push_back((z.back() > 4.0 ? 1.1 : 0.0) + 0.8 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

// Poisson, by inversion.
double poisson_count(et::rng& r, double mean) {
  double k = 0.0, p = std::exp(-mean), u = r.unif() - p;
  while (u > 0.0) p *= mean / ++k, u -= p;
  return k;
}

struct ref_scan {
  double statistic = -1.0;
  double place = std::numeric_limits<double>::quiet_NaN();
};

numbers candidate_places(const numbers& z, lm::break_point_change kind, const numbers& found_places, std::ptrdiff_t least = 3) {
  const numbers v = distinct(z);
  const auto n_distinct = static_cast<std::ptrdiff_t>(v.size());
  const auto left_count = [&](double c) {
    return static_cast<std::ptrdiff_t>(std::upper_bound(v.begin(), v.end(), c) - v.begin());
  };
  std::vector<std::ptrdiff_t> found_left;
  found_left.reserve(found_places.size());
  for (const double p : found_places) found_left.push_back(left_count(p));

  const auto admissible = [&](double c) {
    const std::ptrdiff_t left = left_count(c);
    if (left < least || n_distinct - left < least) return false;
    for (const std::ptrdiff_t fl : found_left) {
      const std::ptrdiff_t gap = left >= fl ? left - fl : fl - left;
      if (gap < least) return false;
    }
    return true;
  };

  numbers raw;
  if (kind == lm::slope_change) {
    raw = le::evenly_spaced_places(z);
  } else {
    for (std::size_t m = 0; m + 1 < v.size(); ++m) raw.push_back(0.5 * (v[m] + v[m + 1]));
  }
  numbers out;
  for (const double c : raw)
    if (admissible(c)) out.push_back(c);
  return out;
}

// Reference score statistic T(c) = n (rss(X0) - rss(X0, N(c))) / rss(X0) over all admissible candidate places.
ref_scan reference_scan(const numbers& z, const numbers& y, bool has_z, lm::break_point_change found_kind,
                        const numbers& found_places, lm::break_point_change new_kind,
                        std::ptrdiff_t least = 3) {
  const numbers unit(z.size(), 1.0);
  std::vector<numbers> x0{unit};
  if (has_z) x0.push_back(z);
  for (const double c : found_places) {
    if (found_kind == lm::slope_change || found_kind == lm::slope_and_jump_change) x0.push_back(beyond(z, c));
    x0.push_back(after(z, c));
  }
  const double rss0 = regress(x0, y).rss;
  const double n = static_cast<double>(y.size());

  ref_scan best;
  for (const double c : candidate_places(z, new_kind, found_places, least)) {
    std::vector<numbers> x1 = x0;
    if (new_kind == lm::slope_change || new_kind == lm::slope_and_jump_change) x1.push_back(beyond(z, c));
    if (new_kind == lm::jump_change || new_kind == lm::slope_and_jump_change) x1.push_back(after(z, c));
    const double rss1 = regress(x1, y).rss;
    const double t = n * (rss0 - rss1) / rss0;
    if (t > best.statistic) best = {t, c};
  }
  return best;
}

// Best single jump place by least squares over every admissible interval.
double best_single_jump_place(const numbers& z, const numbers& y) {
  const numbers unit(z.size(), 1.0), v = distinct(z);
  double best_rss = std::numeric_limits<double>::infinity();
  double best_c = 0.0;
  for (std::size_t m = 2; m + 3 < v.size(); ++m) {
    const double c = 0.5 * (v[m] + v[m + 1]);
    const double rss = regress({unit, after(z, c)}, y).rss;
    if (rss < best_rss) {
      best_rss = rss;
      best_c = c;
    }
  }
  return best_c;
}

}  // namespace

TEST_CASE("break-point test: no change against one, slope by the score") {
  const line_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z")), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = lm::break_point_test(f, d.table, {"mu", "z"});
  REQUIRE(t.row_count() == 1);
  CHECK(t.numbers("break_points")[0] == 0.0);
  CHECK(t.text("method")[0] == "score");
  CHECK(t.text("state")[0] == "computed");
  CHECK(t.numbers("samples")[0] == 0.0);
  CHECK(t.numbers("samples_used")[0] == 0.0);
  CHECK(t.numbers("samples_left_out")[0] == 0.0);

  const ref_scan ref = reference_scan(d.z, d.y, true, lm::slope_change, {}, lm::slope_change);
  check_close("no change, slope: statistic", t.numbers("statistic")[0], ref.statistic, 1e-6);
  CHECK(std::fabs(t.numbers("place")[0] - ref.place) <= 1e-12);
  CHECK(t.numbers("p_value")[0] > 0.0);
  CHECK(t.numbers("p_value")[0] <= 1.0);

  const slope_data changed;
  const lm::fitted_model fc = lm::fit(model_of(one() + lm::linear_term("z")), changed.table, likelihood_options());
  CAPTURE(fc.certificate().reason);
  REQUIRE(fc.certificate().state == lm::certificate_state::converged);
  const lm::result_table tc = lm::break_point_test(fc, changed.table, {"mu", "z"});
  REQUIRE(tc.row_count() == 1);
  CHECK(tc.text("state")[0] == "computed");
  CHECK(tc.numbers("p_value")[0] < 0.001);
}

TEST_CASE("break-point test: one change against two, slope") {
  const slope_data d(120, true);

  const lm::fitted_model f1 = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f1.certificate().reason);
  REQUIRE(f1.certificate().state == lm::certificate_state::converged);
  const numbers places1 = f1.break_point_table().numbers("position");
  REQUIRE(places1.size() == 1);

  const lm::result_table t1 = lm::break_point_test(f1, d.table, {"mu", "z"});
  REQUIRE(t1.row_count() == 1);
  CHECK(t1.numbers("break_points")[0] == 1.0);
  CHECK(t1.text("method")[0] == "score");
  CHECK(t1.text("state")[0] == "computed");
  const ref_scan ref1 = reference_scan(d.z, d.y, true, lm::slope_change, places1, lm::slope_change);
  check_close("one change, slope: statistic", t1.numbers("statistic")[0], ref1.statistic, 1e-5);
  CHECK(t1.numbers("p_value")[0] < 0.01);

  const lm::fitted_model f2 =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_change, 2)), d.table, likelihood_options());
  CAPTURE(f2.certificate().reason);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);
  const numbers places2 = f2.break_point_table().numbers("position");
  REQUIRE(places2.size() == 2);

  const lm::result_table t2 = lm::break_point_test(f2, d.table, {"mu", "z"});
  REQUIRE(t2.row_count() == 1);
  CHECK(t2.numbers("break_points")[0] == 2.0);
  CHECK(t2.text("method")[0] == "score");
  CHECK(t2.text("state")[0] == "computed");
  const ref_scan ref2 = reference_scan(d.z, d.y, true, lm::slope_change, places2, lm::slope_change);
  check_close("two changes, slope: statistic", t2.numbers("statistic")[0], ref2.statistic, 1e-5);
  CHECK(t2.numbers("p_value")[0] > 0.05);
}

TEST_CASE("break-point test: jump and slope with jump, the statistic") {
  const jump_sample d(91);

  for (const lm::break_point_change kind : {lm::jump_change, lm::slope_and_jump_change}) {
    const bool has_z = kind == lm::slope_and_jump_change;
    const lm::term_sum mean = has_z ? one() + lm::linear_term("z") : one();
    const lm::fitted_model f = lm::fit(model_of(mean), d.table, likelihood_options());
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::break_point_test_request req{"mu", "z", kind, lm::break_point_test_method::score, 199, 1};
    const lm::result_table t = lm::break_point_test(f, d.table, req);
    REQUIRE(t.row_count() == 1);
    CHECK(t.numbers("break_points")[0] == 0.0);
    CHECK(t.text("method")[0] == "score");
    CHECK(t.text("state")[0] == "computed");

    const ref_scan ref = reference_scan(d.z, d.y, has_z, kind, {}, kind);
    check_close(has_z ? "slope and jump: statistic" : "jump: statistic", t.numbers("statistic")[0], ref.statistic, 1e-6);
    CHECK(std::fabs(t.numbers("place")[0] - ref.place) <= 1e-12);

    const lm::result_table t_same = lm::break_point_test(f, d.table, req);
    CHECK(t_same.numbers("p_value")[0] == t.numbers("p_value")[0]);

    const lm::result_table t_other =
        lm::break_point_test(f, d.table, {"mu", "z", kind, lm::break_point_test_method::score, 199, 2});
    CHECK(std::fabs(t_other.numbers("p_value")[0] - t.numbers("p_value")[0]) <= 0.03);
  }
}

TEST_CASE("break-point test: the least values of a segment") {
  // a change near an end: with 3 values on a side the largest statistic is there, with 15 it is elsewhere
  et::rng r(5);
  numbers y, z;
  for (int i = 0; i < 80; ++i) {
    z.push_back(20.0 * (i + r.unif()) / 80.0);
    y.push_back(1.0 + 0.2 * z.back() + 2.0 * std::max(z.back() - 18.5, 0.0) + 0.35 * r.norm());
  }
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);
  const auto score = [](const std::string& column, lm::break_point_change kind, std::optional<int> least) {
    return lm::break_point_test_request{
        .equation = "mu", .column = column, .change = kind, .method = lm::break_point_test_method::score, .least_distinct_values_per_segment = least};
  };
  const lm::fitted_model line = lm::fit(model_of(one() + lm::linear_term("z")), table, likelihood_options());
  for (const lm::break_point_change kind : {lm::slope_change, lm::jump_change}) {
    const double usual = lm::break_point_test(line, table, score("z", kind, {})).numbers("place")[0];
    for (const int least : {1, 3, 15}) {
      CAPTURE(least);
      const lm::result_table t = lm::break_point_test(line, table, score("z", kind, least));
      const ref_scan ref = reference_scan(z, y, true, kind, {}, kind, least);
      check_close("no change: statistic", t.numbers("statistic")[0], ref.statistic, 1e-6);
      CHECK(std::fabs(t.numbers("place")[0] - ref.place) <= 1e-12);
      if (least == 3) CHECK(t.numbers("place")[0] == usual);
      if (least == 15) CHECK(t.numbers("place")[0] != usual);
    }
  }

  // with a change in the fit: the number of the test, smaller or larger than that of the fit, and that of the fit without one
  const lm::model_description m = model_of(one() + lm::linear_term("z") + breaks());
  lm::fit_options o = likelihood_options();
  for (const int own : {3, 15}) {
    o.least_distinct_values_per_segment = own;
    const slope_data d(120, true);
    const lm::fitted_model f = lm::fit(m, d.table, o);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const numbers places = f.break_point_table().numbers("position");
    for (const std::optional<int> least : {std::optional<int>{}, std::optional<int>{5}, std::optional<int>{30}}) {
      CAPTURE(own);
      CAPTURE(least.value_or(0));
      const lm::result_table t = lm::break_point_test(f, d.table, score("z", lm::slope_change, least));
      const ref_scan ref = reference_scan(d.z, d.y, true, lm::slope_change, places, lm::slope_change, least.value_or(own));
      check_close("one change: statistic", t.numbers("statistic")[0], ref.statistic, 1e-5);
      CHECK(std::fabs(t.numbers("place")[0] - ref.place) <= 1e-12);
    }
  }

  CHECK(error_of([&] { (void)lm::break_point_test(line, table, score("z", lm::slope_change, 0)); }).code() ==
        lm::model_error_code::invalid_number);
  const lm::model_error none = error_of([&] { (void)lm::break_point_test(line, table, score("z", lm::jump_change, 41)); });
  CHECK(none.code() == lm::model_error_code::not_applicable);
  CHECK(std::string(none.what()).find("at least 41 different values on each side") != std::string::npos);
}

TEST_CASE("break-point test: the bootstrap fits its samples with the least values of the fit") {
  et::rng r(61);
  numbers y, z;
  for (int i = 0; i < 40; ++i) z.push_back(i), y.push_back((i > 19 ? 1.0 : 0.0) + r.norm());
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);
  const lm::model_description m = model_of(one() + breaks(lm::jump_change));
  lm::fit_options o = likelihood_options();
  o.least_distinct_values_per_segment = 12;
  const lm::fitted_model f = lm::fit(m, table, o);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::break_point_test_request q{.equation = "mu", .column = "z", .change = lm::jump_change, .samples = 19, .seed = 3};
  q.least_distinct_values_per_segment = 4;
  const lm::result_table t = lm::break_point_test(f, table, q);
  CHECK(t.numbers("samples_used")[0] == 19.0);
  q.method = lm::break_point_test_method::score;
  const double observed = lm::break_point_test(f, table, q).numbers("statistic")[0];
  const lm::result_table draws = f.simulate(table, 19, 3);
  const auto as_large = [&](const lm::fit_options& options) {
    numbers out;
    for (int b = 1; b <= 19; ++b) {
      lm::data_table one_draw = table;
      one_draw.remove_column("y"), one_draw.add_column("y", draws.numbers("draw[" + std::to_string(b) + "]"));
      out.push_back(lm::break_point_test(lm::fit(m, one_draw, options), one_draw, q).numbers("statistic")[0]);
    }
    return out;
  };
  const numbers own = as_large(o), usual = as_large(likelihood_options());
  CHECK(own != usual);  // the samples tell the two rules apart
  const auto count = std::ranges::count_if(own, [&](double v) { return v >= observed; });
  CHECK(std::fabs(t.numbers("p_value")[0] - (1.0 + static_cast<double>(count)) / 20.0) <= 1e-12);
}

TEST_CASE("break-point test: the bootstrap counts what the test counts") {
  et::rng r(43);
  numbers y, z;
  constexpr int n = 40;
  for (int i = 0; i < n; ++i) {
    z.push_back(10.0 * (i + r.unif()) / n);
    y.push_back(1.0 + 0.5 * r.norm());
  }
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);

  const lm::fitted_model f = lm::fit(model_of(one()), table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::break_point_test_request req{"mu", "z", lm::jump_change, lm::break_point_test_method::automatic, 99, 5};
  const lm::result_table t = lm::break_point_test(f, table, req);
  REQUIRE(t.row_count() == 1);
  CHECK(t.numbers("break_points")[0] == 0.0);
  CHECK(t.text("method")[0] == "bootstrap");
  CHECK(t.text("state")[0] == "computed");
  CHECK(t.numbers("samples")[0] == 99.0);
  CHECK(t.numbers("samples_used")[0] == 99.0);
  CHECK(t.numbers("samples_left_out")[0] == 0.0);

  const double obs_stat = reference_scan(z, y, false, lm::jump_change, {}, lm::jump_change).statistic;
  const lm::result_table sim = f.simulate(table, 99, 5);
  int ge = 0;
  for (int b = 1; b <= 99; ++b) {
    const numbers& yb = sim.numbers("draw[" + std::to_string(b) + "]");
    const double tb = reference_scan(z, yb, false, lm::jump_change, {}, lm::jump_change).statistic;
    if (tb >= obs_stat) ++ge;
  }
  const double p_ref = static_cast<double>(1 + ge) / 100.0;
  CHECK(std::fabs(t.numbers("p_value")[0] - p_ref) <= 1e-12);

  const lm::result_table t2 = lm::break_point_test(f, table, req);
  CHECK(t.columns() == t2.columns());
}

TEST_CASE("break-point test: the bootstrap with one jump" * doctest::test_suite("slow")) {
  constexpr int n = 60;
  {
    et::rng r(59);
    numbers y, z;
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      y.push_back((z.back() > 5.0 ? 3.0 : 0.0) + r.norm());
    }
    lm::data_table table;
    table.add_column("y", y), table.add_column("z", z);

    const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), table, likelihood_options());
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::result_table t =
        lm::break_point_test(f, table, {"mu", "z", lm::jump_change, lm::break_point_test_method::automatic, 99, 7});
    REQUIRE(t.row_count() == 1);
    CHECK(t.numbers("break_points")[0] == 1.0);
    CHECK(t.text("method")[0] == "bootstrap");
    CHECK(t.text("state")[0] == "computed");

    const double c_obs = best_single_jump_place(z, y);
    const double obs_stat = reference_scan(z, y, false, lm::jump_change, {c_obs}, lm::jump_change).statistic;
    const lm::result_table sim = f.simulate(table, 99, 7);
    int ge = 0;
    for (int b = 1; b <= 99; ++b) {
      const numbers& yb = sim.numbers("draw[" + std::to_string(b) + "]");
      const double cb = best_single_jump_place(z, yb);
      const double tb = reference_scan(z, yb, false, lm::jump_change, {cb}, lm::jump_change).statistic;
      if (tb >= obs_stat) ++ge;
    }
    const double p_ref = static_cast<double>(1 + ge) / 100.0;
    CHECK(std::fabs(t.numbers("p_value")[0] - p_ref) <= 0.03);
    CHECK(t.numbers("p_value")[0] > 0.05);
  }

  {
    et::rng r(61);
    numbers y, z;
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      y.push_back((z.back() > 3.3 ? 3.5 : 0.0) + (z.back() > 6.7 ? 3.5 : 0.0) + 0.5 * r.norm());
    }
    lm::data_table table;
    table.add_column("y", y), table.add_column("z", z);

    const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), table, likelihood_options());
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::result_table t =
        lm::break_point_test(f, table, {"mu", "z", lm::jump_change, lm::break_point_test_method::automatic, 99, 7});
    REQUIRE(t.row_count() == 1);
    CHECK(t.text("state")[0] == "computed");
    CHECK(std::fabs(t.numbers("p_value")[0] - 0.01) <= 1e-12);
  }
}

TEST_CASE("break-point test: slope, score and bootstrap agree") {
  const line_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z")), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table by_score =
      lm::break_point_test(f, d.table, {"mu", "z", lm::slope_change, lm::break_point_test_method::score});
  const lm::result_table by_boot =
      lm::break_point_test(f, d.table, {"mu", "z", lm::slope_change, lm::break_point_test_method::bootstrap, 199, 1});
  REQUIRE(by_score.row_count() == 1);
  REQUIRE(by_boot.row_count() == 1);
  CHECK(by_score.text("method")[0] == "score");
  CHECK(by_boot.text("method")[0] == "bootstrap");
  CHECK(by_score.text("state")[0] == "computed");
  CHECK(by_boot.text("state")[0] == "computed");
  CHECK(std::fabs(by_score.numbers("p_value")[0] - by_boot.numbers("p_value")[0]) < 0.12);
}

TEST_CASE("break-point test: refusals and a stop") {
  const slope_data d(60);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  CHECK(error_of([&] { (void)lm::break_point_test(f, d.table, {"nu", "z"}); }).code() == code::unknown_name);
  CHECK(error_of([&] { (void)lm::break_point_test(f, d.table, {"mu", "w"}); }).code() == code::unknown_name);
  CHECK(error_of([&] { (void)lm::break_point_test(f, d.table, {"mu", "z", lm::jump_change}); }).code() ==
        code::not_applicable);
  CHECK(error_of([&] {
          (void)lm::break_point_test(f, d.table, {"mu", "z", lm::slope_change, lm::break_point_test_method::bootstrap, 18, 1});
        }).code() == code::invalid_number);

  {
    numbers y2 = d.y;
    y2[0] += 1.0;
    lm::data_table other;
    other.add_column("y", y2), other.add_column("z", d.z);
    CHECK(error_of([&] { (void)lm::break_point_test(f, other, {"mu", "z"}); }).code() == code::not_applicable);
  }

  {
    et::rng r(71);
    numbers z_ic, lo, hi;
    for (int i = 0; i < 60; ++i) {
      z_ic.push_back(10.0 * (i + r.unif()) / 60.0);
      const double yv = 1.0 + 0.5 * z_ic.back() + 0.5 * r.norm();
      lo.push_back(i % 3 == 0 ? yv - 0.2 : yv);
      hi.push_back(i % 3 == 0 ? yv + 0.2 : yv);
    }
    lm::data_table t_ic;
    t_ic.add_column("lo", lo), t_ic.add_column("hi", hi), t_ic.add_column("z", z_ic);
    lm::model_description m_ic;
    m_ic.response(lm::interval_response("lo", "hi"), lm::named_distrib("gaussian1"));
    m_ic.parameter("mu") = one() + lm::linear_term("z");
    const lm::fitted_model f_ic = lm::fit(m_ic, t_ic, likelihood_options());
    CAPTURE(f_ic.certificate().reason);
    REQUIRE(f_ic.certificate().state == lm::certificate_state::converged);

    CHECK(error_of([&] {
            (void)lm::break_point_test(f_ic, t_ic,
                                       {"mu", "z", lm::slope_change, lm::break_point_test_method::bootstrap, 19, 1});
          }).code() == code::not_applicable);
    const lm::result_table sc_ic =
        lm::break_point_test(f_ic, t_ic, {"mu", "z", lm::slope_change, lm::break_point_test_method::score});
    REQUIRE(sc_ic.row_count() == 1);
    CHECK(sc_ic.text("state")[0] == "computed");
  }

  {
    et::rng r(73);
    numbers yl, zl, xl;
    for (int i = 0; i < 60; ++i) {
      zl.push_back(10.0 * (i + r.unif()) / 60.0);
      xl.push_back(r.norm());
      xl.push_back(r.norm());
      yl.push_back(1.0 + 0.5 * zl.back() + 0.7 * xl[xl.size() - 2] + 0.5 * r.norm());
    }
    lm::data_table tl;
    tl.add_column("y", yl), tl.add_column("z", zl);
    tl.add_matrix("X", std::move(xl), 60, 2, lm::matrix_order::row_major);
    const lm::fitted_model fl = lm::fit(
        model_of(one() + lm::linear_term("z") + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(5.0)}))),
        tl, likelihood_options());
    CAPTURE(fl.certificate().reason);
    REQUIRE(fl.certificate().state == lm::certificate_state::converged);
    CHECK(error_of([&] { (void)lm::break_point_test(fl, tl, {"mu", "z"}); }).code() == code::not_applicable);
  }

  const line_data dl(40, 0.5, 79);
  const lm::fitted_model f0 = lm::fit(model_of(one() + lm::linear_term("z")), dl.table, likelihood_options());
  CAPTURE(f0.certificate().reason);
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);

  bool all_samples_phase = true;
  int seen = 0;
  const lm::result_table stopped = lm::break_point_test(
      f0, dl.table, {"mu", "z", lm::slope_change, lm::break_point_test_method::bootstrap, 19, 1},
      [&](const lm::fit_progress& p) {
        ++seen;
        if (p.phase != lm::fit_phase::break_point_samples) all_samples_phase = false;
        return p.iteration >= 3 ? lm::fit_request::stop : lm::fit_request::proceed;
      });
  REQUIRE(stopped.row_count() == 1);
  CHECK(seen >= 1);
  CHECK(all_samples_phase);
  CHECK(stopped.text("state")[0] == "stopped");
  CHECK(std::isnan(stopped.numbers("p_value")[0]));
  CHECK(stopped.numbers("samples_used")[0] <= 2.0);

  bool caught_runtime = false;
  try {
    (void)lm::break_point_test(
        f0, dl.table, {"mu", "z", lm::slope_change, lm::break_point_test_method::bootstrap, 19, 1},
        [](const lm::fit_progress&) -> lm::fit_request { throw std::runtime_error("mine"); });
  } catch (const std::runtime_error& e) {
    caught_runtime = std::string(e.what()) == "mine";
  }
  CHECK(caught_runtime);
}

TEST_CASE("break-point test: Poisson with a random effect") {
  et::rng r(83);
  constexpr int n = 80, n_groups = 10;
  numbers u(n_groups);
  for (double& v : u) v = 0.3 * r.norm();
  numbers y, z;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < n_groups; ++k) names.push_back("g" + std::to_string(k));
  for (int i = 0; i < n; ++i) {
    const int group = i % n_groups;
    g.push_back(group);
    z.push_back(12.0 * (i + r.unif()) / n);
    const double eta = 0.8 + 0.25 * z.back() - 0.4 * std::max(z.back() - 6.0, 0.0) + u[static_cast<std::size_t>(group)];
    y.push_back(poisson_count(r, std::exp(eta)));
  }
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);
  table.add_factor("g", std::move(g), std::move(names));

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu").link(lm::log_map()) = one() + lm::linear_term("z") + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = lm::break_point_test(f, table, {"mu", "z", lm::slope_change, lm::break_point_test_method::score});
  REQUIRE(t.row_count() == 1);
  CHECK(t.text("method")[0] == "score");
  CHECK(t.text("state")[0] == "computed");
  CHECK(t.numbers("p_value")[0] < 0.01);
}
