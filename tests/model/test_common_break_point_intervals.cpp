// Confidence sets of common break-points: against least squares, every interval of a jump, two changes of slope, refusals,
// a stop, and the marginal criterion.
#include "common_break_point_data.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include <stdexcept>

using namespace common_break_point_test;

namespace {

constexpr double chi2_95 = 3.841458820694124;
constexpr double chi2_90 = 2.705543454095404;

const lm::fitted_quantity place_1{"mu.position[1]", "intercept", "intercept"};
const lm::fitted_quantity place_2{"mu.position[2]", "intercept", "intercept"};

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

// Best residual sum of squares over the second change of slope with the first place held at `first`.
double search_second_slope(const numbers& z, const numbers& y, double first) {
  const numbers unit(z.size(), 1.0), v = distinct(z), col_first = beyond(z, first);
  double best = std::numeric_limits<double>::infinity();
  const auto keep = [&](double place) {
    const double rss = regress({unit, z, col_first, beyond(z, place)}, y).rss;
    best = std::min(best, rss);
  };
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {
    if (v[k] <= first) continue;
    keep(v[k]);
    const double middle = 0.5 * (v[k] + v[k + 1]);
    const numbers beta = regress({unit, z, col_first, beyond(z, middle), after(z, middle)}, y).beta;
    if (std::fabs(beta[3]) > 0.0) {
      const double place = middle - beta[4] / beta[3];
      if (place > v[k] && place < v[k + 1]) keep(place);
    }
  }
  return best;
}

// Whitens a column of 80 rows in 10 groups of 8 (row i in group i % 10) for error sd s and intercept sd t.
numbers whiten(const numbers& v, double s, double t) {
  constexpr std::size_t n_groups = 10;
  constexpr double group_size = 8.0;
  const double theta = 1.0 - std::sqrt((s * s) / (s * s + group_size * t * t));
  numbers mean(n_groups, 0.0);
  for (std::size_t i = 0; i < v.size(); ++i) mean[i % n_groups] += v[i];
  for (double& m : mean) m /= group_size;
  numbers out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = (v[i] - theta * mean[i % n_groups]) / s;
  return out;
}

numbers at_or_after(const numbers& z, double place) {
  return map(z, [=](double v) { return v >= place ? 1.0 : 0.0; });
}

struct set_piece {
  double lower = 0.0, upper = 0.0;
};

// Whitened least-squares model for the marginal criterion with s and t held.
struct whitened_slope {
  const numbers& z;
  double s = 0.0, t = 0.0;
  numbers w_one, w_z, w_y;

  whitened_slope(const numbers& z_in, const numbers& y_in, double s_in, double t_in)
      : z(z_in),
        s(s_in),
        t(t_in),
        w_one(whiten(numbers(z_in.size(), 1.0), s_in, t_in)),
        w_z(whiten(z_in, s_in, t_in)),
        w_y(whiten(y_in, s_in, t_in)) {}

  double rss(double b) const { return regress({w_one, w_z, whiten(beyond(z, b), s, t)}, w_y).rss; }

  double score(double b, bool left) const {
    const numbers b_col = whiten(beyond(z, b), s, t);
    const numbers w_col = whiten(left ? at_or_after(z, b) : after(z, b), s, t);
    return regress({w_one, w_z, b_col}, w_y).rss - regress({w_one, w_z, b_col, w_col}, w_y).rss;
  }

  // (b - centre) times the derivative of half the residual sum of squares in b: the predictor has derivative -beta[2] w
  double gradient(double b, bool left, double centre) const {
    const numbers b_col = whiten(beyond(z, b), s, t), w_col = whiten(left ? at_or_after(z, b) : after(z, b), s, t);
    const numbers beta = regress({w_one, w_z, b_col}, w_y).beta;
    double slope = 0.0;
    for (std::size_t i = 0; i < w_y.size(); ++i)
      slope += beta[2] * w_col[i] * (w_y[i] - beta[0] * w_one[i] - beta[1] * w_z[i] - beta[2] * b_col[i]);
    return (b - centre) * slope;
  }
};

// The places of [v[2], v[v.size() - 3]] where a statistic (place, whether its left limit) is below the bound: a walk through
// each interval, with bisection.
std::vector<set_piece> accepted_set(const std::function<double(double, bool)>& statistic, const numbers& v) {
  constexpr int inner_points = 20;
  std::vector<set_piece> pieces;
  bool in_piece = false;
  double piece_lower = 0.0;

  const auto bisect = [&](double lo, double hi, bool lo_accepted) {
    while (hi - lo > 1e-12) {
      const double mid = 0.5 * (lo + hi);
      if ((statistic(mid, false) <= chi2_95) == lo_accepted) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  };

  for (std::size_t k = 2; k + 3 < v.size(); ++k) {
    const double a = v[k], b = v[k + 1];
    const bool right_acc = statistic(a, false) <= chi2_95;
    if (!in_piece && right_acc) {
      piece_lower = a;
      in_piece = true;
    } else if (in_piece && !right_acc) {
      pieces.push_back({piece_lower, a});
      in_piece = false;
    }

    double prev_x = a;
    bool prev_acc = right_acc;
    for (int m = 1; m <= inner_points + 1; ++m) {
      const bool is_left_end = (m == inner_points + 1);
      const double x = is_left_end ? b : a + (b - a) * (static_cast<double>(m) / (inner_points + 1));
      const bool acc = statistic(x, is_left_end) <= chi2_95;
      if (acc != prev_acc) {
        const double end = bisect(prev_x, x, prev_acc);
        if (!in_piece) {
          piece_lower = end;
          in_piece = true;
        } else {
          pieces.push_back({piece_lower, end});
          in_piece = false;
        }
      }
      prev_x = x;
      prev_acc = acc;
    }
  }
  if (in_piece) pieces.push_back({piece_lower, v[v.size() - 3]});
  return pieces;
}

}  // namespace

TEST_CASE("common break-point intervals: slope against least squares") {
  const slope_data d;
  const best_slope best = search_slope(d.z, d.y);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers unit(d.y.size(), 1.0);
  const double n = static_cast<double>(d.y.size());
  const auto R = [&](double b) { return n * std::log(regress({unit, d.z, beyond(d.z, b)}, d.y).rss / best.rss); };

  const lm::result_table ci = lm::confidence_intervals(f, d.table, {place_1});
  REQUIRE(ci.row_count() == 1);
  check_close("slope: estimate", ci.numbers("estimate")[0], best.place, 1e-6);
  CHECK(ci.text("lower_state")[0] == "found");
  CHECK(ci.text("upper_state")[0] == "found");
  CHECK(ci.text("covariance")[0].empty());
  CHECK(ci.text("note")[0].empty());
  CHECK(std::fabs(R(ci.numbers("lower")[0]) - chi2_95) < 1e-3);
  CHECK(std::fabs(R(ci.numbers("upper")[0]) - chi2_95) < 1e-3);

  const lm::result_table ci90 = lm::confidence_intervals(f, d.table, {place_1}, lm::usual_statistics(0.9));
  REQUIRE(ci90.row_count() == 1);
  CHECK(ci90.text("lower_state")[0] == "found");
  CHECK(ci90.text("upper_state")[0] == "found");
  CHECK(std::fabs(R(ci90.numbers("lower")[0]) - chi2_90) < 1e-3);
  CHECK(std::fabs(R(ci90.numbers("upper")[0]) - chi2_90) < 1e-3);

  const lm::result_table req =
      lm::confidence_intervals(f, d.table, {place_1}, {.statistic = le::lrt_statistic{}, .level = 0.95});
  REQUIRE(req.row_count() == 1);
  CHECK(req.text("lower_state")[0] == "found");
  CHECK(req.text("upper_state")[0] == "found");
  CHECK(std::fabs(req.numbers("estimate")[0] - ci.numbers("estimate")[0]) <= 1e-9);
  CHECK(std::fabs(req.numbers("lower")[0] - ci.numbers("lower")[0]) <= 1e-9);
  CHECK(std::fabs(req.numbers("upper")[0] - ci.numbers("upper")[0]) <= 1e-9);
}

TEST_CASE("common break-point intervals: jump against every interval") {
  const double limit = -2.0 * std::log(1.0 - std::sqrt(0.95));
  int multi_piece = 0;
  for (unsigned seed = 91; seed <= 98; ++seed) {
    CAPTURE(seed);
    const jump_sample d(seed);
    const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const numbers unit(d.z.size(), 1.0), v = distinct(d.z);
    const std::size_t first_k = 2, last_k = v.size() - 4;
    numbers rss_of;
    double rss_min = std::numeric_limits<double>::infinity();
    for (std::size_t k = first_k; k <= last_k; ++k) {
      const double middle = 0.5 * (v[k] + v[k + 1]);
      const double rss = regress({unit, after(d.z, middle)}, d.y).rss;
      rss_of.push_back(rss);
      rss_min = std::min(rss_min, rss);
    }

    struct piece {
      double lower = 0.0, upper = 0.0;
      std::string lower_state, upper_state;
    };
    std::vector<piece> pieces;
    const double n = static_cast<double>(d.y.size());
    for (std::size_t k = first_k; k <= last_k; ++k) {
      if (n * std::log(rss_of[k - first_k] / rss_min) > limit) continue;
      if (!pieces.empty() && pieces.back().upper == v[k]) {
        pieces.back().upper = v[k + 1];
        pieces.back().upper_state = k == last_k ? "domain_end" : "found";
      } else {
        pieces.push_back(
            {v[k], v[k + 1], k == first_k ? "domain_end" : "found", k == last_k ? "domain_end" : "found"});
      }
    }
    if (pieces.size() >= 2) ++multi_piece;

    const lm::result_table ci = lm::confidence_intervals(f, d.table, {place_1});
    REQUIRE(ci.row_count() == pieces.size());
    for (std::size_t j = 0; j < pieces.size(); ++j) {
      CHECK(std::fabs(ci.numbers("lower")[j] - pieces[j].lower) <= 1e-9);
      CHECK(std::fabs(ci.numbers("upper")[j] - pieces[j].upper) <= 1e-9);
      CHECK(ci.text("lower_state")[j] == pieces[j].lower_state);
      CHECK(ci.text("upper_state")[j] == pieces[j].upper_state);
      CHECK(ci.text("note")[j].find("7.352") != std::string::npos);
    }
  }
  CHECK(multi_piece >= 1);
}

TEST_CASE("common break-point intervals: slope and jump, the law is not known") {
  et::rng r(103);
  numbers y, z;
  constexpr int n = 80;
  for (int i = 0; i < n; ++i) {
    z.push_back(12.0 * (i + r.unif()) / n);
    y.push_back(1.0 + 0.4 * z.back() + (z.back() > 6.0 ? 1.5 : 0.0) - 0.9 * std::max(z.back() - 6.0, 0.0) +
                0.4 * r.norm());
  }
  lm::data_table table;
  table.add_column("y", y), table.add_column("z", z);
  const lm::fitted_model f =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_and_jump_change)), table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table ci = lm::confidence_intervals(f, table, {place_1});
  REQUIRE(ci.row_count() >= 1);
  bool contains_estimate = false;
  for (std::size_t j = 0; j < ci.row_count(); ++j) {
    CHECK(ci.text("note")[j].find("not known") != std::string::npos);
    const double est = ci.numbers("estimate")[j];
    if (ci.numbers("lower")[j] <= est && est <= ci.numbers("upper")[j]) contains_estimate = true;
  }
  CHECK(contains_estimate);
}

TEST_CASE("common break-point intervals: two changes of slope" * doctest::test_suite("slow")) {
  const slope_data d(60, true);
  const lm::fitted_model f =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_change, 2)), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table ci = lm::confidence_intervals(f, d.table, {place_1, lm::fitted_quantity{"sigma"}, place_2});
  REQUIRE(ci.row_count() >= 3);
  const std::size_t sigma_row = row_of(ci, {{"equation", "sigma"}});
  REQUIRE(sigma_row >= 1);
  REQUIRE(sigma_row + 1 < ci.row_count());
  for (std::size_t i = 0; i < sigma_row; ++i) CHECK(ci.text("equation")[i] == "mu.position[1]");
  for (std::size_t i = sigma_row + 1; i < ci.row_count(); ++i) CHECK(ci.text("equation")[i] == "mu.position[2]");

  const lm::result_table wald =
      lm::confidence_intervals(f, d.table, {lm::fitted_quantity{"sigma"}}, {.statistic = le::wald_statistic{}});
  REQUIRE(wald.row_count() == 1);
  CHECK(ci.numbers("estimate")[sigma_row] == wald.numbers("estimate")[0]);
  CHECK(ci.numbers("lower")[sigma_row] == wald.numbers("lower")[0]);
  CHECK(ci.numbers("upper")[sigma_row] == wald.numbers("upper")[0]);
  CHECK(ci.text("covariance")[sigma_row] == wald.text("covariance")[0]);
  CHECK(ci.text("lower_state")[sigma_row] == wald.text("lower_state")[0]);
  CHECK(ci.text("upper_state")[sigma_row] == wald.text("upper_state")[0]);
  CHECK(ci.text("note")[sigma_row] == wald.text("note")[0]);

  bool has_p1 = false, has_p2 = false;
  for (std::size_t i = 0; i < sigma_row; ++i) {
    const double est = ci.numbers("estimate")[i];
    if (ci.numbers("lower")[i] <= est && est <= ci.numbers("upper")[i]) has_p1 = true;
  }
  for (std::size_t i = sigma_row + 1; i < ci.row_count(); ++i) {
    const double est = ci.numbers("estimate")[i];
    if (ci.numbers("lower")[i] <= est && est <= ci.numbers("upper")[i]) has_p2 = true;
  }
  CHECK(has_p1);
  CHECK(has_p2);

  // Check one found end of position 1 against least squares minimized over the second place.
  const numbers unit(d.y.size(), 1.0), places = f.break_point_table().numbers("position");
  const double rss_min = regress({unit, d.z, beyond(d.z, places[0]), beyond(d.z, places[1])}, d.y).rss;
  const double end_b = ci.text("upper_state")[0] == "found" ? ci.numbers("upper")[0] : ci.numbers("lower")[0];
  REQUIRE((ci.text("upper_state")[0] == "found" || ci.text("lower_state")[0] == "found"));
  const double r_end = static_cast<double>(d.y.size()) * std::log(search_second_slope(d.z, d.y, end_b) / rss_min);
  CHECK(std::fabs(r_end - chi2_95) < 1e-3);
}

TEST_CASE("common break-point intervals: refusals and a stop") {
  const jump_sample dj(91);
  const lm::fitted_model fj = lm::fit(model_of(one() + breaks(lm::jump_change)), dj.table, likelihood_options());
  REQUIRE(fj.certificate().state == lm::certificate_state::converged);
  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{le::wald_statistic{}}, lm::interval_statistic{le::score_statistic{}},
        lm::interval_statistic{le::gradient_statistic{}}}) {
    CHECK(error_of([&] { (void)lm::confidence_intervals(fj, dj.table, {place_1}, {.statistic = stat}); }).code() ==
          code::not_applicable);
  }

  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  {
    numbers y2 = d.y;
    y2[0] += 1.0;
    lm::data_table t;
    t.add_column("y", y2), t.add_column("z", d.z);
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, t, {place_1}); }).code() == code::not_applicable);
  }
  {
    numbers z2 = d.z;
    z2[0] += 1.0;
    lm::data_table t;
    t.add_column("y", d.y), t.add_column("z", z2);
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, t, {place_1}); }).code() == code::not_applicable);
  }
  {
    numbers y2(d.y.begin(), d.y.end() - 1), z2(d.z.begin(), d.z.end() - 1);
    lm::data_table t;
    t.add_column("y", y2), t.add_column("z", z2);
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, t, {place_1}); }).code() == code::not_applicable);
  }

  CHECK(error_of([&] { (void)lm::confidence_intervals(f, d.table, {place_1}, lm::usual_statistics(1.0)); }).code() ==
        code::invalid_number);
  CHECK(error_of([&] {
          (void)lm::confidence_intervals(f, d.table, {lm::fitted_quantity{"mu", "intercept", "no_such_name"}});
        }).code() == code::unknown_name);

  int calls = 0;
  const lm::result_table stopped =
      lm::confidence_intervals(f, d.table, {place_1}, lm::usual_statistics(0.95), [&](const lm::fit_progress&) {
        ++calls;
        return lm::fit_request::stop;
      });
  REQUIRE(stopped.row_count() == 1);
  CHECK(calls == 1);
  CHECK(stopped.text("lower_state")[0] == "stopped");
  CHECK(stopped.text("upper_state")[0] == "stopped");
  CHECK(std::isnan(stopped.numbers("lower")[0]));
  CHECK(std::isnan(stopped.numbers("upper")[0]));

  bool caught_runtime = false;
  try {
    (void)lm::confidence_intervals(f, d.table, {place_1}, lm::usual_statistics(0.95),
                                   [](const lm::fit_progress&) -> lm::fit_request { throw std::runtime_error("mine"); });
  } catch (const std::runtime_error& e) {
    caught_runtime = std::string(e.what()) == "mine";
  }
  CHECK(caught_runtime);

  bool caught_invalid = false;
  try {
    (void)lm::confidence_intervals(
        f, d.table, {place_1}, lm::usual_statistics(0.95),
        [](const lm::fit_progress&) -> lm::fit_request { throw std::invalid_argument("mine"); });
  } catch (const std::invalid_argument& e) {
    caught_invalid = std::string(e.what()) == "mine";
  }
  CHECK(caught_invalid);
}

TEST_CASE("common break-point intervals: marginal criterion") {
  const slope_data base(80);
  et::rng r(113);
  constexpr int n_groups = 10;  // groups of 8 across 80 rows
  numbers u(n_groups);
  for (double& v : u) v = 0.6 * r.norm();
  numbers y = base.y;
  std::vector<int> g;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const int group = static_cast<int>(i % n_groups);
    g.push_back(group);
    y[i] += u[static_cast<std::size_t>(group)];
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("z", base.z);
  table.add_factor("g", std::move(g), {"g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9"});

  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + lm::random_term("g") + breaks()), table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table hyper = f.hyper_table();
  REQUIRE(hyper.row_count() == 1);
  const whitened_slope ref(base.z, y, constant(f, "sigma"), hyper.numbers("estimate")[0]);
  const numbers v = distinct(base.z);
  const double centre = f.break_point_table().numbers("position")[0];
  const std::vector<set_piece> expected_score = accepted_set([&](double b, bool left) { return ref.score(b, left); }, v);
  const std::vector<set_piece> expected_gradient =
      accepted_set([&](double b, bool left) { return ref.gradient(b, left, centre); }, v);
  REQUIRE(expected_score.size() == 2);
  REQUIRE(std::ranges::any_of(v, [&](double x) { return x == expected_score[1].lower; }));

  const double rss_min = ref.rss(centre);
  const auto R = [&](double b) { return ref.rss(b) - rss_min; };
  CHECK(R(0.5 * (expected_score[1].lower + expected_score[1].upper)) > chi2_95);

  double narrowest = std::numeric_limits<double>::infinity(), widest = 0.0;
  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{le::lrt_statistic{}}, lm::interval_statistic{le::score_statistic{}},
        lm::interval_statistic{le::gradient_statistic{}}, lm::interval_statistic{le::wald_statistic{}}}) {
    const lm::result_table ci = lm::confidence_intervals(f, table, {place_1}, {.statistic = stat});
    const bool by_score = std::holds_alternative<le::score_statistic>(stat);
    if (by_score || std::holds_alternative<le::gradient_statistic>(stat)) {
      // the derivative of the profile jumps at a value of z, so these statistics can fall below the limit again just after one
      const std::vector<set_piece>& expected = by_score ? expected_score : expected_gradient;
      REQUIRE(ci.row_count() == expected.size());
      for (std::size_t k = 0; k < expected.size(); ++k) {
        CHECK(ci.text("lower_state")[k] == "found");
        CHECK(ci.text("upper_state")[k] == "found");
        check_close(by_score ? "score set: lower" : "gradient set: lower", ci.numbers("lower")[k], expected[k].lower, 2e-6);
        check_close(by_score ? "score set: upper" : "gradient set: upper", ci.numbers("upper")[k], expected[k].upper, 2e-6);
      }
    } else if (std::holds_alternative<le::lrt_statistic>(stat)) {
      REQUIRE(ci.row_count() == 1);
      CHECK(std::fabs(R(ci.numbers("lower")[0]) - chi2_95) < 1e-3);
      CHECK(std::fabs(R(ci.numbers("upper")[0]) - chi2_95) < 1e-3);
    } else {
      REQUIRE(ci.row_count() == 1);
    }
    std::size_t j = 0;
    while (j + 1 < ci.row_count() && ci.numbers("upper")[j] < ci.numbers("estimate")[j]) ++j;
    CHECK(ci.text("lower_state")[j] == "found");
    CHECK(ci.text("upper_state")[j] == "found");
    const double est = ci.numbers("estimate")[j], lo = ci.numbers("lower")[j], hi = ci.numbers("upper")[j];
    CHECK(lo < est);
    CHECK(est < hi);
    const double width = hi - lo;
    narrowest = std::min(narrowest, width);
    widest = std::max(widest, width);
  }
  CHECK(widest <= 1.6 * narrowest);
}
