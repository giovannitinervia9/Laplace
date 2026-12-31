// Restricted likelihood (REML) for break-point models: against the mpmath reference, gradient check, full fit,
// stop request and intervals.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace break_point_slopes_test;

namespace {

double parse_hex(const std::string& s) {
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str()) throw std::runtime_error("cannot parse double: " + s);
  return v;
}

host_vector parse_hex_list(const std::string& s) {
  host_vector out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ';'))
    if (!item.empty()) out.push_back(parse_hex(item));
  return out;
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream ss(line);
  std::string field;
  while (std::getline(ss, field, ',')) fields.push_back(field);
  return fields;
}

struct reference_place {
  host_vector theta;
  host_vector b_hat;
  double V = 0.0;
  double half_log_det = 0.0;
  host_vector dV;
};

struct reference_data {
  std::vector<int> group;
  host_vector z;
  host_vector y;
  std::vector<reference_place> places;
};

reference_data load_reference() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_restricted.csv";
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open reference file: " + path);
  reference_data data;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split_csv(line);
    if (f.empty()) continue;
    if (f[0] == "y") {
      data.group.push_back(std::stoi(f[1]));
      data.z.push_back(parse_hex(f[3]));
      data.y.push_back(parse_hex(f[4]));
    } else if (f[0] == "place") {
      reference_place pl;
      pl.theta = parse_hex_list(f[2]);
      pl.b_hat = parse_hex_list(f[3]);
      pl.V = parse_hex(f[4]);
      pl.half_log_det = parse_hex(f[5]);
      pl.dV = parse_hex_list(f[6]);
      data.places.push_back(std::move(pl));
    }
  }
  return data;
}

}  // namespace

TEST_CASE("the restricted likelihood against its definition" * doctest::skip(on_device)) {
  const reference_data ref = load_reference();
  REQUIRE(ref.y.size() == 48);
  REQUIRE(ref.places.size() == 2);

  le::row_model_spec s;
  s.y = ref.y;
  s.group = ref.group;
  s.n_predictors = 2;
  s.n_global = 4;  // a, delta, m, log s
  s.n_groups = 6;
  s.group_width = 2;  // l_g, psi_g - m
  const host_vector one(ref.y.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_group_effect(s, 0, one, 0), le::design_column(1, one, 3)};
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = 1;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = {0, 2};

  le::break_point_term t;
  t.z = ref.z;
  t.group_effect = {-1, 1};
  t.constants = {{0, 1, {}}, {1, 2, {}}};
  std::vector<std::vector<int>> columns;
  for (int g = 0; g < 6; ++g) columns.push_back({4 + 2 * g, 5 + 2 * g});
  const auto pen = le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(2))}, columns, {0, 1});

  const le::row_model model = le::build_row_model(s, 2, 4);
  le::break_point_subjects_options so;
  so.route = histories;
  le::break_point_subjects<distribs> c(model, {t}, {pen}, std::vector<le::penalty_hyperparameter>(2), so);

  // Outer vector: 0 = log sl, 1 = log sp, 2 = a, 3 = delta, 4 = m, 5 = log s.
  // Reference theta order: (log sl, log sp, log s, delta) -> O = {0, 1, 5, 3}; b = (a, m) -> I = {2, 4}.
  const std::vector<int> I{2, 4};
  const std::vector<int> O{0, 1, 5, 3};
  for (std::size_t idx = 0; idx < ref.places.size(); ++idx) {
    const auto& pl = ref.places[idx];
    host_vector u0(6, 0.0);
    for (std::size_t o = 0; o < O.size(); ++o) u0[static_cast<std::size_t>(O[o])] = pl.theta[o];
    u0[2] = pl.b_hat[0] + 0.1;
    u0[4] = pl.b_hat[1] + 0.1;
    c.place_points(search::view(u0));

    le::detail_break_point_restricted::restricted_likelihood<distribs> rl(c, I, O, 0.25);
    REQUIRE(rl.begin(u0));
    host_vector g;
    const double V = rl.value_gradient(pl.theta, g);
    const double err_V = std::abs(V - pl.V);
    const double err_a = std::abs(rl.at()[2] - pl.b_hat[0]);
    const double err_m = std::abs(rl.at()[4] - pl.b_hat[1]);
    const double err_hld = std::abs(rl.half_log_determinant() - pl.half_log_det);
    double max_dV = 0.0, max_err_g = 0.0;
    for (std::size_t o = 0; o < O.size(); ++o) {
      max_dV = std::max(max_dV, std::abs(pl.dV[o]));
      max_err_g = std::max(max_err_g, std::abs(g[o] - pl.dV[o]));
    }
    MESSAGE("MEASURE ref place " << idx << ": dV=" << err_V << " da=" << err_a << " dm=" << err_m
                                 << " dhld=" << err_hld << " dgrad=" << max_err_g << " max_dV=" << max_dV);
    CHECK(err_V < 1e-6);
    CHECK(err_a < 1e-6);
    CHECK(err_m < 1e-6);
    CHECK(err_hld < 1e-6);
    // Rounding: the third derivatives are second differences of the gradient, divided by the square of 0.0005.
    CHECK(max_err_g < 5e-6 * max_dV);
  }
}

TEST_CASE("the gradient of the restricted likelihood" * doctest::skip(on_device)) {
  const problem p = slopes(1023, 40, 0.35);
  auto o_ml = by_likelihood();
  o_ml.level_intervals = false;
  fitted f(p, histories, o_ml);
  REQUIRE(f.r.converged);

  const int H0 = f.c.n_hyperparameters();
  std::vector<int> I;
  for (const int q : f.c.predictor_coefficients()) I.push_back(H0 + q);
  std::vector<int> O;
  for (int a = 0; a < f.c.n_outer(); ++a) {
    const bool in_I = std::find(I.begin(), I.end(), a) != I.end();
    const bool at_lim = std::find(f.r.at_limit.begin(), f.r.at_limit.end(), a) != f.r.at_limit.end();
    if (!in_I && !at_lim) O.push_back(a);
  }

  // Away from the estimate, where the standard deviation of the position is nearly 0.
  host_vector u = f.r.estimate;
  u[3] = std::log(0.5);
  if (std::find(O.begin(), O.end(), 3) == O.end()) O.insert(std::upper_bound(O.begin(), O.end(), 3), 3);
  host_vector theta(O.size());
  for (std::size_t i = 0; i < O.size(); ++i) {
    const double shift = (i % 2 == 0) ? 0.1 : -0.1;
    theta[i] = u[static_cast<std::size_t>(O[i])] + shift;
    u[static_cast<std::size_t>(O[i])] = theta[i];
  }

  f.c.place_points(search::view(u));
  le::detail_break_point_restricted::restricted_likelihood<distribs> rl(f.c, I, O, 0.25);
  REQUIRE(rl.begin(u));

  host_vector g, tmp;
  const double V0 = rl.value_gradient(theta, g);
  REQUIRE(std::isfinite(V0));

  const double h = 1e-4;
  double max_err = 0.0;
  for (std::size_t i = 0; i < O.size(); ++i) {
    host_vector th_up = theta, th_dn = theta;
    th_up[i] += h;
    th_dn[i] -= h;
    const double V_up = rl.value_gradient(th_up, tmp);
    const double V_dn = rl.value_gradient(th_dn, tmp);
    const double fd = (V_up - V_dn) / (2.0 * h);
    const double err = std::abs(g[i] - fd);
    max_err = std::max(max_err, err);
    MESSAGE("MEASURE gradient entry " << O[i] << ": analytic=" << g[i] << " fd=" << fd << " err=" << err);
    CHECK(err < 1e-4);
  }
  MESSAGE("MEASURE gradient max_err=" << max_err);

  const double second = curvature_error(rl, theta);
  MESSAGE("MEASURE second derivatives: " << second);
  CHECK(second < 1e-5);
}

TEST_CASE("a fit by restricted likelihood" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = slopes(1023, 40, 0.35);
  le::break_point_fit_options o;
  o.level_intervals = false;
  fitted f(p, histories, o);
  const auto& r = f.r;
  MESSAGE("MEASURE restricted fit: criterion_value=" << r.criterion_value << " laplace_error=" << r.laplace_error
                                                     << " se=" << r.laplace_error_se
                                                     << " share=" << r.laplace_effective_share
                                                     << " draws=" << r.laplace_draws << " sd_pos=" << r.estimate[3]
                                                     << " |" << r.message);
  REQUIRE(r.converged);
  CHECK(r.criterion == le::break_point_criterion::restricted_likelihood);
  CHECK(r.integrated == std::vector<int>{0, 1, 2, 3, 4});
  REQUIRE(r.maximum_likelihood != nullptr);

  auto o_ml = by_likelihood();
  o_ml.level_intervals = false;
  fitted ml(p, histories, o_ml);
  REQUIRE(ml.r.converged);
  CHECK(r.maximum_likelihood->estimate == ml.r.estimate);

  // Check criterion_value is larger than -V at 0.1 away in each entry of O.
  const int H0 = f.c.n_hyperparameters();
  std::vector<int> I, O;
  for (const int q : r.integrated) I.push_back(H0 + q);
  for (int a = 0; a < f.c.n_outer(); ++a) {
    const bool in_I = std::find(I.begin(), I.end(), a) != I.end();
    const bool held = std::find(r.held.begin(), r.held.end(), a) != r.held.end();
    const bool lim = std::find(r.at_limit.begin(), r.at_limit.end(), a) != r.at_limit.end();
    if (!in_I && !held && !lim) O.push_back(a);
  }
  f.c.place_points(search::view(r.estimate));
  le::detail_break_point_restricted::restricted_likelihood<distribs> rl(f.c, I, O, o.keep_share);
  REQUIRE(rl.begin(r.estimate));
  host_vector theta0(O.size()), g;
  for (std::size_t i = 0; i < O.size(); ++i) theta0[i] = r.estimate[static_cast<std::size_t>(O[i])];
  for (std::size_t i = 0; i < O.size(); ++i) {
    for (const double d : {-0.1, 0.1}) {
      host_vector th = theta0;
      th[i] += d;
      const double V = rl.value_gradient(th, g);
      MESSAGE("MEASURE away entry " << O[i] << " d=" << d << ": gain=" << r.criterion_value - (-V));
      CHECK(-V < r.criterion_value);
    }
  }

  MESSAGE("MEASURE sd_pos: restricted=" << r.estimate[3] << " ml=" << r.maximum_likelihood->estimate[3]);
  CHECK(r.estimate[3] >= r.maximum_likelihood->estimate[3]);

  for (std::size_t a = 0; a < r.standard_error.size(); ++a) {
    const int ai = static_cast<int>(a);
    const bool skipped = std::find(r.held.begin(), r.held.end(), ai) != r.held.end() ||
                         std::find(r.at_limit.begin(), r.at_limit.end(), ai) != r.at_limit.end();
    if (!skipped) CHECK(std::isfinite(r.standard_error[a]));
  }
  CHECK(std::abs(r.laplace_error) < 0.1);
  CHECK(r.laplace_draws >= 400);

  const double self_ratio = le::break_point_likelihood_ratio(r, r);
  MESSAGE("MEASURE self_ratio=" << self_ratio);
  CHECK(self_ratio == 0.0);
  CHECK_THROWS_AS(le::break_point_likelihood_ratio(ml.r, r), std::invalid_argument);

  auto o2 = o;
  o2.on_criterion = {2};
  fitted f2(p, histories, o2);
  MESSAGE("MEASURE on criterion: laplace_error=" << f2.r.laplace_error << " |" << f2.r.message);
  REQUIRE(f2.r.converged);
  // The two searches end at different places, and where the first one ends can change with the machine. The end that is
  // kept follows a rule: an end whose approximation is off by more than 0.5 loses to one that is not; then one that the
  // draws can correct wins; then the higher corrected value, or, within two standard errors of the difference, the
  // smaller error.
  REQUIRE(f2.r.search_ends.size() == 2);
  const auto& first = f2.r.search_ends[0];
  const auto& second = f2.r.search_ends[1];
  MESSAGE("MEASURE ends: " << first.criterion_value << " + " << first.laplace_error << " and " << second.criterion_value << " + "
                           << second.laplace_error << ", se of the difference " << f2.r.search_ends_se);
  const auto usable = [](const auto& e) { return std::abs(e.laplace_error) <= 0.5; };
  const auto correctable = [](const auto& e) {
    return std::isfinite(e.corrected_value()) && std::isfinite(e.laplace_error_se) && e.laplace_effective_share >= 0.1;
  };
  const double higher = second.corrected_value() - first.corrected_value();
  bool second_expected = higher > 0.0;
  if (usable(first) != usable(second))
    second_expected = usable(second);
  else if (correctable(first) != correctable(second))
    second_expected = correctable(second);
  else if (!correctable(first))
    second_expected = second.criterion_value > first.criterion_value;
  else if (std::abs(higher) <= 2.0 * f2.r.search_ends_se)
    second_expected = std::abs(second.laplace_error) < std::abs(first.laplace_error);
  CHECK(second.chosen == second_expected);
  CHECK(first.chosen != second.chosen);
  CHECK(f2.r.message.find("searched from two starts") != std::string::npos);
  CHECK(f2.r.integrated.size() == 4);
  CHECK_THROWS_AS(le::break_point_likelihood_ratio(f2.r, r), std::invalid_argument);
}

TEST_CASE("a stop in the restricted stage" * doctest::skip(on_device)) {
  const problem p = slopes(1023, 40, 0.35);
  le::break_point_fit_options o;
  o.level_intervals = false;
  int calls_after_stop = 0;
  bool stopped_now = false;
  o.progress = [&](const le::break_point_progress& q) {
    if (stopped_now) ++calls_after_stop;
    if (q.stage == le::break_point_stage::restricted) {
      stopped_now = true;
      return laplace::optimizers::optimizer_request::stop;
    }
    return laplace::optimizers::optimizer_request::proceed;
  };
  fitted f(p, histories, o);
  MESSAGE("MEASURE stop restricted: stopped=" << f.r.stopped << " converged=" << f.r.converged
                                              << " calls_after=" << calls_after_stop << " |" << f.r.message);
  CHECK(stopped_now);
  CHECK(calls_after_stop == 0);
  CHECK(f.r.stopped);
  CHECK_FALSE(f.r.converged);
  CHECK(f.r.maximum_likelihood != nullptr);
}

TEST_CASE("intervals under the restricted likelihood" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = slopes(1023, 40, 0.35);
  le::break_point_fit_options o;
  fitted f(p, histories, o);
  REQUIRE(f.r.converged);
  REQUIRE(f.r.levels.size() == 1);
  CHECK(f.r.levels[0].criterion == le::break_point_criterion::maximum_likelihood);

  host_vector w(f.r.estimate.size(), 0.0);
  w[3] = 1.0;
  CHECK_THROWS_AS(le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0), std::invalid_argument);

  le::break_point_fit_options o_wald;
  o_wald.interval.statistic = le::wald_statistic{};
  const auto wald = le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0, o_wald);
  const double expected_lo = f.r.estimate[3] - 1.959964 * f.r.standard_error[3];
  const double expected_hi = f.r.estimate[3] + 1.959964 * f.r.standard_error[3];
  MESSAGE("MEASURE wald entry 3: lo=" << wald.lower.value << " expected_lo=" << expected_lo
                                      << " hi=" << wald.upper.value << " expected_hi=" << expected_hi
                                      << " se=" << wald.standard_error);
  CHECK(wald.criterion == le::break_point_criterion::restricted_likelihood);
  CHECK(wald.lower.value == doctest::Approx(expected_lo).epsilon(1e-5));
  CHECK(wald.upper.value == doctest::Approx(expected_hi).epsilon(1e-5));
}
