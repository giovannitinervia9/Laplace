// confidence_intervals() and profile() of models with shares: weights of a mixture, moves between hidden states and points of mass.
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};
constexpr double normal_975 = 1.959963984540054;
constexpr double closed_form_bound = 1e-12;
constexpr double frequency_bound = 1e-9;
constexpr double difference_bound = 1e-6;
constexpr double search_bound = 1e-9;

double expit(double t) { return 1.0 / (1.0 + std::exp(-t)); }

double logit(double p) { return std::log(p) - std::log1p(-p); }

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

double log_poisson(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

std::size_t share_row(const lm::result_table& t, const std::string& name) {
  return row_of(t, {{"equation", name}, {"term", ""}, {"name", ""}});
}

bool has_share(const lm::result_table& t, const std::string& name) {
  const auto& eq = t.text("equation");
  const auto& term = t.text("term");
  const auto& nm = t.text("name");
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (eq[i] == name && term[i].empty() && nm[i].empty()) return true;
  return false;
}

void check_share(const lm::result_table& ci, const std::string& name, double p, double error, double bound) {
  const std::size_t row = share_row(ci, name);
  CHECK(ci.text("lower_state")[row] == "found");
  CHECK(ci.text("upper_state")[row] == "found");
  const double l = logit(p);
  const double half = normal_975 * error / (p * (1.0 - p));
  check_close(name + " estimate", ci.numbers("estimate")[row], p, bound);
  check_close(name + " lower", ci.numbers("lower")[row], expit(l - half), bound);
  check_close(name + " upper", ci.numbers("upper")[row], expit(l + half), bound);
}

void check_share_searches(const lm::fitted_model& f, const lm::data_table& data, const std::string& with,
                          const std::string& without) {
  struct named_request {
    std::string name;
    lm::interval_request request;
  };
  const named_request requests[] = {
      {"lrt", {.statistic = lm::lrt_statistic{}}},
      {"score", {.statistic = lm::score_statistic{}}},
      {"gradient", {.statistic = lm::gradient_statistic{}}},
  };
  const double constant_with = constant(f, with);
  const double constant_without = constant(f, without);
  double lrt_e = 0.0, lrt_l = 0.0, lrt_u = 0.0;
  for (std::size_t k = 0; k < 3; ++k) {
    const auto& [stat_name, request] = requests[k];
    const lm::result_table ci =
        lm::confidence_intervals(f, data, {{with, "intercept", "intercept"}, {with}, {without}}, request);
    REQUIRE(ci.row_count() == 3);
    for (std::size_t row = 0; row < 3; ++row) {
      CHECK(ci.text("lower_state")[row] == "found");
      CHECK(ci.text("upper_state")[row] == "found");
    }
    const double e = ci.numbers("estimate")[0];
    const double l = ci.numbers("lower")[0];
    const double u = ci.numbers("upper")[0];
    CHECK(l < u);
    if (k == 0) {
      lrt_e = e;
      lrt_l = l;
      lrt_u = u;
    }
    check_close(stat_name + " " + with + " estimate", ci.numbers("estimate")[1], expit(e), search_bound);
    check_close(stat_name + " " + with + " lower", ci.numbers("lower")[1], expit(l), search_bound);
    check_close(stat_name + " " + with + " upper", ci.numbers("upper")[1], expit(u), search_bound);
    check_close(stat_name + " " + without + " estimate", ci.numbers("estimate")[2], expit(-e), search_bound);
    check_close(stat_name + " " + without + " lower", ci.numbers("lower")[2], expit(-u), search_bound);
    check_close(stat_name + " " + without + " upper", ci.numbers("upper")[2], expit(-l), search_bound);
    check_close(stat_name + " " + with + " constant", ci.numbers("estimate")[1], constant_with, closed_form_bound);
    check_close(stat_name + " " + without + " constant", ci.numbers("estimate")[2], constant_without, closed_form_bound);
  }

  const auto check_profile = [&](const std::string& name, double expected_e, double expected_l, double expected_u) {
    const lm::fitted_profile prof = lm::profile(f, data, {name}, {.points = 5});
    REQUIRE(prof.interval.row_count() == 1);
    CHECK(prof.interval.text("lower_state")[0] == "found");
    CHECK(prof.interval.text("upper_state")[0] == "found");
    check_close("profile " + name + " estimate", prof.interval.numbers("estimate")[0], expected_e, search_bound);
    check_close("profile " + name + " lower", prof.interval.numbers("lower")[0], expected_l, search_bound);
    check_close("profile " + name + " upper", prof.interval.numbers("upper")[0], expected_u, search_bound);

    const auto& value = prof.points.numbers("value");
    const auto& free_value = prof.points.numbers("free_value");
    REQUIRE(prof.points.row_count() >= 2);
    for (std::size_t i = 0; i < prof.points.row_count(); ++i) {
      check_close("profile " + name + " value[" + std::to_string(i) + "]", value[i], expit(free_value[i]),
                  closed_form_bound);
      if (i > 0) {
        CHECK(value[i] > value[i - 1]);
        CHECK(free_value[i] > free_value[i - 1]);
      }
    }
  };
  check_profile(with, expit(lrt_e), expit(lrt_l), expit(lrt_u));
  check_profile(without, expit(-lrt_e), expit(-lrt_u), expit(-lrt_l));
}

void check_coefficients(const lm::fitted_model& f, const lm::result_table& ci) {
  const lm::result_table coef = f.coefficient_table();
  const auto& eq = coef.text("equation");
  const auto& term = coef.text("term");
  const auto& label = coef.text("label");
  const auto& est = coef.numbers("estimate");
  const auto& se = coef.numbers("standard_error");
  for (std::size_t i = 0; i < coef.row_count(); ++i) {
    const std::size_t row = row_of(ci, {{"equation", eq[i]}, {"term", term[i]}, {"name", label[i]}});
    const std::string tag = eq[i] + "/" + term[i] + "/" + label[i];
    CHECK(ci.text("lower_state")[row] == "found");
    CHECK(ci.text("upper_state")[row] == "found");
    check_close(tag + " estimate", ci.numbers("estimate")[row], est[i], closed_form_bound);
    check_close(tag + " lower", ci.numbers("lower")[row], est[i] - normal_975 * se[i], closed_form_bound);
    check_close(tag + " upper", ci.numbers("upper")[row], est[i] + normal_975 * se[i], closed_form_bound);
  }
}

template <class Fn>
numbers covariance_by_differences(const Fn& fn, const numbers& theta) {
  const std::size_t n = theta.size();
  constexpr double h = 1e-4;
  numbers a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i; j < n; ++j) {
      numbers pp = theta, pm = theta, mp = theta, mm = theta;
      pp[i] += h;
      pp[j] += h;
      pm[i] += h;
      pm[j] -= h;
      mp[i] -= h;
      mp[j] += h;
      mm[i] -= h;
      mm[j] -= h;
      const double v = (fn(pp) - fn(pm) - fn(mp) + fn(mm)) / (4.0 * h * h);
      a[i * n + j] = v;
      a[j * n + i] = v;
    }
  }

  numbers inv(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) inv[i * n + i] = 1.0;

  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::fabs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double mag = std::fabs(a[row * n + col]);
      if (mag > best) {
        best = mag;
        pivot = row;
      }
    }
    REQUIRE(best > 0.0);
    if (pivot != col) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
        std::swap(inv[col * n + j], inv[pivot * n + j]);
      }
    }
    const double diag = a[col * n + col];
    for (std::size_t j = 0; j < n; ++j) {
      a[col * n + j] /= diag;
      inv[col * n + j] /= diag;
    }
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col) continue;
      const double factor = a[row * n + col];
      for (std::size_t j = 0; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
        inv[row * n + j] -= factor * inv[col * n + j];
      }
    }
  }
  return inv;
}

numbers shares_of(const numbers& eta) {
  double m = 0.0;
  for (const double e : eta) m = std::fmax(m, e);
  double sum = std::exp(-m);
  for (const double e : eta) sum += std::exp(e - m);
  numbers p(eta.size() + 1);
  for (std::size_t k = 0; k < eta.size(); ++k) p[k] = std::exp(eta[k] - m) / sum;
  p.back() = std::exp(-m) / sum;
  return p;
}

double share_error(const numbers& p, std::size_t k, const numbers& c, std::size_t n, std::size_t first) {
  const std::size_t m = p.size() - 1;
  double variance = 0.0;
  for (std::size_t a = 0; a < m; ++a) {
    const double ga = p[k] * ((k == a ? 1.0 : 0.0) - p[a]);
    for (std::size_t b = 0; b < m; ++b) {
      const double gb = p[k] * ((k == b ? 1.0 : 0.0) - p[b]);
      variance += ga * gb * c[(first + b) * n + first + a];
    }
  }
  return std::sqrt(variance);
}

struct sample_data {
  lm::data_table table;
  numbers y;
};

sample_data two_component_counts() {
  et::rng r(51);
  numbers y, x;
  for (int i = 0; i < 400; ++i) {
    y.push_back(poisson(r, r.unif() < 0.4 ? 1.5 : 8.0));
    x.push_back(2.0 * r.unif() - 1.0);
  }
  lm::data_table table;
  numbers y_col = y;
  table.add_column("y", std::move(y_col));
  table.add_column("x", std::move(x));
  return {std::move(table), std::move(y)};
}

sample_data three_component_counts() {
  et::rng r(57);
  numbers y, x;
  for (int i = 0; i < 900; ++i) {
    const double v = r.unif();
    const double mean = v < 0.3 ? 1.0 : (v < 0.7 ? 7.0 : 20.0);
    y.push_back(poisson(r, mean));
    x.push_back(2.0 * r.unif() - 1.0);
  }
  lm::data_table table;
  numbers y_col = y;
  table.add_column("y", std::move(y_col));
  table.add_column("x", std::move(x));
  return {std::move(table), std::move(y)};
}

sample_data counts_with_points() {
  et::rng r(59);
  numbers y, x;
  for (int i = 0; i < 600; ++i) {
    const double v = r.unif();
    y.push_back(v < 0.15 ? 0.0 : (v < 0.30 ? 3.0 : poisson(r, 6.0)));
    x.push_back(2.0 * r.unif() - 1.0);
  }
  lm::data_table table;
  numbers y_col = y;
  table.add_column("y", std::move(y_col));
  table.add_column("x", std::move(x));
  return {std::move(table), std::move(y)};
}

sample_data two_state_counts() {
  et::rng r(61);
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 400; ++i) {
    y.push_back(poisson(r, state == 0 ? 2.0 : 8.0));
    time.push_back(static_cast<double>(i));
    if (r.unif() < (state == 0 ? 0.2 : 0.35)) state = 1 - state;
  }
  lm::data_table table;
  numbers y_col = y;
  table.add_column("y", std::move(y_col));
  table.add_column("time", std::move(time));
  return {std::move(table), std::move(y)};
}

lm::model_description mixture(int k_count, bool with_equation = false) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").mixture(k_count));
  m.parameter("mu").per_component() = lm::intercept_term().role(lm::on_criterion);
  for (int k = 1; k < k_count; ++k) m.component_weight(k) = lm::intercept_term().role(lm::on_criterion);
  if (with_equation)
    m.component_weight(1) = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  return m;
}

lm::model_description points(bool inflated, bool with_equation = false) {
  lm::distrib_description law = lm::named_distrib("poisson");
  if (inflated)
    law.inflated_at(0.0).inflated_at(3.0);
  else
    law.adjusted_at(0.0).adjusted_at(3.0);
  lm::model_description m;
  m.response("y", std::move(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion);
  m.parameter("mass_at_0") =
      with_equation ? lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion)
                    : lm::intercept_term().role(lm::on_criterion);
  m.parameter("mass_at_3") = lm::intercept_term().role(lm::on_criterion);
  return m;
}

}  // namespace

TEST_CASE("confidence_intervals: the weights of two components") {
  const sample_data d = two_component_counts();
  const lm::fitted_model f = lm::fit(mixture(2), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table ci = lm::confidence_intervals(f);

  check_coefficients(f, ci);
  const double c = coefficient(f, "component_weight[1]", "intercept");
  const double s = coefficient(f, "component_weight[1]", "intercept", "standard_error");
  const double p = expit(c);
  const double error = p * (1.0 - p) * s;
  check_share(ci, "component_weight[1]", p, error, closed_form_bound);
  check_share(ci, "component_weight[2]", 1.0 - p, error, closed_form_bound);

  const lm::result_table named = lm::confidence_intervals(
      f, d.table, {{"component_weight[1]"}, {"component_weight[2]"}}, {.statistic = lm::wald_statistic{}});
  REQUIRE(named.row_count() == 2);
  for (const std::string& w : {std::string("component_weight[1]"), std::string("component_weight[2]")}) {
    const std::size_t r_ci = share_row(ci, w);
    const std::size_t r_named = share_row(named, w);
    CHECK(named.numbers("estimate")[r_named] == ci.numbers("estimate")[r_ci]);
    CHECK(named.numbers("lower")[r_named] == ci.numbers("lower")[r_ci]);
    CHECK(named.numbers("upper")[r_named] == ci.numbers("upper")[r_ci]);
  }

  const lm::result_table lrt_share =
      lm::confidence_intervals(f, d.table, {{"component_weight[1]"}}, {.statistic = lm::lrt_statistic{}});
  const lm::result_table lrt_coef = lm::confidence_intervals(
      f, d.table, {{"component_weight[1]", "intercept", "intercept"}}, {.statistic = lm::lrt_statistic{}});
  REQUIRE(lrt_share.row_count() == 1);
  REQUIRE(lrt_coef.row_count() == 1);
  CHECK(lrt_share.text("lower_state")[0] == "found");
  CHECK(lrt_share.text("upper_state")[0] == "found");
  CHECK(lrt_coef.text("lower_state")[0] == "found");
  CHECK(lrt_coef.text("upper_state")[0] == "found");
  const double expected_lower = expit(lrt_coef.numbers("lower")[0]);
  const double expected_upper = expit(lrt_coef.numbers("upper")[0]);
  check_close("lrt weight[1] lower", lrt_share.numbers("lower")[0], expected_lower, search_bound);
  check_close("lrt weight[1] upper", lrt_share.numbers("upper")[0], expected_upper, search_bound);

  const lm::fitted_profile prof = lm::profile(f, d.table, {"component_weight[1]"}, {.points = 0});
  REQUIRE(prof.interval.row_count() == 1);
  CHECK(prof.interval.text("lower_state")[0] == "found");
  CHECK(prof.interval.text("upper_state")[0] == "found");
  check_close("profile weight[1] lower", prof.interval.numbers("lower")[0], expected_lower, search_bound);
  check_close("profile weight[1] upper", prof.interval.numbers("upper")[0], expected_upper, search_bound);

  check_share_searches(f, d.table, "component_weight[1]", "component_weight[2]");
}

TEST_CASE("confidence_intervals: the weights of three components") {
  const sample_data d = three_component_counts();
  const lm::fitted_model f = lm::fit(mixture(3), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table ci = lm::confidence_intervals(f);

  const auto neg_ll = [&](const numbers& t) {
    const numbers p = shares_of({t[0], t[1]});
    const double mu[3] = {std::exp(t[2]), std::exp(t[3]), std::exp(t[4])};
    const double log_p[3] = {std::log(p[0]), std::log(p[1]), std::log(p[2])};
    double total = 0.0;
    for (const double yi : d.y) {
      const double a0 = log_p[0] + log_poisson(yi, mu[0]);
      const double a1 = log_p[1] + log_poisson(yi, mu[1]);
      const double a2 = log_p[2] + log_poisson(yi, mu[2]);
      const double m = std::fmax(a0, std::fmax(a1, a2));
      total -= m + std::log(std::exp(a0 - m) + std::exp(a1 - m) + std::exp(a2 - m));
    }
    return total;
  };

  const numbers theta{coefficient(f, "component_weight[1]", "intercept"),
                      coefficient(f, "component_weight[2]", "intercept"),
                      coefficient(f, "mu[1]", "intercept"),
                      coefficient(f, "mu[2]", "intercept"),
                      coefficient(f, "mu[3]", "intercept")};
  check_coefficients(f, ci);

  const numbers p = shares_of({theta[0], theta[1]});
  const numbers cov = covariance_by_differences(neg_ll, theta);
  double sum = 0.0;
  for (std::size_t k = 0; k < 3; ++k) {
    const std::string w = "component_weight[" + std::to_string(k + 1) + "]";
    check_share(ci, w, p[k], share_error(p, k, cov, theta.size(), 0), difference_bound);
    sum += ci.numbers("estimate")[share_row(ci, w)];
  }
  check_close("three weights sum to 1", sum, 1.0, 1e-14);

  CHECK(error_of([&] {
          (void)lm::confidence_intervals(f, d.table, {{"component_weight[1]"}}, {.statistic = lm::lrt_statistic{}});
        }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)lm::profile(f, d.table, {"component_weight[1]"}, {.points = 0}); }).code() ==
        code::not_applicable);

  const lm::result_table named = lm::confidence_intervals(
      f, d.table, {{"component_weight[1]"}, {"component_weight[2]"}, {"component_weight[3]"}},
      {.statistic = lm::wald_statistic{}});
  REQUIRE(named.row_count() == 3);
  for (int k = 1; k <= 3; ++k) {
    const std::string w = "component_weight[" + std::to_string(k) + "]";
    const std::size_t r_ci = share_row(ci, w);
    const std::size_t r_named = share_row(named, w);
    CHECK(named.numbers("estimate")[r_named] == ci.numbers("estimate")[r_ci]);
    CHECK(named.numbers("lower")[r_named] == ci.numbers("lower")[r_ci]);
    CHECK(named.numbers("upper")[r_named] == ci.numbers("upper")[r_ci]);
  }
}

TEST_CASE("confidence_intervals: the moves between two hidden states" * doctest::test_suite("slow")) {
  const sample_data d = two_state_counts();
  for (const bool penalized : {true, false}) {
    CAPTURE(penalized);
    lm::fit_options options = tight;
    if (penalized) options.method = lm::fit_method::penalized_likelihood;
    const auto constant = [&] {
      return penalized ? lm::intercept_term() : lm::intercept_term().role(lm::on_criterion);
    };
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
    m.parameter("mu").per_component() = constant();
    m.transition(1, 2) = constant();
    m.transition(2, 1) = constant();
    const lm::fitted_model f = lm::fit(m, d.table, options);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_share_searches(f, d.table, "transition[1, 2]", "transition[1, 1]");
    if (!penalized) check_share_searches(f, d.table, "transition[2, 1]", "transition[2, 2]");
  }
}

TEST_CASE("confidence_intervals: points of mass at 0 and 3 with their own probabilities") {
  const sample_data d = counts_with_points();
  const lm::fitted_model f = lm::fit(points(false), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table ci = lm::confidence_intervals(f);

  check_coefficients(f, ci);
  const auto check_point = [&](const std::string& name, double value) {
    std::size_t count = 0;
    for (const double yi : d.y)
      if (yi == value) ++count;
    const double n = static_cast<double>(d.y.size());
    const double p = static_cast<double>(count) / n;
    check_share(ci, name, p, std::sqrt(p * (1.0 - p) / n), frequency_bound);
  };
  check_point("mass_at_0", 0.0);
  check_point("mass_at_3", 3.0);
}

TEST_CASE("confidence_intervals: probability added at 0 and 3") {
  const sample_data d = counts_with_points();
  const lm::fitted_model f = lm::fit(points(true), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table ci = lm::confidence_intervals(f);

  const auto neg_ll = [&](const numbers& t) {
    const double mu = std::exp(t[0]);
    const numbers q = shares_of({t[1], t[2]});
    double total = 0.0;
    for (const double yi : d.y) {
      double prob = q[2] * std::exp(log_poisson(yi, mu));
      if (yi == 0.0) prob += q[0];
      if (yi == 3.0) prob += q[1];
      total -= std::log(prob);
    }
    return total;
  };

  const numbers theta{coefficient(f, "mu", "intercept"),
                      coefficient(f, "mass_at_0", "intercept"),
                      coefficient(f, "mass_at_3", "intercept")};
  check_coefficients(f, ci);

  const numbers q = shares_of({theta[1], theta[2]});
  const numbers cov = covariance_by_differences(neg_ll, theta);
  check_share(ci, "mass_at_0", q[0], share_error(q, 0, cov, theta.size(), 1), difference_bound);
  check_share(ci, "mass_at_3", q[1], share_error(q, 1, cov, theta.size(), 1), difference_bound);
}

TEST_CASE("confidence_intervals: shares with an equation") {
  {
    const sample_data d = two_component_counts();
    const lm::fitted_model f = lm::fit(mixture(2, true), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table ci = lm::confidence_intervals(f);
    check_coefficients(f, ci);
    CHECK_FALSE(has_share(ci, "component_weight[1]"));
    CHECK_FALSE(has_share(ci, "component_weight[2]"));
  }
  {
    const sample_data d = three_component_counts();
    const lm::fitted_model f = lm::fit(mixture(3, true), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table ci = lm::confidence_intervals(f);
    check_coefficients(f, ci);
    CHECK_FALSE(has_share(ci, "component_weight[1]"));
    CHECK_FALSE(has_share(ci, "component_weight[2]"));
    CHECK_FALSE(has_share(ci, "component_weight[3]"));
  }
  {
    const sample_data d = counts_with_points();
    const lm::fitted_model f = lm::fit(points(true, true), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table ci = lm::confidence_intervals(f);
    check_coefficients(f, ci);
    CHECK_FALSE(has_share(ci, "mass_at_0"));
    CHECK_FALSE(has_share(ci, "mass_at_3"));
  }
}
