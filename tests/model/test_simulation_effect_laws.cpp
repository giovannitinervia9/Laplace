// Simulation of new random effects from non-Gaussian laws: effect_quantile(), empirical quantiles,
// multi-coordinate blocks, agreement with fitted_model::simulate(), and refusals.
#include "fit_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>
#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;
namespace ld = laplace::distrib;

namespace {

struct effect_law_spec {
  std::string name;
  std::vector<std::pair<std::string, double>> params;
};

const std::vector<effect_law_spec>& effect_laws() {
  static const std::vector<effect_law_spec> laws = {
      {"gaussian1", {{"sigma", 0.7}}},
      {"gaussian2", {{"v", 0.5}}},
      {"gaussian3", {{"tau", 2.0}}},
      {"student_t1", {{"sigma", 0.7}, {"nu", 4.0}}},
      {"student_t2", {{"sigma", 0.7}, {"nu", 4.0}}},
      {"logistic", {{"sigma", 0.4}}},
      {"cauchy", {{"sigma", 0.5}}},
      {"gumbel", {{"sigma", 0.6}}},
      {"skewnormal", {{"sigma", 0.8}, {"gamma", 0.6}}},
      {"pseudohuber", {{"sigma", 0.6}, {"nu", 1.5}}},
  };
  return laws;
}

numbers theta_of(const effect_law_spec& spec) {
  numbers theta;
  theta.reserve(spec.params.size());
  for (const auto& [pname, pval] : spec.params) theta.push_back(pval);
  return theta;
}

const effect_law_spec& spec_of(const std::string& name) {
  for (const auto& s : effect_laws())
    if (s.name == name) return s;
  FAIL("unknown effect law");
  return effect_laws().front();
}

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s / static_cast<double>(v.size());
}

double variance_of(const numbers& v) {
  const double m = mean_of(v);
  double s = 0.0;
  for (const double x : v) s += (x - m) * (x - m);
  return s / static_cast<double>(v.size() - 1);
}

double covariance_of(const numbers& p, const numbers& q) {
  const double mp = mean_of(p), mq = mean_of(q);
  double s = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) s += (p[i] - mp) * (q[i] - mq);
  return s / static_cast<double>(p.size() - 1);
}

double correlation_of(const numbers& p, const numbers& q) {
  return covariance_of(p, q) / std::sqrt(variance_of(p) * variance_of(q));
}

void same(const lm::result_table& a, const lm::result_table& b, double bound) {
  REQUIRE(a.columns().size() == b.columns().size());
  for (std::size_t k = 0; k < a.columns().size(); ++k) {
    const std::string& name = a.columns()[k].name;
    CHECK(name == b.columns()[k].name);
    const numbers &va = a.numbers(name), &vb = b.numbers(name);
    REQUIRE(va.size() == vb.size());
    for (std::size_t i = 0; i < va.size(); ++i) CHECK(relative(va[i], vb[i]) <= bound);
  }
}

lm::data_table one_row_per_level_table(int levels) {
  std::vector<int> g;
  labels names;
  g.reserve(static_cast<std::size_t>(levels));
  names.reserve(static_cast<std::size_t>(levels));
  for (int k = 0; k < levels; ++k) {
    names.push_back("g" + std::to_string(k));
    g.push_back(k);
  }
  lm::data_table t;
  t.add_factor("g", std::move(g), std::move(names));
  return t;
}

lm::data_table two_rows_per_level_table(int levels) {
  numbers x;
  std::vector<int> g;
  labels names;
  x.reserve(static_cast<std::size_t>(levels) * 2);
  g.reserve(static_cast<std::size_t>(levels) * 2);
  names.reserve(static_cast<std::size_t>(levels));
  for (int k = 0; k < levels; ++k) {
    names.push_back("g" + std::to_string(k));
    g.push_back(k);
    x.push_back(0.0);
    g.push_back(k);
    x.push_back(1.0);
  }
  lm::data_table t;
  t.add_column("x", std::move(x));
  t.add_factor("g", std::move(g), std::move(names));
  return t;
}

template <class D>
void check_effect_quantile(const std::string& name) {
  const numbers theta = theta_of(spec_of(name));
  constexpr double locations[] = {0.0, -1.3};
  constexpr double scores[] = {-35.0, -12.0, -6.0, -2.0, -0.3, 0.0, 0.3, 2.0, 6.0, 12.0, 35.0};
  const double pi = std::acos(-1.0);
  for (const double location : locations) {
    numbers full;
    full.reserve(1 + theta.size());
    full.push_back(location);
    full.insert(full.end(), theta.begin(), theta.end());
    const D d = ld::distrib_with_params(D{}, full.data());
    for (const double z : scores) {
      const double b = lm::effect_quantile(name, location, theta, z);
      const std::string label = name + " " + std::to_string(z);
      const double tail = z <= 0.0 ? ld::distrib_log_cdf(d, b) : ld::distrib_log_ccdf(d, b);
      const double expected = z <= 0.0 ? laplace::math::log_Phi(z) : laplace::math::log_Phi(-z);
      check_close(label, tail, expected, 1e-14);
      if (name == "gaussian1") {
        check_close(label + " closed", b, location + theta[0] * z, 1e-14);
      } else if (name == "logistic") {
        check_close(label + " closed", b,
                    location + theta[0] * (laplace::math::log_Phi(z) - laplace::math::log_Phi(-z)), 1e-14);
      } else if (name == "cauchy" && std::fabs(z) <= 2.0) {
        check_close(label + " closed", b, location + theta[0] * std::tan(pi * (laplace::math::Phi(z) - 0.5)), 1e-14);
      }
    }
  }
}

void check_quantiles(const std::string& law, double location, const numbers& theta, const numbers& sample) {
  REQUIRE(sample.size() == 40000);
  constexpr double probs[] = {0.02, 0.25, 0.5, 0.75, 0.98};
  for (const double p : probs) {
    const double q = lm::effect_quantile(law, location, theta, laplace::math::Phi_inv(p));
    std::size_t below = 0;
    for (const double v : sample)
      if (v <= q) ++below;
    const double share = static_cast<double>(below) / static_cast<double>(sample.size());
    CAPTURE(law);
    CAPTURE(p);
    CAPTURE(share);
    CHECK(std::fabs(share - p) < 4.5 * std::sqrt(p * (1.0 - p) / 40000.0));
  }
}

numbers collect_all(const lm::result_table& out) {
  numbers all;
  for (const auto& c : out.columns()) {
    const numbers& col = out.numbers(c.name);
    all.insert(all.end(), col.begin(), col.end());
  }
  return all;
}

void collect_level_and_slope(const lm::result_table& out, int levels, numbers& level, numbers& slope) {
  level.clear();
  slope.clear();
  level.reserve(static_cast<std::size_t>(levels) * out.columns().size());
  slope.reserve(static_cast<std::size_t>(levels) * out.columns().size());
  for (const auto& c : out.columns()) {
    const numbers& col = out.numbers(c.name);
    REQUIRE(col.size() == static_cast<std::size_t>(levels) * 2);
    for (int k = 0; k < levels; ++k) {
      const double y0 = col[static_cast<std::size_t>(2 * k)];
      const double y1 = col[static_cast<std::size_t>(2 * k + 1)];
      level.push_back(y0);
      slope.push_back(y1 - y0);
    }
  }
}

}  // namespace

TEST_CASE("effect laws: the value of a normal score") {
  check_effect_quantile<ld::gaussian1_distrib>("gaussian1");
  check_effect_quantile<ld::gaussian2_distrib>("gaussian2");
  check_effect_quantile<ld::gaussian3_distrib>("gaussian3");
  check_effect_quantile<ld::student_t1_distrib>("student_t1");
  check_effect_quantile<ld::student_t2_distrib>("student_t2");
  check_effect_quantile<ld::logistic_distrib>("logistic");
  check_effect_quantile<ld::cauchy_distrib>("cauchy");
  check_effect_quantile<ld::gumbel_distrib>("gumbel");
  check_effect_quantile<ld::skewnormal_distrib>("skewnormal");
  check_effect_quantile<ld::pseudohuber_distrib>("pseudohuber");

  for (const std::string& name : {"gaussian1", "gaussian2", "gaussian3", "student_t1", "student_t2", "logistic",
                                  "cauchy", "gumbel", "skewnormal", "pseudohuber"}) {
    CAPTURE(name);
    CHECK(lm::has_effect_quantile(name));
  }
  for (const std::string& name : {"laplace1", "powerexp", "enet", "mvgaussian1", "gamma1"}) {
    CAPTURE(name);
    CHECK_FALSE(lm::has_effect_quantile(name));
  }
  CHECK(error_of([&] { (void)lm::effect_quantile("laplace1", 0.0, {1.0}, 0.0); }).code() == code::not_applicable);
}

TEST_CASE("simulation: new effects have the quantiles of their law") {
  const lm::data_table table = one_row_per_level_table(200);
  const std::vector<lm::start_value> values = {{"sigma", "intercept", "intercept", -30.0}};

  for (const auto& spec : effect_laws()) {
    lm::distrib_description d = lm::named_distrib(spec.name);
    for (const auto& [pname, pval] : spec.params) d.hold(pname, pval);
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::random_term("g", {.law = std::move(d)});
    m.parameter("sigma") = lm::intercept_term();

    const lm::result_table out = lm::simulate(m, table, values, 200, 17);
    check_quantiles(spec.name, 0.0, theta_of(spec), collect_all(out));
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::random_term("g", {.law = lm::named_distrib("student_t1").hold("mu", 0.4).hold("sigma", 0.7).hold("nu", 4.0)});
    m.parameter("sigma") = lm::intercept_term();

    const lm::result_table out = lm::simulate(m, table, values, 200, 17);
    check_quantiles("student_t1", 0.4, {0.7, 4.0}, collect_all(out));
  }
}

TEST_CASE("simulation: effects of two coordinates with laws of their own") {
  constexpr int levels = 200;
  const lm::data_table table = two_rows_per_level_table(levels);
  const std::vector<lm::start_value> values = {{"sigma", "intercept", "intercept", -30.0}};

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto b = m.effects("b", {.by = "g"})
                 .coordinate("level", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 4.0))
                 .coordinate("slope", lm::named_distrib("gaussian1").hold("sigma", 0.5));
    m.parameter("mu") = b["level"] + b["slope"] * lm::column("x");
    m.parameter("sigma") = lm::intercept_term();

    const lm::result_table out = lm::simulate(m, table, values, 200, 17);
    numbers level, slope;
    collect_level_and_slope(out, levels, level, slope);
    check_quantiles("student_t1", 0.0, {0.7, 4.0}, level);
    check_quantiles("gaussian1", 0.0, {0.5}, slope);

    const ld::student_t1_distrib t_law{0.0, 0.7, 4.0};
    numbers z_level, z_slope;
    z_level.reserve(level.size());
    z_slope.reserve(slope.size());
    for (std::size_t i = 0; i < level.size(); ++i) {
      z_level.push_back(laplace::math::Phi_inv(t_law.cdf(level[i])));
      z_slope.push_back(slope[i] / 0.5);
    }
    CHECK(std::fabs(correlation_of(z_level, z_slope)) < 4.5 / std::sqrt(40000.0));
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::random_term(
        "g", {"1", "x"}, {.law = lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 4.0)});
    m.parameter("sigma") = lm::intercept_term();

    const lm::result_table out = lm::simulate(m, table, values, 200, 17);
    numbers level, slope;
    collect_level_and_slope(out, levels, level, slope);
    check_quantiles("student_t1", 0.0, {0.7, 4.0}, level);
    check_quantiles("student_t1", 0.0, {0.7, 4.0}, slope);
  }
}

TEST_CASE("simulation: the draws of a fit with effects of another law") {
  et::rng r(21);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 30; ++k) {
    names.push_back("g" + std::to_string(k));
    const double a = 0.8 * r.norm();
    for (int i = 0; i < 6; ++i) {
      g.push_back(k);
      y.push_back(2.0 + a + 0.5 * r.norm());
    }
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_factor("g", std::move(g), std::move(names));

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() + lm::random_term("g", {.law = lm::named_distrib("student_t1").hold("nu", 5.0)});

  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  same(f.simulate(t, 3, 7), lm::simulate(f.description(), t, lm::start_from(f), 3, 7), 1e-14);

  lm::data_table new_level;
  new_level.add_factor("g", std::vector<int>{0}, labels{"new"});
  const lm::result_table out = f.simulate(new_level, 3, 7);
  REQUIRE(out.columns().size() == 3);
  for (const auto& c : out.columns()) {
    const numbers& col = out.numbers(c.name);
    REQUIRE(col.size() == 1);
    CHECK(std::isfinite(col[0]));
  }
}

TEST_CASE("simulation: laws of the effects that are not drawn") {
  const lm::data_table table = one_row_per_level_table(200);
  const std::vector<lm::start_value> values = {{"sigma", "intercept", "intercept", -30.0}};

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::random_term("g", {.law = lm::named_distrib("laplace1").hold("sigma", 1.0)});
    m.parameter("sigma") = lm::intercept_term();

    const lm::model_error e = error_of([&] { (void)lm::simulate(m, table, values, 2, 1); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("laplace1") != std::string::npos);
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::random_term("g", {.law = lm::mvstudent_distrib()});
    m.parameter("sigma") = lm::intercept_term();
    const std::vector<lm::start_value> mv_values = {
        {"mu", "random(g)", "sd[1]", 0.8},
        {"mu", "random(g)", "nu", 5.0},
        {"sigma", "intercept", "intercept", -30.0}};

    const lm::model_error e = error_of([&] { (void)lm::simulate(m, table, mv_values, 2, 1); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("mvstudent") != std::string::npos);
  }
}
