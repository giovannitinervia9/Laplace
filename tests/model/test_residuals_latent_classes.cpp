// residual_table() of models with latent classes: against the sequential mixture weights in the order of the data.
#include "after_fit_common.hpp"

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/register_law.hpp>
#include <laplace/model/save_fit.hpp>
#include <laplace/model/simulation.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace after_fit_test;

namespace {

#ifdef LAPLACE_TEST_ENTER_LATENT
[[maybe_unused]] const bool entered =
    lm::enter_law_form<laplace::distrib::finite_mixture_distrib<laplace::distrib::gaussian1_distrib, 2>,
                       laplace::engine::latent_class_distrib_list>("gaussian1");
#endif

using enum lm::residual_kind;
using laplace::math::Phi_inv;

const numbers counts{1, 0, 2, 9, 11, 1, 2, 8, 10, 12, 0, 1, 9, 7, 3, 1};
const std::vector<int> interleaved_groups{0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 2, 2};
const labels interleaved_levels{"a", "b", "c", "d", "e", "f", "empty"};

double log_poisson(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

// P(Y < y) and P(Y <= y) for a Poisson law by direct sums of its mass.
std::pair<double, double> poisson_cdf(double y, double mu) {
  double below = 0.0, term = std::exp(-mu);
  for (double k = 0.0; k < y; ++k) below += term, term *= mu / (k + 1.0);
  return {below, below + term};
}

double draw_poisson(et::rng& r, double mu) {
  const double u = r.unif();
  double cdf = 0.0, term = std::exp(-mu);
  for (int k = 0; k < 1000; ++k) {
    cdf += term;
    if (u < cdf) return static_cast<double>(k);
    term *= mu / static_cast<double>(k + 1);
  }
  return 1000.0;
}

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::fit_options from(std::vector<lm::start_value> starts) {
  starts.push_back({"mu[1]", "intercept", "intercept", 0.2});
  starts.push_back({"mu[2]", "intercept", "intercept", 2.2});
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12, .starts = std::move(starts)};
}

labels column_names(const lm::result_table& t) {
  labels names;
  for (const auto& c : t.columns()) names.push_back(c.name);
  return names;
}

std::array<double, 2> fitted_means(const lm::fitted_model& f) {
  const lm::result_table v = f.fitted_value_table();
  const numbers& m1 = v.numbers("mu[1]");
  const numbers& m2 = v.numbers("mu[2]");
  for (std::size_t i = 0; i < m1.size(); ++i)
    if (!std::isnan(m1[i]) && !std::isnan(m2[i])) return {m1[i], m2[i]};
  FAIL("every row of fitted_value_table() is NaN");
  return {0.0, 0.0};
}

double uniform(std::uint64_t seed, std::size_t row) {
  laplace::distrib::counter_uniform_source source{seed, row};
  return laplace::distrib::open_unit_uniform(source);
}

code refusal(const lm::fitted_model& f, lm::residual_kind kind) {
  try {
    (void)f.residual_table(kind);
  } catch (const lm::model_error& e) {
    return e.code();
  }
  return code::internal_error;
}

double diff_or_inf(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::infinity();
  return std::fabs(a - b);
}

void update_worst(double& worst, double d) {
  if (std::isnan(d)) worst = std::numeric_limits<double>::infinity();
  else if (d > worst) worst = d;
}

bool same_table(const lm::result_table& a, const lm::result_table& b) {
  const auto& ca = a.columns();
  const auto& cb = b.columns();
  if (ca.size() != cb.size()) return false;
  for (std::size_t k = 0; k < ca.size(); ++k) {
    if (ca[k].name != cb[k].name || ca[k].values.index() != cb[k].values.index()) return false;
    if (const auto* ta = std::get_if<labels>(&ca[k].values)) {
      if (*ta != std::get<labels>(cb[k].values)) return false;
    } else {
      const numbers& va = std::get<numbers>(ca[k].values);
      const numbers& vb = std::get<numbers>(cb[k].values);
      if (va.size() != vb.size()) return false;
      for (std::size_t i = 0; i < va.size(); ++i)
        if (!(va[i] == vb[i] || (std::isnan(va[i]) && std::isnan(vb[i])))) return false;
    }
  }
  return true;
}

struct hand_row {
  std::array<double, 2> log_w;
  double below = 0.0;
  double at_most = 0.0;
  double mean = 0.0;
  double variance = 0.0;
};

// For each row of a two-class Poisson latent-class model, the weights given the earlier rows of its level (in
// logarithms), P(Y < y) and P(Y <= y) by direct sums, and the mixture mean and variance.
std::vector<hand_row> by_hand(const numbers& y, const std::vector<int>& g, int n_groups,
                              const std::array<double, 2>& mu, const std::array<double, 2>& w0) {
  std::vector<std::array<double, 2>> running(static_cast<std::size_t>(n_groups),
                                             {std::log(w0[0]), std::log(w0[1])});
  std::vector<hand_row> out(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) {
    auto& r = running[static_cast<std::size_t>(g[i])];
    const double peak = std::max(r[0], r[1]);
    const double T = peak + std::log(std::exp(r[0] - peak) + std::exp(r[1] - peak));
    const std::array<double, 2> lw{r[0] - T, r[1] - T};
    const std::array<double, 2> w{std::exp(lw[0]), std::exp(lw[1])};
    const auto [b0, a0] = poisson_cdf(y[i], mu[0]);
    const auto [b1, a1] = poisson_cdf(y[i], mu[1]);
    const double m = w[0] * mu[0] + w[1] * mu[1];
    const double v = w[0] * (mu[0] + mu[0] * mu[0]) + w[1] * (mu[1] + mu[1] * mu[1]) - m * m;
    out[i] = {lw, w[0] * b0 + w[1] * b1, w[0] * a0 + w[1] * a1, m, v};
    r[0] = lw[0] + log_poisson(y[i], mu[0]);
    r[1] = lw[1] + log_poisson(y[i], mu[1]);
  }
  return out;
}

double check_against_hand(const lm::fitted_model& f, const numbers& y, const std::vector<int>& g, int n_groups,
                          const std::vector<std::uint64_t>& seeds) {
  const std::array<double, 2> mu = fitted_means(f);
  const std::array<double, 2> w0{constant(f, "component_weight[1]"), constant(f, "component_weight[2]")};
  const std::vector<hand_row> expected = by_hand(y, g, n_groups, mu, w0);

  double worst = 0.0;
  for (const std::uint64_t seed : seeds) {
    const lm::result_table q = f.residual_table(quantile, seed);
    const numbers& r = q.numbers("residual");
    const numbers& pb = q.numbers("probability_below");
    const numbers& pa = q.numbers("probability_at_most");
    REQUIRE(r.size() == y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double v = uniform(seed, i);
      const double u = (1.0 - v) * expected[i].below + v * expected[i].at_most;
      update_worst(worst, diff_or_inf(r[i], Phi_inv(u)));
      update_worst(worst, diff_or_inf(pb[i], expected[i].below));
      update_worst(worst, diff_or_inf(pa[i], expected[i].at_most));
    }
  }
  const lm::result_table resp = f.residual_table(response);
  const lm::result_table pear = f.residual_table(pearson);
  const numbers& rr = resp.numbers("residual");
  const numbers& rp = pear.numbers("residual");
  REQUIRE(rr.size() == y.size());
  REQUIRE(rp.size() == y.size());
  for (std::size_t i = 0; i < y.size(); ++i) {
    update_worst(worst, diff_or_inf(rr[i], y[i] - expected[i].mean));
    update_worst(worst, diff_or_inf(rp[i], (y[i] - expected[i].mean) / std::sqrt(expected[i].variance)));
  }
  return worst;
}

void check_quantile_diagnostics(const char* label, const numbers& r, std::size_t n_levels, std::size_t per_level) {
  const std::size_t n = n_levels * per_level;
  REQUIRE(r.size() == n);
  double sum = 0.0;
  for (const double v : r) {
    REQUIRE(std::isfinite(v));
    sum += v;
  }
  const double mean = sum / static_cast<double>(n);
  double sq = 0.0;
  for (const double v : r) sq += (v - mean) * (v - mean);
  const double sd = std::sqrt(sq / static_cast<double>(n - 1));

  const std::size_t pairs = n_levels * (per_level - 1);
  double sx = 0.0, sy = 0.0;
  for (std::size_t l = 0; l < n_levels; ++l)
    for (std::size_t j = 0; j + 1 < per_level; ++j)
      sx += r[l * per_level + j], sy += r[l * per_level + j + 1];
  const double mx = sx / static_cast<double>(pairs), my = sy / static_cast<double>(pairs);
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (std::size_t l = 0; l < n_levels; ++l)
    for (std::size_t j = 0; j + 1 < per_level; ++j) {
      const double dx = r[l * per_level + j] - mx, dy = r[l * per_level + j + 1] - my;
      sxx += dx * dx, syy += dy * dy, sxy += dx * dy;
    }
  const double corr = sxy / std::sqrt(sxx * syy);

  MESSAGE(std::string(label) << ": mean=" << mean << ", sd=" << sd << ", lag1=" << corr);
  CHECK(std::fabs(mean) <= 4.0 / std::sqrt(static_cast<double>(n)));
  CHECK(std::fabs(sd - 1.0) <= 4.0 / std::sqrt(2.0 * static_cast<double>(n)));
  CHECK(std::fabs(corr) <= 4.0 / std::sqrt(static_cast<double>(pairs)));
}

}  // namespace

TEST_CASE("residuals of latent classes: one row a level") {
  std::vector<int> g(counts.size());
  labels names;
  names.reserve(counts.size());
  for (std::size_t i = 0; i < counts.size(); ++i) {
    g[i] = static_cast<int>(i);
    names.push_back("g" + std::to_string(i));
  }
  lm::data_table t;
  t.add_column("y", counts);
  t.add_factor("g", g, names);

  const lm::fitted_model mix = lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), t, from({}));
  const lm::fitted_model cls =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t, from({}));
  REQUIRE(mix.certificate().state == lm::certificate_state::converged);
  REQUIRE(cls.certificate().state == lm::certificate_state::converged);

  double worst = 0.0;
  for (const lm::residual_kind kind : {quantile, response, pearson}) {
    const lm::result_table a = cls.residual_table(kind);
    const lm::result_table b = mix.residual_table(kind);
    REQUIRE(a.columns().size() == b.columns().size());
    for (std::size_t c = 0; c < a.columns().size(); ++c) {
      CHECK(a.columns()[c].name == b.columns()[c].name);
      const numbers& va = std::get<numbers>(a.columns()[c].values);
      const numbers& vb = std::get<numbers>(b.columns()[c].values);
      REQUIRE(va.size() == vb.size());
      for (std::size_t i = 0; i < va.size(); ++i) update_worst(worst, diff_or_inf(va[i], vb[i]));
    }
  }
  CHECK(worst <= 1e-7);
}

TEST_CASE("residuals of latent classes: against the sums") {
  lm::data_table t;
  t.add_column("y", counts);
  t.add_factor("g", interleaved_groups, interleaved_levels);

  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double worst = check_against_hand(f, counts, interleaved_groups, 7, {1, 5});
  MESSAGE("against the sums worst difference: " << worst);
  CHECK(worst <= 1e-10);
}

TEST_CASE("residuals of latent classes: the order of the rows") {
  lm::data_table orig_table;
  orig_table.add_column("y", counts);
  orig_table.add_factor("g", interleaved_groups, interleaved_levels);
  const lm::fitted_model orig =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), orig_table, from({}));
  REQUIRE(orig.certificate().state == lm::certificate_state::converged);

  numbers rev_y = counts;
  std::vector<int> rev_g = interleaved_groups;
  std::ranges::reverse(rev_y);
  std::ranges::reverse(rev_g);
  lm::data_table rev_table;
  rev_table.add_column("y", rev_y);
  rev_table.add_factor("g", rev_g, interleaved_levels);
  const lm::fitted_model rev =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), rev_table, from({}));
  REQUIRE(rev.certificate().state == lm::certificate_state::converged);

  const double worst = check_against_hand(rev, rev_y, rev_g, 7, {1});
  CHECK(worst <= 1e-10);

  const numbers r_orig = orig.residual_table(response).numbers("residual");
  const numbers r_rev = rev.residual_table(response).numbers("residual");
  double max_change = 0.0;
  for (std::size_t i = 0; i < counts.size(); ++i)
    update_worst(max_change, diff_or_inf(r_rev[i], r_orig[counts.size() - 1 - i]));
  CHECK(std::isfinite(max_change));
  CHECK(max_change > 1e-3);
}

TEST_CASE("residuals of latent classes: a row without a response") {
  lm::data_table base_table;
  base_table.add_column("y", counts);
  base_table.add_factor("g", interleaved_groups, interleaved_levels);
  const lm::fitted_model base =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), base_table, from({}));
  REQUIRE(base.certificate().state == lm::certificate_state::converged);

  numbers y = counts;
  std::vector<int> g = interleaved_groups;
  y.insert(y.begin() + 2, std::numeric_limits<double>::quiet_NaN());
  g.insert(g.begin() + 2, 0);
  lm::data_table with_nan;
  with_nan.add_column("y", y);
  with_nan.add_factor("g", g, interleaved_levels);
  lm::fit_options opt = from({});
  opt.missing = lm::missing_rule::drop_rows;
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), with_nan, opt);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.residual_table(quantile);
  const lm::result_table resp = f.residual_table(response);
  const lm::result_table pear = f.residual_table(pearson);
  CHECK(std::isnan(q.numbers("residual")[2]));
  CHECK(std::isnan(q.numbers("probability_below")[2]));
  CHECK(std::isnan(q.numbers("probability_at_most")[2]));
  CHECK(std::isnan(resp.numbers("residual")[2]));
  CHECK(std::isnan(pear.numbers("residual")[2]));

  const numbers r_base = base.residual_table(response).numbers("residual");
  const numbers& r_nan = resp.numbers("residual");
  double worst = 0.0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const std::size_t j = i < 2 ? i : i + 1;
    update_worst(worst, diff_or_inf(r_nan[j], r_base[i]));
  }
  CHECK(worst <= 1e-8);
}

TEST_CASE("residuals of latent classes: a long level") {
  constexpr std::size_t per_level = 2000;
  const std::array<double, 3> level_means{2.0, 9.0, 2.0};
  et::rng r(19);
  numbers y;
  std::vector<int> g;
  y.reserve(3 * per_level);
  g.reserve(3 * per_level);
  for (int lv = 0; lv < 3; ++lv)
    for (std::size_t j = 0; j < per_level; ++j)
      y.push_back(draw_poisson(r, level_means[static_cast<std::size_t>(lv)])), g.push_back(lv);

  lm::data_table t;
  t.add_column("y", y);
  t.add_factor("g", g, {"one", "two", "three"});
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  for (const lm::residual_kind kind : {quantile, response, pearson}) {
    const numbers res = f.residual_table(kind).numbers("residual");
    REQUIRE(res.size() == y.size());
    for (const double v : res) CHECK(std::isfinite(v));
  }
  const double worst = check_against_hand(f, y, g, 3, {1});
  CHECK(worst <= 1e-8);
}

TEST_CASE("residuals of latent classes: the right model" * doctest::test_suite("slow")) {
  constexpr std::size_t n_levels = 300, per_level = 8, n = n_levels * per_level;
  std::vector<int> g(n);
  labels names;
  names.reserve(n_levels);
  for (std::size_t l = 0; l < n_levels; ++l) names.push_back("g" + std::to_string(l));
  for (std::size_t i = 0; i < n; ++i) g[i] = static_cast<int>(i / per_level);

  // Poisson
  {
    const lm::model_description m = two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
    lm::data_table grid;
    grid.add_factor("g", g, names);
    const std::vector<lm::start_value> values{
        {"mu[1]", "intercept", "intercept", std::log(2.0)},
        {"mu[2]", "intercept", "intercept", std::log(5.0)},
        {"component_weight[1]", "intercept", "intercept", std::log(0.6 / 0.4)},
    };
    const lm::result_table sim = lm::simulate(m, grid, values, 1, 23);
    lm::data_table data;
    data.add_column("y", numbers(sim.numbers("draw[1]")));
    data.add_factor("g", g, names);
    const lm::fitted_model f = lm::fit(
        m, data,
        {.method = lm::fit_method::penalized_likelihood,
         .inner_tolerance = 1e-12,
         .starts = {{"mu[1]", "intercept", "intercept", std::log(1.8)},
                    {"mu[2]", "intercept", "intercept", std::log(5.5)}}});
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_quantile_diagnostics("poisson", f.residual_table(quantile, 1).numbers("residual"), n_levels, per_level);
  }

  // gaussian1
  {
    lm::model_description m = two_means(lm::named_distrib("gaussian1").latent_classes(2, {.by = "g"}));
    m.parameter("sigma") = lm::intercept_term();
    lm::data_table grid;
    grid.add_factor("g", g, names);
    const std::vector<lm::start_value> values{
        {"mu[1]", "intercept", "intercept", 0.0},
        {"mu[2]", "intercept", "intercept", 2.0},
        {"sigma", "intercept", "intercept", 0.0},
        {"component_weight[1]", "intercept", "intercept", std::log(0.6 / 0.4)},
    };
    const lm::result_table sim = lm::simulate(m, grid, values, 1, 29);
    lm::data_table data;
    data.add_column("y", numbers(sim.numbers("draw[1]")));
    data.add_factor("g", g, names);
    const lm::fitted_model f = lm::fit(
        m, data,
        {.method = lm::fit_method::penalized_likelihood,
         .inner_tolerance = 1e-12,
         .starts = {{"mu[1]", "intercept", "intercept", -0.2},
                    {"mu[2]", "intercept", "intercept", 2.2},
                    {"sigma", "intercept", "intercept", 0.0}}});
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_quantile_diagnostics("gaussian1", f.residual_table(quantile, 1).numbers("residual"), n_levels, per_level);
  }
}

TEST_CASE("residuals of latent classes: saved") {
  lm::data_table t;
  t.add_column("y", counts);
  t.add_factor("g", interleaved_groups, interleaved_levels);

  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  for (const lm::residual_kind kind : {quantile, response, pearson})
    CHECK(back.residual_table(kind).columns() == f.residual_table(kind).columns());
  CHECK(column_names(f.component_probability_table()) ==
        labels{"grouping", "level", "component_probability[1]", "component_probability[2]"});
  CHECK(column_names(back.component_probability_table()) ==
        labels{"grouping", "level", "component_probability[1]", "component_probability[2]"});

  lm::fitted_model_data old_data = f.data();
  old_data.probabilities.resize(1);
  const lm::fitted_model old_fit(std::make_shared<const lm::fitted_model_data>(std::move(old_data)));
  for (const lm::residual_kind kind : {quantile, response, pearson})
    CHECK(refusal(old_fit, kind) == code::not_applicable);
  CHECK(same_table(old_fit.component_probability_table(), f.component_probability_table()));

  const lm::fitted_model old_back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(old_fit));
  for (const lm::residual_kind kind : {quantile, response, pearson})
    CHECK(refusal(old_back, kind) == code::not_applicable);
  CHECK(same_table(old_back.component_probability_table(), f.component_probability_table()));
}
