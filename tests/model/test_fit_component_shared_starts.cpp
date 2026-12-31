// The starts of components whose equations share a constant: `mu[1]` = base beside `mu[2]` = base + constant.
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

// Counts around exp(0.3 + 0.5 x) or exp(2 + 0.5 x), in groups of six rows with one component or in runs along the time.
enum class memory { none, group, chain };
lm::data_table counts(memory kind, double slope) {
  et::rng r(71);
  numbers y, x, time;
  std::vector<int> g;
  labels names;
  int state = 0;
  for (int i = 0; i < 480; ++i) {
    if (i % 6 == 0) names.push_back("g" + std::to_string(i / 6));
    if (kind == memory::none || (kind == memory::group && i % 6 == 0)) state = r.unif() < 0.4 ? 0 : 1;
    if (kind == memory::chain && r.unif() < 0.2) state = 1 - state;
    x.push_back(2.0 * r.unif() - 1.0), time.push_back(i), g.push_back(i / 6);
    y.push_back(poisson(r, std::exp((state == 0 ? 0.3 : 2.0) + slope * x.back())));
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("x", std::move(x));
  t.add_column("time", std::move(time));
  t.add_factor("g", std::move(g), std::move(names));
  return t;
}

lm::model_description of_law(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  return m;
}

// What every component adds to its constant.
enum class slope_kind { none, value, shared_name };

lm::model_description model(const lm::distrib_description& law, bool difference, slope_kind slope) {
  lm::model_description m = of_law(law);
  lm::term_sum one = lm::intercept_term(), two = lm::intercept_term();
  if (difference) {
    const auto base = m.value("base", lm::intercept_term());
    one = base, two = base + lm::intercept_term();
  }
  if (slope == slope_kind::value) {
    const auto common = m.value("common", lm::linear_term("x"));
    one = one + common, two = two + common;
  } else if (slope == slope_kind::shared_name) {
    one = one + lm::linear_term("x").share("x", "b"), two = two + lm::linear_term("x").share("x", "b");
  }
  m.parameter("mu").component(1) = one;
  m.parameter("mu").component(2) = two;
  return m;
}

// The start of a component is the mean of its share.
numbers starts(const lm::model_description& m, const lm::data_table& t) {
  const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  lm::distrib_compiled_form form;
  form.component_start = [](const lm::distrib_description&, const numbers& y, const numbers&) {
    return numbers{std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(y.size())};
  };
  const auto all = lm::detail_fit::component_start_values(t, low, form, {});
  REQUIRE(all.size() == 1);
  // by equation, in the order of the test: the components have one constant each, or a named value has it
  numbers out;
  for (const char* equation : {"base", "mu[1]", "mu[2]", "mu[3]"})
    for (std::size_t j = 0; j < low.coordinates.size(); ++j)
      if (low.coordinates[j].equation == equation && low.coordinates[j].label == "intercept") out.push_back(all[0][j]);
  return out;
}

void check_same_optimum(const lm::distrib_description& law, const lm::data_table& t, slope_kind slope) {
  const lm::fitted_model f = lm::fit(model(law, true, slope), t);
  const lm::fitted_model g = lm::fit(model(law, false, slope), t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-9);
  check_close("base", coefficient(f, "base", "intercept"), coefficient(g, "mu[1]", "intercept"), 1e-5);
  check_close("difference", coefficient(f, "mu[2]", "intercept"),
              coefficient(g, "mu[2]", "intercept") - coefficient(g, "mu[1]", "intercept"), 1e-5);
}

}  // namespace

TEST_CASE("component starts: a value and a difference add up to the starts of the shares") {
  const lm::data_table t = counts(memory::none, 0.0);
  const auto law = lm::named_distrib("poisson").mixture(2);
  const numbers own = starts(model(law, false, slope_kind::none), t);
  REQUIRE(own.size() == 2);
  CHECK(own[0] < own[1] - 1.0);
  const numbers joint = starts(model(law, true, slope_kind::none), t);
  REQUIRE(joint.size() == 2);
  check_close("base", joint[0], own[0], 1e-14);
  check_close("base + difference", joint[0] + joint[1], own[1], 1e-14);

  // a held base leaves the difference to the second share alone
  lm::model_description held = of_law(law);
  const auto base = held.value("base", lm::intercept_term().hold(0.25));
  held.parameter("mu").component(1) = base;
  held.parameter("mu").component(2) = base + lm::intercept_term();
  check_close("difference from a held base", starts(held, t).back(), own[1] - 0.25, 1e-14);
}

TEST_CASE("component starts: three components, with every constant determined and with one relation too many") {
  const lm::data_table t = counts(memory::none, 0.0);
  const auto law = lm::named_distrib("poisson").mixture(3);
  lm::model_description free = of_law(law);
  free.parameter("mu").per_component() = lm::intercept_term();
  const numbers own = starts(free, t);
  REQUIRE(own.size() == 3);

  lm::model_description differences = of_law(law);
  const auto base = differences.value("base", lm::intercept_term());
  differences.parameter("mu").component(1) = base;
  differences.parameter("mu").component(2) = base + lm::intercept_term();
  differences.parameter("mu").component(3) = base + lm::intercept_term();
  const numbers d = starts(differences, t);
  REQUIRE(d.size() == 3);
  check_close("base", d[0], own[0], 1e-14);
  check_close("second", d[0] + d[1], own[1], 1e-14);
  check_close("third", d[0] + d[2], own[2], 1e-14);

  // the first two components have one mean: least squares gives it the mean of their starts, and the third is exact
  lm::model_description two = of_law(law);
  const auto low = two.value("base", lm::intercept_term());
  two.parameter("mu").component(1) = low;
  two.parameter("mu").component(2) = low;
  two.parameter("mu").component(3) = low + lm::intercept_term();
  const numbers e = starts(two, t);
  REQUIRE(e.size() == 2);
  check_close("shared by two", e[0], 0.5 * (own[0] + own[1]), 1e-14);
  check_close("third beside them", e[0] + e[1], own[2], 1e-14);
}

TEST_CASE("component starts: one constant per parameter keeps the start of its share, to the last bit") {
  const lm::data_table t = counts(memory::none, 0.0);
  const auto law = lm::named_distrib("poisson").mixture(2);
  const lm::model_description m = model(law, false, slope_kind::none);
  numbers y = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse)).spec.y;
  std::ranges::sort(y);
  const auto half = static_cast<std::ptrdiff_t>(y.size() / 2);
  const auto log_mean = [](auto a, auto b) { return std::log(std::accumulate(a, b, 0.0) / static_cast<double>(b - a)); };
  const numbers own = starts(m, t);
  REQUIRE(own.size() == 2);
  CHECK(own[0] == log_mean(y.begin(), y.begin() + half));
  CHECK(own[1] == log_mean(y.begin() + half, y.end()));
}

TEST_CASE("fit: a mixture written as a value and a difference reaches the optimum of two free constants") {
  const auto law = lm::named_distrib("poisson").mixture(2);
  check_same_optimum(law, counts(memory::none, 0.0), slope_kind::none);
  check_same_optimum(law, counts(memory::none, 0.5), slope_kind::value);
  check_same_optimum(law, counts(memory::none, 0.5), slope_kind::shared_name);
}

TEST_CASE("fit: latent classes and hidden states written as a value and a difference") {
  check_same_optimum(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}), counts(memory::group, 0.0), slope_kind::none);
  check_same_optimum(lm::named_distrib("poisson").hidden_states(2, {.order = "time"}), counts(memory::chain, 0.0),
                     slope_kind::none);
}
