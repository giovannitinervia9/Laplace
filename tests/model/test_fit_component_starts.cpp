// fit() on laws with components: automatic starts from the data, restarts, canonical ordering and reorder_components().
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::start_value start(const std::string& equation, double value) { return {equation, "intercept", "intercept", value}; }

lm::data_table mixture_data() {
  et::rng r(51);
  numbers y;
  for (int i = 0; i < 400; ++i) y.push_back(poisson(r, r.unif() < 0.4 ? 1.5 : 8.0));
  lm::data_table t;
  t.add_column("count", std::move(y));
  return t;
}

lm::data_table latent_class_data() {
  et::rng r(52);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 40; ++k) {
    names.push_back("g" + std::to_string(k));
    const double mean = r.unif() < 0.5 ? 2.0 : 5.0;
    for (int i = 0; i < 6; ++i) y.push_back(poisson(r, mean)), g.push_back(k);
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_factor("g", std::move(g), std::move(names));
  return t;
}

lm::data_table hidden_state_data() {
  et::rng r(53);
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 500; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.3)) state = 1 - state;
    y.push_back(poisson(r, state == 0 ? 1.0 : 7.0)), time.push_back(i);
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("time", std::move(time));
  return t;
}

std::size_t place_of(const lm::lowered_model& low, const std::string& equation) {
  const auto at = std::ranges::find(low.coordinates, equation, &lm::lowered_coordinate::equation);
  REQUIRE(at != low.coordinates.end());
  return static_cast<std::size_t>(at - low.coordinates.begin());
}

numbers softmax(const numbers& a) {
  const double peak = *std::ranges::max_element(a);
  numbers p(a.size(), 0.0);
  double total = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) p[i] = std::exp(a[i] - peak), total += p[i];
  for (double& v : p) v /= total;
  return p;
}

void check_auto_against_user(const lm::model_description& m, const lm::data_table& t, double a, double b) {
  const lm::fitted_model f = lm::fit(m, t);
  const lm::fitted_model g = lm::fit(m, t, {.starts = {start("mu[1]", a), start("mu[2]", b)}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.plan().options.restarts == 5);
  CHECK(f.certificate().starts_tried <= 5);
  CHECK(g.certificate().starts_tried == 1);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-9);
  check_close("mu[1]", constant(f, "mu[1]"), constant(g, "mu[1]"), 1e-5);
  check_close("mu[2]", constant(f, "mu[2]"), constant(g, "mu[2]"), 1e-5);
  CHECK(constant(f, "mu[1]") < constant(f, "mu[2]"));
}

}  // namespace

TEST_CASE("fit: automatic starts on mixture, latent classes and hidden states") {
  check_auto_against_user(two_means(lm::named_distrib("poisson").mixture(2)), mixture_data(), 0.0, 2.0);
  check_auto_against_user(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), latent_class_data(), 0.5,
                          1.8);
  check_auto_against_user(two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"})), hidden_state_data(),
                          0.0, 2.0);
}

TEST_CASE("fit: restarts on a mixture are reproducible and no worse than one start") {
  const lm::data_table t = mixture_data();
  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  const lm::fitted_model one = lm::fit(m, t, {.restarts = 1});
  const lm::fitted_model r1 = lm::fit(m, t, {.restarts = 3});
  const lm::fitted_model r2 = lm::fit(m, t, {.restarts = 3});
  CHECK(r1.certificate().state == lm::certificate_state::converged);
  CHECK(r1.certificate().starts_tried >= 1);
  CHECK(r1.certificate().starts_tried <= 3);
  CHECK(r1.criterion().value <= one.criterion().value + 1e-9 * std::fmax(1.0, std::fabs(one.criterion().value)));
  check_close("repeated restarts criterion", r1.criterion().value, r2.criterion().value, 1e-12);
}

TEST_CASE("fit: two starts of a mixture are not a second start after a failure") {
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), mixture_data(),
              {.method = lm::fit_method::marginal_laplace, .restarts = 2});
  REQUIRE(f.certificate().criterion_search.has_value());
  REQUIRE(f.certificate().starts_tried == 2);
  for (const lm::certificate_event& e : f.certificate().events) CHECK(e.name != "second_start");
}

TEST_CASE("fit: automatic starts on a mixture with an offset") {
  et::rng r(54);
  numbers y, log_exposure;
  for (int i = 0; i < 400; ++i) {
    const double exposure = 0.5 + 1.5 * r.unif();
    log_exposure.push_back(std::log(exposure));
    y.push_back(poisson(r, exposure * (r.unif() < 0.4 ? 1.5 : 8.0)));
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("log_exposure", std::move(log_exposure));
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term() + lm::offset_term("log_exposure");
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(coefficient(f, "mu[1]", "intercept") < coefficient(f, "mu[2]", "intercept"));
}

TEST_CASE("fit: user starts keep the order of the components") {
  const lm::data_table t = mixture_data();
  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  const lm::fitted_model f = lm::fit(m, t);
  const lm::fitted_model rev = lm::fit(m, t, {.starts = {start("mu[1]", 2.0), start("mu[2]", 0.0)}});
  CAPTURE(rev.certificate().reason);
  CHECK(rev.certificate().state == lm::certificate_state::converged);
  CHECK(constant(rev, "mu[1]") > constant(rev, "mu[2]"));
  check_close("criterion with reversed user starts", rev.criterion().value, f.criterion().value, 1e-9);
}

TEST_CASE("fit: a start for the weight of a component") {
  const auto check = [](const lm::distrib_description& law, const lm::data_table& t) {
    const lm::model_description m = two_means(law);
    const lm::fitted_model f = lm::fit(m, t);
    const lm::fitted_model g =
        lm::fit(m, t, {.starts = {start("mu[1]", 0.4), start("mu[2]", 1.9), start("component_weight[1]", -0.4)}});
    CHECK(g.certificate().state == lm::certificate_state::converged);
    check_close("criterion", g.criterion().value, f.criterion().value, 1e-9);
    check_close("weight", coefficient(g, "component_weight[1]", "intercept"),
                coefficient(f, "component_weight[1]", "intercept"), 1e-4);
  };
  check(lm::named_distrib("poisson").mixture(2), mixture_data());
  check(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}), latent_class_data());
}

TEST_CASE("fit: the components are numbered by their mean over all the rows, not by the start") {
  // the levels of the class that grows with x are seen where x is small, and start as the component of the low counts
  et::rng r(56);
  numbers y, x;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 40; ++k) {
    names.push_back("g" + std::to_string(k));
    const bool grows = k % 2 == 0;
    for (int i = 0; i < 10; ++i) {
      x.push_back((grows ? 0.8 : 2.0) * r.unif()), g.push_back(k);
      y.push_back(poisson(r, grows ? std::exp(-1.0 + 2.5 * x.back()) : 4.0));
    }
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("x", std::move(x));
  t.add_factor("g", std::move(g), std::move(names));
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t, {.restarts = 1});
  const lm::fitted_model low_first = lm::fit(m, t, {.starts = {start("mu[1]", 0.0), start("mu[2]", 1.4)}});
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().starts_tried == 1);
  check_close("criterion", f.criterion().value, low_first.criterion().value, 1e-9);
  check_close("slope", coefficient(f, "mu[2]", "x"), coefficient(low_first, "mu[1]", "x"), 1e-5);
  check_close("weight", coefficient(f, "component_weight[1]", "intercept"),
              -coefficient(low_first, "component_weight[1]", "intercept"), 1e-5);
  CHECK(std::fabs(coefficient(f, "mu[2]", "x") - 2.5) < 0.6);
}

TEST_CASE("fit: component start refusals") {
  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  lm::data_table flat;
  flat.add_column("count", numbers(20, 3.0));
  CHECK(error_of([&] { lm::fit(m, flat); }).code() == code::missing_statement);

  lm::data_table tiny;
  tiny.add_column("count", numbers{1.0, 2.0, 8.0});
  CHECK(error_of([&] { lm::fit(m, tiny); }).code() == code::missing_statement);
}

TEST_CASE("fit: reorder_components permutes weights, moves and component parameters") {
  lm::data_table t;
  numbers y(30), time(30);
  for (int i = 0; i < 30; ++i) y[static_cast<std::size_t>(i)] = static_cast<double>(i % 5 + 1), time[static_cast<std::size_t>(i)] = i;
  t.add_column("count", std::move(y));
  t.add_column("time", std::move(time));
  const std::vector<int> order{3, 1, 2}, inverse{2, 3, 1};

  {
    const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(3));
    const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
    const lm::lowered_penalties pen = lm::lower_penalties(m, t, low);
    numbers x(low.coordinates.size());
    for (std::size_t j = 0; j < x.size(); ++j) x[j] = 0.1 * static_cast<double>(j + 1);

    const auto permuted = lm::detail_fit::reorder_components(low, pen, x, order);
    REQUIRE(permuted.has_value());
    const numbers p_old = softmax({x[place_of(low, "component_weight[1]")], x[place_of(low, "component_weight[2]")], 0.0});
    const numbers p_new =
        softmax({(*permuted)[place_of(low, "component_weight[1]")], (*permuted)[place_of(low, "component_weight[2]")], 0.0});
    for (int k = 1; k <= 3; ++k) {
      check_close("weight " + std::to_string(k), p_new[static_cast<std::size_t>(k - 1)],
                  p_old[static_cast<std::size_t>(order[static_cast<std::size_t>(k - 1)] - 1)], 1e-14);
      check_close("mu " + std::to_string(k), (*permuted)[place_of(low, "mu[" + std::to_string(k) + "]")],
                  x[place_of(low, "mu[" + std::to_string(order[static_cast<std::size_t>(k - 1)]) + "]")], 1e-14);
    }
    const auto back = lm::detail_fit::reorder_components(low, pen, *permuted, inverse);
    REQUIRE(back.has_value());
    for (std::size_t j = 0; j < x.size(); ++j) check_close("mixture inverse " + std::to_string(j), (*back)[j], x[j], 1e-14);
  }

  {
    const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(3, {.order = "time"}));
    const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
    const lm::lowered_penalties pen = lm::lower_penalties(m, t, low);
    numbers x(low.coordinates.size());
    for (std::size_t j = 0; j < x.size(); ++j) x[j] = 0.1 * static_cast<double>(j + 1);

    const auto permuted = lm::detail_fit::reorder_components(low, pen, x, order);
    REQUIRE(permuted.has_value());
    const auto row_probs = [&](const numbers& v, int a) {
      numbers log_r(3, 0.0);
      for (int b = 1; b <= 3; ++b) {
        if (b == a) continue;
        const std::size_t j = place_of(low, "transition[" + std::to_string(a) + ", " + std::to_string(b) + "]");
        log_r[static_cast<std::size_t>(b - 1)] = low.coordinates[j].negated ? -v[j] : v[j];
      }
      return softmax(log_r);
    };
    for (int a = 1; a <= 3; ++a) {
      const numbers old_row = row_probs(x, order[static_cast<std::size_t>(a - 1)]);
      const numbers new_row = row_probs(*permuted, a);
      for (int b = 1; b <= 3; ++b)
        check_close("move " + std::to_string(a) + "->" + std::to_string(b), new_row[static_cast<std::size_t>(b - 1)],
                    old_row[static_cast<std::size_t>(order[static_cast<std::size_t>(b - 1)] - 1)], 1e-14);
      check_close("chain mu " + std::to_string(a), (*permuted)[place_of(low, "mu[" + std::to_string(a) + "]")],
                  x[place_of(low, "mu[" + std::to_string(order[static_cast<std::size_t>(a - 1)]) + "]")], 1e-14);
    }
    const auto back = lm::detail_fit::reorder_components(low, pen, *permuted, inverse);
    REQUIRE(back.has_value());
    for (std::size_t j = 0; j < x.size(); ++j) check_close("chain inverse " + std::to_string(j), (*back)[j], x[j], 1e-14);

    lm::model_description asymmetric = m;
    asymmetric.parameter("mu").component(1) = lm::intercept_term() + lm::linear_term("time");
    const lm::lowered_model low_asym = lm::lower_plain_model(asymmetric, t, lm::validate(asymmetric, t, lm::missing_rule::refuse));
    const lm::lowered_penalties pen_asym = lm::lower_penalties(asymmetric, t, low_asym);
    numbers x_asym(low_asym.coordinates.size(), 0.1);
    CHECK_FALSE(lm::detail_fit::reorder_components(low_asym, pen_asym, x_asym, order).has_value());
  }
}

TEST_CASE("fit: a stop in the second start keeps the first and starts no other search") {
  const lm::data_table t = mixture_data();
  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  const lm::fitted_model one = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood});
  int searches = 0;
  bool stopped = false;
  int calls_after = 0;
  const lm::fitted_model f = lm::fit(
      m, t, {.method = lm::fit_method::penalized_likelihood, .restarts = 3}, [&](const lm::fit_progress& p) {
        if (stopped) ++calls_after;
        if (p.phase == lm::fit_phase::coefficient_search && p.iteration == 1) ++searches;
        if (searches < 2) return lm::fit_request::proceed;
        stopped = true;
        return lm::fit_request::stop;
      });
  CAPTURE(f.certificate().reason);
  REQUIRE(stopped);
  CHECK(calls_after == 0);
  CHECK(f.certificate().stopped_by_request);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(f.certificate().starts_tried == 2);
  CHECK(f.certificate().coefficient_search.status == "stopped_by_request");
  check_close("criterion of the first start", f.criterion().value, one.criterion().value, 1e-9);
}
