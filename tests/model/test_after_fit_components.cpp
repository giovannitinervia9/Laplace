// What follows a fit of a law with components: the parameters of each, the weights of a row and of a new group, and the
// probabilities of the states of a hidden chain given the rows before.
#include "after_fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

using namespace after_fit_test;

namespace {

const numbers counts{1, 0, 2, 9, 11, 1, 2, 8, 10, 12, 0, 1, 9, 7, 3, 1};

double poisson(double y, double mu) { return std::exp(y * std::log(mu) - mu - std::lgamma(y + 1.0)); }

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}
lm::fit_options from(std::vector<lm::start_value> starts) {
  starts.push_back({"mu[1]", "intercept", "intercept", 0.2}), starts.push_back({"mu[2]", "intercept", "intercept", 2.2});
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12, .starts = std::move(starts)};
}
const std::vector<lm::predicted_quantity> both{lm::predicted_parameters(), lm::predicted_link_values()};

labels column_names(const lm::result_table& t) {
  labels names;
  for (const auto& c : t.columns()) names.push_back(c.name);
  return names;
}

}  // namespace

TEST_CASE("components: a mixture gives the parameters of each component and the weights") {
  lm::data_table t;
  t.add_column("y", counts);
  const lm::fitted_model f = lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table v = f.fitted_value_table(both);
  CHECK(column_names(v) == labels{"mu[1]", "mu[2]", "component_weight[1]", "link(mu[1])", "link(mu[2])",
                                  "link(component_weight[1])"});
  const double a = v.numbers("mu[1]")[0], b = v.numbers("mu[2]")[0], w = v.numbers("component_weight[1]")[0];
  // at the maximum the mean of the law is that of the data, and the weight the mean probability of the component
  double mean = 0.0, first = 0.0;
  for (const double y : counts) {
    mean += y / 16.0;
    first += w * poisson(y, a) / (w * poisson(y, a) + (1.0 - w) * poisson(y, b)) / 16.0;
  }
  check_close("the mean", w * a + (1.0 - w) * b, mean, 1e-9);
  check_close("the weight", w, first, 1e-9);
  check_close("its log-ratio", v.numbers("link(component_weight[1])")[0], std::log(w / (1.0 - w)), 1e-13);
  CHECK(f.predict(t, {.quantities = both}).columns() == v.columns());
}

TEST_CASE("components: a new group has the probabilities of the classes before any response") {
  std::vector<int> g;
  numbers z;
  for (int i = 0; i < 16; ++i) g.push_back(std::vector<int>{0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 2, 2}[static_cast<std::size_t>(i)]);
  for (const int k : g) z.push_back(numbers{-1.0, 0.5, 0.0, 1.0, 0.7, -0.4}[static_cast<std::size_t>(k)]);
  lm::data_table t;
  t.add_column("y", counts);
  t.add_column("z", z);
  t.add_factor("g", g, {"a", "b", "c", "d", "e", "f"});
  auto m = two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  m.component_weight() = lm::intercept_term() + lm::linear_term("z").hold("z", -0.5);
  const lm::fitted_model f = lm::fit(m, t, from({}));
  const double constant_of_weight = coefficient(f, "component_weight[1]", "intercept");

  // two new groups with different weights, and one of the fit, whose responses do not enter
  lm::data_table more;
  more.add_column("z", numbers{2.0, -2.0, 0.5});
  more.add_factor("g", std::vector<int>{0, 1, 2}, labels{"new", "newer", "b"});
  const auto refused = error_of([&] { (void)f.predict(more); });
  CHECK(refused.code() == code::unknown_label);
  const lm::result_table p = f.predict(more, {.quantities = both, .new_levels = lm::new_level_rule::at_zero});
  for (std::size_t i = 0; i < 3; ++i) {
    const double eta = constant_of_weight - 0.5 * numbers{2.0, -2.0, 0.5}[i];
    check_close("the weight", p.numbers("component_weight[1]")[i], 1.0 / (1.0 + std::exp(-eta)), 1e-14);
    CHECK(p.numbers("mu[1]")[i] == f.fitted_value_table().numbers("mu[1]")[0]);
  }
}

TEST_CASE("components: hidden states have the probabilities of the state given the rows before, and no new rows") {
  numbers time;
  for (int i = 0; i < 16; ++i) time.push_back(i);
  lm::data_table t;
  t.add_column("y", counts);
  t.add_column("time", time);
  const lm::fitted_model f = lm::fit(two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"})), t, from({}));
  const lm::result_table v = f.fitted_value_table();
  CHECK(column_names(v) == labels{"mu[1]", "mu[2]", "state_probability[1]"});
  const double a = v.numbers("mu[1]")[0], b = v.numbers("mu[2]")[0];

  // the moves, from the coordinates of the model, which are minus the coefficients of the description
  numbers move;
  std::vector<std::size_t> at;
  for (const char* equation : {"transition[1, 2]", "transition[2, 1]"})
    for (std::size_t j = 0; j < f.data().x.size(); ++j)
      if (f.data().lowered.coordinates[j].equation == equation) {
        CHECK(f.data().lowered.coordinates[j].negated);
        at.push_back(j), move.push_back(1.0 / (1.0 + std::exp(f.data().x[j])));
      }
  REQUIRE(move.size() == 2);
  double state = 0.5;
  for (std::size_t i = 0; i < 16; ++i) {
    check_close("the probability of state 1", v.numbers("state_probability[1]")[i], state, 1e-12);
    const double one = state * poisson(counts[i], a), two = (1.0 - state) * poisson(counts[i], b);
    state = (one * (1.0 - move[0]) + two * move[1]) / (one + two);
  }
  CHECK(error_of([&] { (void)f.predict(t); }).code() == code::unsupported_combination);

  // a covariance is that of the coefficients of the description: opposite sign between a mean and a move
  const lm::named_covariance c = f.covariance();
  const std::size_t n = c.names.row_count();
  REQUIRE(n == f.data().x.size());
  std::vector<int> all;
  for (std::size_t j = 0; j < n; ++j) all.push_back(static_cast<int>(j));
  numbers coordinates = c.values;
  for (const std::size_t j : at)
    for (std::size_t k = 0; k < n; ++k) coordinates[j * n + k] *= -1.0, coordinates[k * n + j] *= -1.0;
  check_close("curvature times the covariance, less 1", distance_from_inverse(curvature_of(f, all), coordinates, n), 0.0, 1e-10);
}

TEST_CASE("components: the table of a term exists with hidden states, which refuse new rows") {
  numbers time, z;
  for (int i = 0; i < 16; ++i) time.push_back(i), z.push_back(std::sin(1.7 * i));
  lm::data_table t;
  t.add_column("y", counts);
  t.add_column("time", time);
  t.add_column("z", z);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  m.parameter("mu").per_component() = lm::intercept_term() + lm::linear_term("z");
  const lm::fitted_model f = lm::fit(m, t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(error_of([&] { (void)f.predict(t); }).code() == code::unsupported_combination);
  lm::data_table grid;
  grid.add_column("z", numbers{-1.0, 0.0, 2.0});
  for (const char* equation : {"mu[1]", "mu[2]"}) {
    const auto& shown = f.coefficient_table();
    const std::size_t row = row_of(shown, {{"equation", equation}, {"label", "z"}});
    const lm::result_table one = f.term_table(equation, shown.text("term")[row], grid);
    for (std::size_t i = 0; i < 3; ++i) {
      const double at = numbers{-1.0, 0.0, 2.0}[i];
      check_close("the line", one.numbers("estimate")[i], at * shown.numbers("estimate")[row], 1e-14);
      check_close("its standard error", one.numbers("standard_error")[i], std::fabs(at) * shown.numbers("standard_error")[row], 1e-14);
    }
  }
}

// The library fits these laws by maximum likelihood when nothing has to be integrated, and by the marginal criterion with
// effects: the likelihood ratio test compares the two.
TEST_CASE("components: the test of a variance, for a mixture, latent classes and hidden states") {
  constexpr int groups = 40, per_group = 8;
  et::rng r(91);
  numbers y, time;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < groups; ++k) {
    names.push_back("g" + std::to_string(k));
    const double effect = 0.4 * r.norm();
    const bool low = r.unif() < 0.5;
    for (int i = 0; i < per_group; ++i) {
      double count = 0.0, p = r.unif();
      for (const double limit = std::exp(low ? -1.2 : -std::exp(2.1 + effect)); p > limit; p *= r.unif()) count += 1.0;
      g.push_back(k), y.push_back(count), time.push_back(k * per_group + i);
    }
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("time", time), t.add_factor("g", g, names);
  const auto on = [] { return lm::intercept_term().role(lm::on_criterion); };
  const std::pair<std::string, lm::distrib_description> laws[] = {
      {"mixture", lm::named_distrib("poisson").mixture(2)},
      {"latent classes", lm::named_distrib("poisson").latent_classes(2, {.by = "g"})},
      {"hidden states", lm::named_distrib("poisson").hidden_states(2, {.order = "time"})}};
  for (const auto& [name, law] : laws) {
    CAPTURE(name);
    // a chain holds 4 numbers on the criterion, and here one of them is the variance: a mean of the chain is held
    const auto first = [&] { return name == "hidden states" ? lm::intercept_term().hold(-1.6) : on(); };
    lm::model_description free = two_means(law);
    if (name == "hidden states") free.parameter("mu").component(1) = first();
    const lm::fitted_model plain = lm::fit(free, t, {.inner_tolerance = 1e-12});
    CHECK(plain.criterion().kind == lm::criterion_kind::penalized_likelihood);
    lm::model_description m;
    m.response("y", law);
    m.parameter("mu").component(1) = first(), m.parameter("mu").component(2) = on();
    const lm::fitted_model same = lm::fit(m, t, {.inner_tolerance = 1e-12, .starts = lm::start_from(plain)});
    REQUIRE(same.criterion().kind == lm::criterion_kind::laplace_marginal);
    check_close(name + ": the two criteria", plain.criterion().value, same.criterion().value, 1e-11);
    m.parameter("mu").component(2) = on() + lm::random_term("g");
    const lm::fitted_model level = lm::fit(m, t, {.starts = lm::start_from(plain)});
    CAPTURE(level.certificate().reason);
    CHECK(level.criterion().kind == lm::criterion_kind::laplace_marginal);
    const lm::result_table test = lm::likelihood_ratio_test(plain, level);
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%s: statistic %.6g, p-value %.3g\n", name.c_str(), test.numbers("statistic")[0], test.numbers("p_value")[0]);
    check_close(name + ": statistic", test.numbers("statistic")[0],
                2.0 * (level.log_likelihood().value - plain.log_likelihood().value), 1e-12);
    CHECK(test.numbers("statistic")[0] > 0.0);
    CHECK(test.text("estimation")[0] == "ml");
    CHECK(test.text("reference")[0] == "0.5 chi-squared(0) + 0.5 chi-squared(1)");
  }
}
