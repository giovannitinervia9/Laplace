// fit() with a factor as the response of a multinomial, against the same data given as counts of one trial.
#include "fit_common.hpp"

#include <laplace/distrib/multinomial.hpp>
#include <laplace/model/register_law.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

#ifdef LAPLACE_TEST_ENTER_MULTINOMIAL
[[maybe_unused]] const bool entered =
    lm::enter_law_form<laplace::distrib::multinomial_distrib, laplace::engine::distrib_list>("multinomial");
#endif

const std::vector<std::string> modes{"car", "bus", "train"};

// the choice of each of 90 people, as a factor `mode` and as one column of zeros and ones for each category
lm::data_table choices() {
  constexpr int n = 90;
  std::vector<int> mode;
  numbers car, bus, train, trials, x;
  mode.reserve(n);
  car.reserve(n);
  bus.reserve(n);
  train.reserve(n);
  trials.reserve(n);
  x.reserve(n);
  for (int i = 0; i < n; ++i) {
    int c = (i % 10 < 4) ? 0 : (i % 10 < 7) ? 1 : 2;
    if (i % 7 == 0) c = (c + 1) % 3;
    mode.push_back(c);
    car.push_back(c == 0 ? 1.0 : 0.0);
    bus.push_back(c == 1 ? 1.0 : 0.0);
    train.push_back(c == 2 ? 1.0 : 0.0);
    trials.push_back(1.0);
    x.push_back(std::sin(1.7 * i));
  }
  lm::data_table table;
  table.add_factor("mode", std::move(mode), modes);
  table.add_column("car", std::move(car));
  table.add_column("bus", std::move(bus));
  table.add_column("train", std::move(train));
  table.add_column("trials", std::move(trials));
  table.add_column("x", std::move(x));
  return table;
}

lm::model_description choice_model(bool as_factor, bool with_x, const std::string& reference) {
  lm::model_description m;
  const lm::distrib_description law = lm::multinomial_distrib({.reference = reference});
  if (as_factor)
    m.response("mode", law);
  else
    m.response(lm::column_response({"car", "bus", "train"}).field("size", "trials"), law);
  const std::string ref = reference.empty() ? "train" : reference;
  for (const std::string& name : modes) {
    if (name == ref) continue;
    if (with_x)
      m.parameter("mu[" + name + "]") = lm::intercept_term() + lm::linear_term("x");
    else
      m.parameter("mu[" + name + "]") = lm::intercept_term();
  }
  return m;
}

double log_likelihood(const lm::fitted_model& f) {
  return f.information_criterion_table().numbers("log_likelihood").front();
}

const lm::fit_options tight{.inner_tolerance = 1e-12};

}  // namespace

TEST_CASE("fit: a factor as response gives the fit of its counts of one trial") {
  const lm::data_table table = choices();
  for (const std::string& reference : {std::string(""), std::string("car")}) {
    CAPTURE(reference);
    const lm::fitted_model by_factor = lm::fit(choice_model(true, true, reference), table, tight);
    const lm::fitted_model by_counts = lm::fit(choice_model(false, true, reference), table, tight);
    CAPTURE(by_factor.certificate().reason);
    CAPTURE(by_counts.certificate().reason);
    CHECK(by_factor.certificate().state == lm::certificate_state::converged);
    CHECK(by_counts.certificate().state == lm::certificate_state::converged);

    const auto& tf = by_factor.coefficient_table();
    const auto& tc = by_counts.coefficient_table();
    CHECK(tf.text("equation") == tc.text("equation"));
    CHECK(tf.text("label") == tc.text("label"));
    REQUIRE(tf.row_count() == 4);
    REQUIRE(tc.row_count() == 4);
    for (std::size_t i = 0; i < tf.row_count(); ++i) {
      const std::string tag = tf.text("equation")[i] + "/" + tf.text("label")[i];
      check_close(tag + " estimate", tf.numbers("estimate")[i], tc.numbers("estimate")[i], 1e-12);
      check_close(tag + " se", tf.numbers("standard_error")[i], tc.numbers("standard_error")[i], 1e-12);
    }
    check_close("log-likelihood", log_likelihood(by_factor), log_likelihood(by_counts), 1e-12);
  }
}

TEST_CASE("fit: a constant for each category gives the observed shares") {
  const lm::data_table table = choices();
  const lm::fitted_model f = lm::fit(choice_model(true, false, ""), table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  auto count = [&](const std::string& name) {
    numbers col(90, 0.0);
    table.read_column(name, col);
    double total = 0.0;
    for (const double v : col) total += v;
    return total;
  };
  const double n_car = count("car");
  const double n_bus = count("bus");
  const double n_train = count("train");

  check_close("mu[car] intercept", coefficient(f, "mu[car]", "intercept"), std::log(n_car / n_train), 1e-9);
  check_close("mu[bus] intercept", coefficient(f, "mu[bus]", "intercept"), std::log(n_bus / n_train), 1e-9);

  const lm::result_table fitted = f.fitted_value_table();
  const numbers& p_car = fitted.numbers("mu[car]");
  const numbers& p_bus = fitted.numbers("mu[bus]");
  REQUIRE(p_car.size() == 90);
  REQUIRE(p_bus.size() == 90);
  check_close("mu[car] first", p_car.front(), n_car / 90.0, 1e-9);
  check_close("mu[car] last", p_car.back(), n_car / 90.0, 1e-9);
  check_close("mu[bus] first", p_bus.front(), n_bus / 90.0, 1e-9);
  check_close("mu[bus] last", p_bus.back(), n_bus / 90.0, 1e-9);

  const double expected_ll =
      n_car * std::log(n_car / 90.0) + n_bus * std::log(n_bus / 90.0) + n_train * std::log(n_train / 90.0);
  check_close("log-likelihood", log_likelihood(f), expected_ll, 1e-12);
}

TEST_CASE("fit: the reference changes the coefficients and not the shares") {
  const lm::data_table table = choices();
  const lm::fitted_model f1 = lm::fit(choice_model(true, true, ""), table, tight);
  const lm::fitted_model f2 = lm::fit(choice_model(true, true, "bus"), table, tight);
  CAPTURE(f1.certificate().reason);
  CAPTURE(f2.certificate().reason);
  CHECK(f1.certificate().state == lm::certificate_state::converged);
  CHECK(f2.certificate().state == lm::certificate_state::converged);

  for (const std::string& label : {std::string("intercept"), std::string("x")}) {
    const double b1_car = coefficient(f1, "mu[car]", label);
    const double b1_bus = coefficient(f1, "mu[bus]", label);
    check_close("mu[car] " + label, coefficient(f2, "mu[car]", label), b1_car - b1_bus, 1e-8);
    check_close("mu[train] " + label, coefficient(f2, "mu[train]", label), -b1_bus, 1e-8);
  }
  check_close("log-likelihood", log_likelihood(f2), log_likelihood(f1), 1e-12);
}

TEST_CASE("shares: the mean of a count is its trials times its share, on the rows of the fit and on new ones") {
  lm::data_table more;
  more.add_column("x", numbers{0.3, -0.6});
  lm::data_table with_trials = more;
  with_trials.add_column("trials", numbers{4.0, 1.0});
  // a reference that is not the last category: the engine keeps the response in another order
  for (const bool as_factor : {true, false}) {
    CAPTURE(as_factor);
    const lm::fitted_model f = lm::fit(choice_model(as_factor, true, "car"), choices(), tight);
    const std::vector<lm::predicted_quantity> asked{lm::predicted_category_probabilities(), lm::predicted_mean(),
                                                    lm::predicted_variance()};
    const lm::result_table fitted = f.fitted_value_table(asked);
    const lm::result_table residuals = f.residual_table(lm::residual_kind::response);
    const lm::result_table predicted = f.predict(as_factor ? more : with_trials, {.quantities = asked});
    for (const std::string& name : modes) {
      numbers seen(90);
      choices().read_column(name, seen);
      const auto check = [&](const lm::result_table& p, std::size_t i, double trials) {
        const double share = p.numbers("probability[" + name + "]")[i];
        check_close("mean", p.numbers("mean(" + name + ")")[i], trials * share, 1e-13);
        check_close("variance", p.numbers("variance(" + name + ")")[i], trials * share * (1.0 - share), 1e-13);
      };
      for (std::size_t i = 0; i < 90; ++i) {
        check(fitted, i, 1.0);
        check_close("residual", residuals.numbers("residual(" + name + ")")[i],
                    seen[i] - fitted.numbers("probability[" + name + "]")[i], 1e-12);
      }
      check(predicted, 0, as_factor ? 1.0 : 4.0);
      check(predicted, 1, 1.0);
    }
    if (as_factor) continue;
    try {
      f.predict(more, {.quantities = {lm::predicted_mean()}});
      FAIL("the trials are not known");
    } catch (const lm::model_error& e) {
      CHECK(e.code() == code::missing_statement);
    }
  }
}

TEST_CASE("shares: residuals and draws of counts") {
  constexpr int N = 60, draws = 4000;
  et::rng r(149);
  numbers car, bus, train, trials, x;
  car.reserve(N), bus.reserve(N), train.reserve(N), trials.reserve(N), x.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    const int ni = 3 + i % 4;
    const double e0 = std::exp(0.3 + 0.5 * xi), e1 = std::exp(-0.2 - 0.3 * xi), norm = e0 + e1 + 1.0;
    const double p0 = e0 / norm, p1 = e1 / norm;
    int c0 = 0, c1 = 0, c2 = 0;
    for (int t = 0; t < ni; ++t) {
      const double u = r.unif();
      if (u < p0) ++c0;
      else if (u < p0 + p1) ++c1;
      else ++c2;
    }
    x.push_back(xi);
    trials.push_back(static_cast<double>(ni));
    car.push_back(static_cast<double>(c0));
    bus.push_back(static_cast<double>(c1));
    train.push_back(static_cast<double>(c2));
  }
  lm::data_table table;
  table.add_column("car", car);
  table.add_column("bus", bus);
  table.add_column("train", train);
  table.add_column("trials", trials);
  table.add_column("x", x);

  const lm::fitted_model f = lm::fit(choice_model(false, true, ""), table, tight);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q =
      f.fitted_value_table({lm::predicted_category_probabilities(), lm::predicted_mean(), lm::predicted_variance()});
  const lm::result_table r_resp = f.residual_table(lm::residual_kind::response);
  const lm::result_table r_pear = f.residual_table(lm::residual_kind::pearson);
  const std::vector<std::pair<std::string, const numbers*>> seen{{"car", &car}, {"bus", &bus}, {"train", &train}};

  for (const auto& [name, obs] : seen) {
    for (std::size_t i = 0; i < N; ++i) {
      const double p = q.numbers("probability[" + name + "]")[i], ni = trials[i];
      const double mean = ni * p, var = ni * p * (1.0 - p);
      check_close("mean(" + name + ")", q.numbers("mean(" + name + ")")[i], mean, 1e-12);
      check_close("variance(" + name + ")", q.numbers("variance(" + name + ")")[i], var, 1e-12);
      check_close("response(" + name + ")", r_resp.numbers("residual(" + name + ")")[i], (*obs)[i] - mean, 1e-12);
      check_close("pearson(" + name + ")", r_pear.numbers("residual(" + name + ")")[i],
                  ((*obs)[i] - mean) / std::sqrt(var), 1e-12);
    }
  }

  const auto check_refusal = [](auto&& call, const std::string& word, code expected = code::not_applicable) {
    const lm::model_error e = error_of(std::forward<decltype(call)>(call));
    CAPTURE(std::string(e.what()));
    CHECK(e.code() == expected);
    CHECK(std::string(e.what()).find(word) != std::string::npos);
  };
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_quantile(0.5)}); }, "several numbers");
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_probability_at_most(1.0)}); }, "several numbers");
  check_refusal([&] { (void)f.residual_table(lm::residual_kind::quantile); }, "several numbers");

  const lm::result_table s = f.simulate(table, draws, 59, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == 3 * draws);
  for (const std::size_t row : {0u, 7u}) {
    numbers d0, d1, d2;
    d0.reserve(draws), d1.reserve(draws), d2.reserve(draws);
    for (const auto& c : s.columns()) {
      if (c.name.ends_with("(car)")) d0.push_back(std::get<numbers>(c.values)[row]);
      else if (c.name.ends_with("(bus)")) d1.push_back(std::get<numbers>(c.values)[row]);
      else if (c.name.ends_with("(train)")) d2.push_back(std::get<numbers>(c.values)[row]);
    }
    bool whole_sum = true;
    for (std::size_t d = 0; d < draws; ++d) {
      whole_sum = whole_sum && std::floor(d0[d]) == d0[d] && d0[d] >= 0.0 && std::floor(d1[d]) == d1[d] &&
                  d1[d] >= 0.0 && std::floor(d2[d]) == d2[d] && d2[d] >= 0.0 &&
                  d0[d] + d1[d] + d2[d] == trials[row];
    }
    CHECK(whole_sum);
    for (const auto& [name, drawn] :
         {std::pair{std::string("car"), &d0}, std::pair{std::string("bus"), &d1}, std::pair{std::string("train"), &d2}}) {
      double mean = 0.0;
      for (const double v : *drawn) mean += v;
      mean /= draws;
      const double p = q.numbers("probability[" + name + "]")[row], ni = trials[row];
      CHECK(std::fabs(mean - ni * p) <= 5.0 * std::sqrt(ni * p * (1.0 - p) / draws));
    }
  }

  lm::data_table no_trials;
  no_trials.add_column("x", numbers{0.2, -0.5});
  CHECK(error_of([&] { (void)f.simulate(no_trials, 10, 1, {.effects = lm::simulated_effects::fitted}); }).code() ==
        code::missing_statement);
}
