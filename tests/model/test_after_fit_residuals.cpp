// residual_table(): against the formulas of each law in the parameters that the fit gives.
#include "after_fit_common.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/normal.hpp>

using namespace after_fit_test;

namespace {

using enum lm::residual_kind;
using laplace::math::Phi;

struct line_data {
  numbers x, y;
  lm::data_table table;
  template <class Draw>
  explicit line_data(Draw draw, int n = 60) {
    for (int i = 0; i < n; ++i) x.push_back(static_cast<double>(i % 12) / 12.0), y.push_back(draw(i, x.back()));
    table.add_column("y", y), table.add_column("x", x);
  }
};

lm::model_description line_model(lm::response_description y, lm::distrib_description law) {
  lm::model_description m;
  m.response(std::move(y), std::move(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  return m;
}

code refusal(const lm::fitted_model& f, lm::residual_kind kind) {
  try {
    f.residual_table(kind);
  } catch (const lm::model_error& e) {
    return e.code();
  }
  return code::internal_error;
}

// the uniform number of a row of the data
double uniform(std::uint64_t seed, std::size_t row) {
  laplace::distrib::counter_uniform_source source{seed, row};
  return laplace::distrib::open_unit_uniform(source);
}

}  // namespace

TEST_CASE("residuals: the three kinds of a Gaussian, 40 standard deviations away on both sides") {
  et::rng r(3);
  for (const double far : {1e5, -1e5}) {
    line_data d([&](int i, double x) { return i == 700 ? far : 2.0 + x + r.norm(); }, 2000);
    const lm::fitted_model f = lm::fit(line_model(lm::column_response("y"), lm::named_distrib("gaussian1")), d.table);
    const lm::result_table q = f.residual_table(), y = f.residual_table(response), p = f.residual_table(pearson);
    REQUIRE(q.row_count() == 2000);
    const numbers &mu = f.row_table().numbers("mu"), &sigma = f.row_table().numbers("sigma");
    double worst = 0.0, largest = 0.0;
    for (std::size_t i = 0; i < 2000; ++i) {
      const double z = (d.y[i] - mu[i]) / sigma[i];
      worst = std::fmax(worst, std::fabs(q.numbers("residual")[i] - z) / std::fmax(1.0, std::fabs(z)));
      worst = std::fmax(worst, std::fabs(p.numbers("residual")[i] - z) / std::fmax(1.0, std::fabs(z)));
      worst = std::fmax(worst, std::fabs(y.numbers("residual")[i] - (d.y[i] - mu[i])) / std::fmax(1.0, std::fabs(d.y[i])));
      largest = std::fmax(largest, std::fabs(z));
      CHECK(q.numbers("probability_below")[i] == q.numbers("probability_at_most")[i]);
    }
    CHECK(largest > 40.0);
    CHECK(std::signbit(q.numbers("residual")[700]) == std::signbit(far));
    CHECK(worst < 1e-14);
  }
}

TEST_CASE("residuals: a count lies between two probabilities, at the uniform number of its row") {
  et::rng r(5);
  line_data d([&](int, double x) { return std::floor(1.0 + 3.0 * x + 3.0 * r.unif()); });
  numbers y = d.y;
  y[9] = std::nan("");
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", d.x);
  const lm::fitted_model f = lm::fit(line_model(lm::column_response("y"), lm::named_distrib("poisson")), t,
                                     {.missing = lm::missing_rule::drop_rows});
  const lm::result_table one = f.residual_table(), other = f.residual_table(quantile, 8), p = f.residual_table(pearson);
  CHECK(one.numbers("residual")[0] == f.residual_table(quantile, 1).numbers("residual")[0]);
  CHECK(one.numbers("residual")[0] != other.numbers("residual")[0]);
  const numbers mu = f.fitted_value_table().numbers("mu");
  for (const auto& [table, seed] : {std::pair{&one, 1}, std::pair{&other, 8}})
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double z = table->numbers("residual")[i];
      if (i == 9) {
        CHECK((std::isnan(z) && std::isnan(p.numbers("residual")[i])));
        continue;
      }
      double below = 0.0, term = std::exp(-mu[i]);
      for (double k = 0.0; k < y[i]; ++k) below += term, term *= mu[i] / (k + 1.0);
      const double v = uniform(static_cast<std::uint64_t>(seed), i);
      check_close("below", table->numbers("probability_below")[i], below, 1e-13);
      check_close("at most", table->numbers("probability_at_most")[i], below + term, 1e-13);
      check_close("residual", Phi(z), below + v * term, 1e-13);
      check_close("pearson", p.numbers("residual")[i], (y[i] - mu[i]) / std::sqrt(mu[i]), 1e-13);
    }
}

TEST_CASE("residuals: censored rows and the window of a row") {
  et::rng r(7);
  line_data d([&](int, double x) { return 2.0 + x + r.norm(); });
  numbers event, entry, upper = d.y, lower = d.y;
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    event.push_back(i % 5 == 0 ? 0.0 : 1.0);
    entry.push_back(d.y[i] - 0.5 - r.unif());
    if (i % 4 == 0) upper[i] = d.y[i] + 0.8;
  }
  d.table.add_column("event", event), d.table.add_column("entry", entry);
  d.table.add_column("lower", lower), d.table.add_column("upper", upper);
  const lm::distrib_description law = lm::named_distrib("gaussian1");

  const auto check = [&](const lm::fitted_model& f, const auto& ends, const auto& censored) {
    const lm::result_table q = f.residual_table(), p = f.residual_table(response);
    const numbers &mu = f.row_table().numbers("mu"), &sigma = f.row_table().numbers("sigma");
    for (std::size_t i = 0; i < d.y.size(); ++i) {
      const auto [a, b] = ends(i, mu[i], sigma[i]);
      check_close("below", q.numbers("probability_below")[i], a, 1e-12);
      check_close("at most", q.numbers("probability_at_most")[i], b, 1e-12);
      check_close("residual", Phi(q.numbers("residual")[i]), a + uniform(1, i) * (b - a), 1e-12);
      CHECK(std::isnan(p.numbers("residual")[i]) == censored(i));
    }
  };
  check(
      lm::fit(line_model(lm::right_censored_response("y", "event"), law), d.table),
      [&](std::size_t i, double mu, double sigma) {
        const double a = Phi((d.y[i] - mu) / sigma);
        return std::pair{a, event[i] == 1.0 ? a : 1.0};
      },
      [&](std::size_t i) { return event[i] == 0.0; });
  check(
      lm::fit(line_model(lm::left_censored_response("y", "event"), law), d.table),
      [&](std::size_t i, double mu, double sigma) {
        const double b = Phi((d.y[i] - mu) / sigma);
        return std::pair{event[i] == 1.0 ? b : 0.0, b};
      },
      [&](std::size_t i) { return event[i] == 0.0; });
  check(
      lm::fit(line_model(lm::interval_response("lower", "upper"), law), d.table),
      [&](std::size_t i, double mu, double sigma) {
        return std::pair{Phi((lower[i] - mu) / sigma), Phi((upper[i] - mu) / sigma)};
      },
      [&](std::size_t i) { return upper[i] != lower[i]; });
  const lm::fitted_model f = lm::fit(line_model(lm::column_response("y").entry("entry"), law), d.table);
  check(
      f,
      [&](std::size_t i, double mu, double sigma) {
        const double a = Phi((entry[i] - mu) / sigma), u = (Phi((d.y[i] - mu) / sigma) - a) / (1.0 - a);
        return std::pair{u, u};
      },
      [](std::size_t) { return false; });
  // the mean of a row that is seen only above its entry
  const double mu = f.row_table().numbers("mu")[3], sigma = f.row_table().numbers("sigma")[3], a = (entry[3] - mu) / sigma;
  const double mean = mu + sigma * std::exp(-0.5 * a * a) / std::sqrt(2.0 * std::acos(-1.0)) / Phi(-a);
  check_close("response", f.residual_table(response).numbers("residual")[3], d.y[3] - mean, 1e-9);
}

TEST_CASE("residuals: a transformed response, a vector, latent classes, a fit that was stopped") {
  et::rng r(11);
  line_data d([&](int, double x) { return std::exp(0.4 + 0.3 * x + 0.2 * r.norm()); });
  const lm::fitted_model f = lm::fit(line_model(lm::box_cox_response("y"), lm::named_distrib("gaussian1")), d.table);
  double power = 0.0;
  for (std::size_t i = 0; i < f.constant_parameter_table().row_count(); ++i)
    if (f.constant_parameter_table().text("parameter")[i] == "exponent") power = f.constant_parameter_table().numbers("estimate")[i];
  REQUIRE(power != 0.0);
  const double z = (std::expm1(power * std::log(d.y[5])) / power - f.row_table().numbers("mu")[5]) / f.row_table().numbers("sigma")[5];
  check_close("Box-Cox", f.residual_table().numbers("residual")[5], z, 1e-11);
  CHECK(refusal(f, response) == code::not_applicable);
  CHECK(refusal(f, pearson) == code::not_applicable);

  numbers y2;
  for (const double y : d.y) y2.push_back(1.0 - 0.5 * y + 0.3 * r.norm());
  d.table.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y", "y2"}), lm::mvgaussian_distrib());
  const lm::fitted_model g = lm::fit(m, d.table);
  CHECK(refusal(g, quantile) == code::not_applicable);
  check_close("vector", g.residual_table(pearson).numbers("residual(y2)")[4],
              (y2[4] - g.row_table().numbers("y2.mu")[4]) / g.fitted_value_table().numbers("sd[y2]")[4], 1e-12);

  const lm::fitted_model stopped =
      lm::fit(line_model(lm::column_response("y"), lm::named_distrib("gaussian1")), d.table, {},
              [](const lm::fit_progress&) { return lm::fit_request::stop; });
  CHECK(stopped.certificate().stopped_by_request);
  check_close("stopped", stopped.residual_table().numbers("residual")[2], stopped.residual_table(pearson).numbers("residual")[2],
              1e-12);

  numbers count;
  std::vector<int> level;
  for (int i = 0; i < 60; ++i) level.push_back(i / 5), count.push_back(std::floor((i / 5 % 2 ? 9.0 : 2.0) + 3.0 * r.unif()));
  lm::data_table t;
  t.add_column("y", count), t.add_factor("g", level, {"a", "b", "c", "d", "e", "f", "h", "i", "j", "k", "l", "m"});
  lm::model_description classes;
  classes.response("y", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  classes.parameter("mu").per_component() = lm::intercept_term();
  CHECK(refusal(lm::fit(classes, t, {.starts = {{"mu[1]", "intercept", "intercept", 1.0}, {"mu[2]", "intercept", "intercept", 2.3}}}), quantile) == code::not_applicable);
}
