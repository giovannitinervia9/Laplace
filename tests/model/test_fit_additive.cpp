// fit() on an additive model for the mean and the dispersion of a gamma law: against the engine run by hand on the rows and
// the matrices of the lowering, which the tests of the lowering hold to the ones written by hand.
#include "../../src/model/fitted_model_data.hpp"
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;

TEST_CASE("fit: an additive model gives the numbers of the engine run by hand, and centred constants") {
  et::rng r(16);
  const int n = 300;
  numbers y, x;
  for (int i = 0; i < n; ++i) {
    x.push_back(10.0 * r.unif());
    y.push_back(std::exp(0.5 + std::sin(x.back()) + (0.1 + 0.5 * std::pow(std::sin(0.4 * x.back()), 2)) * r.norm()));
  }
  lm::data_table t;
  t.add_column("accel", y);
  t.add_column("times", x);
  lm::model_description m = model_description_test::additive();
  m.content().parameters.at("phi").equation.terms->terms.at(1).assigned_role = lm::integrated;  // the straight line of the smooth too
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  REQUIRE(low.smooths.size() == 2);
  REQUIRE(low.coordinates.size() == 30);

  // the start of the weights is given to both
  const lm::fit_options o{.starts = {{"mu", low.smooths[0].term, "lambda", 0.5}, {"phi", low.smooths[1].term, "lambda", 2.0}}};
  hand_fit h(low.spec, "gamma1",
             {et::smooth_prior(1, 19, low.smooths[0].penalty[0], 0, 0.0), et::smooth_prior(21, 9, low.smooths[1].penalty[0], 1, 0.0)},
             {std::log(0.5), std::log(2.0)}, {20}, laplace::bijector::scalar_bijector{});  // the engine keeps the logarithm of a weight
  const lm::fitted_model f = lm::fit(m, t, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  for (std::size_t a = 0; a < 2; ++a)
    check_close("log lambda", f.hyper_table().numbers("free_estimate")[a], h.u(a), 1e-9);
  for (std::size_t j = 1; j < 20; ++j)
    check_close("coefficient of the mean", f.coefficient_table().numbers("estimate")[j], h.x(j), 1e-9);

  // the fit keeps what new rows need: the rows of the data, lowered again, are those of the fit
  std::vector<std::int64_t> rows(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<std::int64_t>(i);
  const auto again = lm::lower_new_rows(m, f.data().lowered, t, rows);
  REQUIRE(again.spec.design.size() == low.spec.design.size());
  for (std::size_t q = 0; q < low.spec.design.size(); ++q) {
    CHECK(again.spec.design[q].value == low.spec.design[q].value);
    CHECK(again.spec.design[q].coefficient == low.spec.design[q].coefficient);
  }
  CHECK(f.data().lowered.spec.y.size() == 1);

  // the constant shown makes each curve have mean zero over the rows
  const numbers known = f.coefficient_table(lm::covariance_kind::conditional).numbers("standard_error");
  const auto check_centred = [&](std::size_t constant, std::size_t first, std::size_t columns, bool on_criterion) {
    numbers w(30, 0.0);
    w[constant] = 1.0;
    for (const auto& d : low.spec.design)
      for (std::size_t e = 0; e < d.value.size(); ++e)
        if (d.coefficient[e] >= static_cast<int>(first) && d.coefficient[e] < static_cast<int>(first + columns))
          w[static_cast<std::size_t>(d.coefficient[e])] += d.value[e] / n;
    double estimate = 0.0, variance = 0.0;
    const numbers p = h.criterion.inverse_curvature_times(w);
    for (std::size_t j = 0; j < 30; ++j) estimate += w[j] * h.x(j), variance += w[j] * p[j];
    if (!on_criterion) check_close("its error with u known", known[constant], std::sqrt(variance), 1e-8);
    {  // the variance of u enters, by the inverse of the 3 by 3 Hessian
      const numbers slope = h.criterion.mode_derivative_transpose_times(w);
      double a[3][4];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) a[i][j] = h.report.outer_hessian[static_cast<std::size_t>(3 * j + i)];
        a[i][3] = slope[static_cast<std::size_t>(i)];
      }
      for (int q = 0; q < 3; ++q)
        for (int i = 0; i < 3; ++i) {
          if (i == q) continue;
          const double g = a[i][q] / a[q][q];
          for (int j = 0; j < 4; ++j) a[i][j] -= g * a[q][j];
        }
      for (int i = 0; i < 3; ++i) variance += slope[static_cast<std::size_t>(i)] * a[i][3] / a[i][i];
    }
    check_close("centred constant", f.coefficient_table().numbers("estimate")[constant], estimate, 1e-9);
    check_close("its standard error", f.coefficient_table().numbers("standard_error")[constant], std::sqrt(variance), 1e-8);
    if (on_criterion) check_close("the same for the other kind", known[constant], std::sqrt(variance), 1e-8);
  };
  check_centred(0, 1, 19, false);
  check_centred(20, 21, 9, true);
  CHECK(f.constant_parameter_table().row_count() == 0);
}

TEST_CASE("fit: the products of the columns of each curve are those of the centred columns") {
  et::rng r(19);
  const int n = 90;
  numbers y, x, z;
  std::vector<int> g;
  for (int i = 0; i < n; ++i) {
    x.push_back(r.unif()), z.push_back(r.norm()), g.push_back(i % 3 == 0 ? 0 : 1);
    y.push_back(std::sin(6.0 * x.back()) + z.back() * x.back() + 0.2 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  t.add_column("z", z);
  t.add_factor("g", g, labels{"a", "b"});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("g") + lm::smooth_term("x", {.dimension = 6, .by = "g"}) +
                      lm::smooth_term("x", {.dimension = 5, .by = "z"});
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.data().smooth_products.size() == 2);
  for (std::size_t q = 0; q < 2; ++q) {
    const lm::lowered_smooth& s = low.smooths[q];
    const auto k = static_cast<std::size_t>(s.columns);
    REQUIRE(s.curves == (q == 0 ? 2 : 1));
    REQUIRE(f.data().smooth_products[q].size() == static_cast<std::size_t>(s.curves) * k * k);
    for (int curve = 0; curve < s.curves; ++curve) {
      std::vector<numbers> column(k);  // over the rows of the curve
      for (int i = 0; i < n; ++i) {
        if (q == 0 && s.levels[static_cast<std::size_t>(curve)] != (g[static_cast<std::size_t>(i)] == 0 ? "a" : "b")) continue;
        for (std::size_t j = 0; j < k; ++j) column[j].push_back(0.0);
        for (const auto& d : low.spec.design)
          for (int e = i * d.width; e < (i + 1) * d.width; ++e) {
            const int j = d.coefficient[static_cast<std::size_t>(e)] - s.first - curve * s.columns;
            if (j >= 0 && j < s.columns) column[static_cast<std::size_t>(j)].back() += d.value[static_cast<std::size_t>(e)];
          }
      }
      for (numbers& c : column) {
        double mean = 0.0;
        for (const double v : c) mean += v / static_cast<double>(c.size());
        if (q == 0)
          for (double& v : c) v -= mean;
      }
      for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = 0; b < k; ++b) {
          double product = 0.0;
          for (std::size_t i = 0; i < column[a].size(); ++i) product += column[a][i] * column[b][i];
          check_close("product of two columns", f.data().smooth_products[q][(static_cast<std::size_t>(curve) * k + a) * k + b],
                      product, 1e-12);
        }
    }
  }
}
