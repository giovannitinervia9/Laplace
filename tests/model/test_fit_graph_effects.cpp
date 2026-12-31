// Fits of random effects whose correlation or precision has the zeros of a graph, and the combinations refused.
#include "coupled_effects_common.hpp"
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace fit_test;
using coupled_effects_test::hyper;
using coupled_effects_test::tight;
using fit_vector_test::invert;
using fit_vector_test::matrix;
using pairs = std::vector<std::pair<int, int>>;

const pairs full = {{1, 2}, {1, 3}, {2, 3}};
const pairs chain = {{1, 2}, {2, 3}};

lm::structure_description inverse(pairs p) {
  return lm::correlation_inverse_structure(lm::graph_correlation(std::move(p)));
}

struct effects_data {
  static constexpr int group_count = 60;
  static constexpr int group_size = 12;
  numbers y, x1, x2;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  effects_data() {
    et::rng r(3);
    for (int k = 0; k < group_count; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double z1 = r.norm();
      const double z2 = 0.6 * z1 + 0.8 * r.norm();
      const double z3 = 0.6 * z2 + 0.8 * r.norm();
      for (int m = 0; m < group_size; ++m) {
        const double p = r.norm();
        const double q = r.norm();
        x1.push_back(p);
        x2.push_back(q);
        g.push_back(k);
        y.push_back(1.0 + z1 + (0.5 + 0.7 * z2) * p + z3 * q + 0.5 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x1", x1);
    table.add_column("x2", x2);
    table.add_factor("g", g, groups);
  }
};

lm::model_description with_law(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 3});
  u.law(std::move(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x1").role(lm::on_criterion) +
                      lm::linear_term("x2").role(lm::on_criterion) + u[1] + u[2] * lm::column("x1") +
                      u[3] * lm::column("x2");
  return m;
}

lm::fitted_model fit_effects(const effects_data& d, lm::distrib_description law) {
  lm::fitted_model f = lm::fit(with_law(std::move(law)), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

template <class F>
void check_refused(F&& call, code expected, const std::string& words) {
  try {
    std::forward<F>(call)();
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(expected));
    const std::string text = e.what();
    CAPTURE(text);
    CHECK(text.find(words) != std::string::npos);
    return;
  }
  FAIL("nothing was refused");
}

}  // namespace

TEST_CASE("zeros in the inverse, every pair") {
  const effects_data d;
  const lm::fitted_model f = fit_effects(d, lm::mvgaussian2_distrib(lm::scaled_structure(inverse(full))));
  const lm::fitted_model ref = fit_effects(d, lm::mvgaussian_distrib());

  check_close("full inverse criterion", f.criterion().value, ref.criterion().value, 1e-11);
  const lm::result_table cf = f.correlation_table();
  const lm::result_table cr = ref.correlation_table();
  REQUIRE(cf.row_count() == 3);
  REQUIRE(cr.row_count() == 3);
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("full inverse correlation " + std::to_string(i), cf.numbers("estimate")[i], cr.numbers("estimate")[i],
                1e-5);
  }
}

TEST_CASE("a chain against the marginal density") {
  const effects_data d;
  const lm::fitted_model f = fit_effects(d, lm::mvgaussian2_distrib(lm::scaled_structure(inverse(chain))));

  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 3);
  const numbers& estimate = c.numbers("estimate");
  const numbers& error = c.numbers("standard_error");
  const labels& state = c.text("state");

  const double r12 = estimate[0];
  const double r13 = estimate[1];
  const double r23 = estimate[2];
  CHECK(std::fabs(r13 - r12 * r23) <= 1e-14);
  CHECK(state[1] == "estimated");
  CHECK(std::isfinite(error[1]));
  CHECK(error[1] > 0.0);

  const double sd[3] = {hyper(f, "sd[1]"), hyper(f, "sd[2]"), hyper(f, "sd[3]")};
  const double R[3][3] = {{1.0, r12, r13}, {r12, 1.0, r23}, {r13, r23, 1.0}};
  double S[3][3];
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) S[a][b] = sd[a] * sd[b] * R[a][b];

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x1");
  const double b2 = coefficient(f, "mu", "x2");
  const double sigma = std::exp(coefficient(f, "sigma", "intercept"));
  const double sigma2 = sigma * sigma;

  constexpr int m = effects_data::group_size;
  double expected_criterion = 0.0;
  for (int k = 0; k < effects_data::group_count; ++k) {
    const auto base = static_cast<std::size_t>(k * m);
    double z[m][3];
    double res[m];
    for (int i = 0; i < m; ++i) {
      const double x1 = d.x1[base + static_cast<std::size_t>(i)];
      const double x2 = d.x2[base + static_cast<std::size_t>(i)];
      z[i][0] = 1.0;
      z[i][1] = x1;
      z[i][2] = x2;
      res[i] = d.y[base + static_cast<std::size_t>(i)] - (b0 + b1 * x1 + b2 * x2);
    }
    matrix V(static_cast<std::size_t>(m * m), 0.0);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < m; ++j) {
        double v = (i == j) ? sigma2 : 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) v += z[i][a] * S[a][b] * z[j][b];
        V[static_cast<std::size_t>(i * m + j)] = v;
      }
    }
    const auto inv = invert(V, m);
    double quad = 0.0;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j) quad += res[i] * inv.inverse[static_cast<std::size_t>(i * m + j)] * res[j];
    expected_criterion += 0.5 * (static_cast<double>(m) * std::log(2.0 * std::numbers::pi) + inv.log_det + quad);
  }
  check_close("chain marginal criterion", f.criterion().value, expected_criterion, 1e-13);
}

TEST_CASE("a zero correlation of the graph") {
  const effects_data d;
  const lm::fitted_model f =
      fit_effects(d, lm::mvgaussian_distrib(lm::scaled_structure(lm::graph_correlation(chain))));

  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 3);
  CHECK(c.numbers("estimate")[1] == 0.0);
  CHECK(c.text("state")[1] == "held");
  CHECK(std::isnan(c.numbers("standard_error")[1]));
}

TEST_CASE("Student t effects") {
  const effects_data d;
  // nu is held: the effects of the data are Gaussian, and its estimate would go to infinity
  const lm::fitted_model f =
      fit_effects(d, lm::mvstudent2_distrib(lm::scaled_structure(inverse(full))).hold("nu", 5.0));
  const lm::fitted_model ref = fit_effects(d, lm::mvstudent_distrib().hold("nu", 5.0));

  check_close("Student t full inverse criterion", f.criterion().value, ref.criterion().value, 1e-12);
}

TEST_CASE("what is refused") {
  const effects_data d;

  check_refused(
      [&] {
        lm::fit(with_law(lm::mvgaussian_distrib(lm::scaled_structure(inverse(full)))), d.table, tight);
      },
      code::not_applicable, "Use `mvgaussian2`");

  check_refused(
      [&] {
        lm::model_description m;
        m.response("y", lm::named_distrib("gaussian1"));
        auto u = m.effects("u", {.by = "g"});
        u.coordinate("a", lm::named_distrib("gaussian1"));
        u.coordinate("b", lm::named_distrib("gaussian1"));
        u.joined_by(lm::gaussian_coupling(lm::correlation_inverse_structure(lm::graph_correlation({{1, 2}}))));
        m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x1").role(lm::on_criterion) +
                            u["a"] + u["b"] * lm::column("x1");
        lm::fit(m, d.table, tight);
      },
      code::not_applicable, "a coupling of coefficients takes a correlation");
}
