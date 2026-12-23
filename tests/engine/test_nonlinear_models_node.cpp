// Engine row and outer tests of add_nonlinear_model() (include/laplace/engine/nonlinear_models.hpp)
// with a Gaussian response: all twelve models with default links against their usual formulas,
// custom links (sqrt and identity on hill), and argument refusals.

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_models.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nonlinear_models_node_test {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
using namespace engine_test;
using namespace formula_node_test;

constexpr double bound_twin = 1e-14;  // measured: at most 4.6e-15 (hill)

namespace {

struct twin_case {
  le::nonlinear_model_kind kind;
  const char* usual_formula;
  std::vector<double> intercepts;
};

const std::vector<twin_case>& all_twin_cases() {
  static const std::vector<twin_case> cases = {
      {
          le::nonlinear_model_kind::logistic3,
          "A / (1 + exp(-(t - xm) / exp(s)))",
          {3.0, 1.0, 0.0},
      },
      {
          le::nonlinear_model_kind::logistic4,
          "L + (A - L) / (1 + exp(-(t - xm) / exp(s)))",
          {0.5, 3.0, 1.0, 0.0},
      },
      {
          le::nonlinear_model_kind::richards5,
          "L + (A - L) * (1 + exp(nu) * exp(-(t - xm) / exp(s))) ^ (-1 / exp(nu))",
          {0.5, 3.0, 1.0, 0.0, 0.0},
      },
      {
          le::nonlinear_model_kind::gompertz,
          "A * exp(-exp(-(t - xm) / exp(s)))",
          {3.0, 1.0, 0.0},
      },
      {
          le::nonlinear_model_kind::weibull_growth,
          "L + (A - L) * (1 - exp(-(t / exp(b)) ^ exp(h)))",
          {0.5, 3.0, 1.0, 0.7},
      },
      {
          le::nonlinear_model_kind::michaelis_menten,
          "A * x / (exp(K) + x)",
          {3.0, 0.0},
      },
      {
          le::nonlinear_model_kind::hill,
          "L + (A - L) * x ^ exp(h) / (exp(K) ^ exp(h) + x ^ exp(h))",
          {0.5, 3.0, 1.0, 0.7},
      },
      {
          le::nonlinear_model_kind::asymptotic_exponential,
          "A + (L - A) * exp(-exp(r) * t)",
          {0.5, 3.0, -1.0},
      },
      {
          le::nonlinear_model_kind::von_bertalanffy,
          "A * (1 - exp(-exp(r) * (t - t0)))",
          {3.0, -1.0, 0.5},
      },
      {
          le::nonlinear_model_kind::biexponential,
          "A1 * exp(-exp(r1) * t) + A2 * exp(-exp(r2) * t)",
          {3.0, 1.0, 1.0, -1.0},
      },
      {
          le::nonlinear_model_kind::compartment1,
          "D * exp(ka) / (exp(V) * (exp(ka) - exp(Cl) / exp(V))) * (exp(-exp(Cl) / exp(V) * t) - exp(-exp(ka) * t))",
          {0.5, -1.0, 1.0},
      },
      {
          le::nonlinear_model_kind::gamma_pulse,
          "A * (t / exp(tm)) ^ exp(h) * exp(exp(h) * (1 - t / exp(tm)))",
          {3.0, 1.0, 0.0},
      },
  };
  return cases;
}

le::row_model_spec make_base_spec(int n_params, bool has_dose) {
  constexpr int n = 40;
  std::vector<double> one(n, 1.0), t(n), w(n), y(n);
  for (int i = 0; i < n; ++i) {
    t[static_cast<std::size_t>(i)] = 0.3 + 0.15 * static_cast<double>(i);
    w[static_cast<std::size_t>(i)] = std::sin(static_cast<double>(i));
    y[static_cast<std::size_t>(i)] = 1.0 + 0.1 * std::cos(3.0 * static_cast<double>(i));
  }

  le::row_model_spec s;
  s.n_predictors = n_params + 1;
  s.distrib = GAUSS;
  s.n_global = 2 * s.n_predictors;
  s.y = std::move(y);
  for (int r = 0; r < s.n_predictors; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, w, 2 * r + 1));
  }
  if (has_dose) {
    s.data_column = {std::vector<double>(n, 4.0), std::move(t)};
  } else {
    s.data_column = {std::move(t)};
  }
  return s;
}

std::vector<double> make_coordinates(const std::vector<double>& intercepts) {
  std::vector<double> x;
  x.reserve(2 * (intercepts.size() + 1));
  for (double c : intercepts) {
    x.push_back(c);
    x.push_back(0.05);
  }
  x.push_back(-0.3);  // log sigma intercept
  x.push_back(0.05);  // log sigma slope
  return x;
}

int push_sigma_node(le::row_model_spec& s, int sigma_predictor) {
  s.nodes.push_back(link_node(sigma_predictor));
  return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
}

void compare_models(const std::string& label, const le::row_model_spec& s1, const le::row_model_spec& s2,
                    const std::vector<double>& x) {
  const le::row_model m1 = le::build_row_model(s1, 2, 7);
  const le::row_model m2 = le::build_row_model(s2, 2, 7);
  const auto q1 = model_quantities<engine_distribs>(m1, x, 4, true);
  const auto q2 = model_quantities<engine_distribs>(m2, x, 4, true);
  REQUIRE(q1.size() == q2.size());
  for (std::size_t k = 0; k < q1.size(); ++k) {
    REQUIRE(q1[k].first == q2[k].first);
    const double err = relative_diff(q1[k].second, q2[k].second);
    std::printf("MEASURE %s %s %.3e\n", label.c_str(), q1[k].first.c_str(), err);
    INFO(label, " ", q1[k].first);
    CHECK(err <= bound_twin);
  }
}

}  // namespace

TEST_CASE("nonlinear models node: all twelve models against usual formulas") {
  const auto& cases = all_twin_cases();
  REQUIRE(cases.size() == 12);

  for (const auto& tc : cases) {
    const auto& entry = le::nonlinear_model(tc.kind);
    const int n_params = static_cast<int>(entry.parameters.size());
    const int n_data = static_cast<int>(entry.data.size());
    REQUIRE(static_cast<int>(tc.intercepts.size()) == n_params);

    std::vector<int> values(static_cast<std::size_t>(n_params));
    std::vector<std::pair<std::string, int>> param_pairs;
    param_pairs.reserve(static_cast<std::size_t>(n_params));
    for (int j = 0; j < n_params; ++j) {
      values[static_cast<std::size_t>(j)] = j;
      param_pairs.emplace_back(entry.parameters[static_cast<std::size_t>(j)].name, j);
    }

    std::vector<int> columns(static_cast<std::size_t>(n_data));
    std::vector<std::pair<std::string, int>> data_pairs;
    data_pairs.reserve(static_cast<std::size_t>(n_data));
    for (int k = 0; k < n_data; ++k) {
      columns[static_cast<std::size_t>(k)] = k;
      data_pairs.emplace_back(entry.data[static_cast<std::size_t>(k)], k);
    }

    le::row_model_spec s1 = make_base_spec(n_params, n_data == 2);
    const int mu1 = le::add_nonlinear_model(s1, tc.kind, values, columns);
    const int sig1 = push_sigma_node(s1, n_params);
    s1.param_value = {mu1, sig1};

    le::row_model_spec s2 = make_base_spec(n_params, n_data == 2);
    const int mu2 = le::add_formula_node(s2, tc.usual_formula, param_pairs, data_pairs);
    const int sig2 = push_sigma_node(s2, n_params);
    s2.param_value = {mu2, sig2};

    const std::vector<double> x = make_coordinates(tc.intercepts);
    compare_models(entry.name, s1, s2, x);
  }
}

TEST_CASE("nonlinear models node: hill with custom links") {
  const std::vector<lb::scalar_bijector> links = {
      lb::scalar_bijector{lb::scalar_bijector_map::identity},
      lb::scalar_bijector{lb::scalar_bijector_map::identity},
      lb::scalar_bijector{lb::scalar_bijector_map::sqrt},
      lb::scalar_bijector{lb::scalar_bijector_map::identity},
  };

  le::row_model_spec s1 = make_base_spec(4, false);
  const int mu1 = le::add_nonlinear_model(s1, le::nonlinear_model_kind::hill, {0, 1, 2, 3}, {0}, links);
  const int sig1 = push_sigma_node(s1, 4);
  s1.param_value = {mu1, sig1};

  le::row_model_spec s2 = make_base_spec(4, false);
  const int mu2 = le::add_formula_node(s2, "L + (A - L) * x ^ h / ((K ^ 2) ^ h + x ^ h)",
                                       {{"L", 0}, {"A", 1}, {"K", 2}, {"h", 3}}, {{"x", 0}});
  const int sig2 = push_sigma_node(s2, 4);
  s2.param_value = {mu2, sig2};

  // L = 0.5, A = 3.0, sqrt(K) = 1.5 (K = 2.25), h = 1.7.
  const std::vector<double> x = make_coordinates({0.5, 3.0, 1.5, 1.7});
  compare_models("hill_custom_links", s1, s2, x);
}

TEST_CASE("nonlinear models node: refusals") {
  // Wrong number of values.
  {
    le::row_model_spec s = make_base_spec(3, false);
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1}, {0}),
                    std::invalid_argument);
  }

  // Wrong number of columns.
  {
    le::row_model_spec s = make_base_spec(3, true);
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::compartment1, {0, 1, 2}, {0}),
                    std::invalid_argument);
  }

  // Wrong number of links.
  {
    le::row_model_spec s = make_base_spec(3, false);
    const std::vector<lb::scalar_bijector> bad_links(2, lb::scalar_bijector{lb::scalar_bijector_map::identity});
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0}, bad_links),
                    std::invalid_argument);
  }

  // Column index out of range (above size and negative).
  {
    le::row_model_spec s = make_base_spec(3, false);
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {1}),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {-1}),
                    std::invalid_argument);
  }

  // Negative t in weibull_growth.
  {
    le::row_model_spec s = make_base_spec(4, false);
    s.data_column[0][5] = -0.1;
    CHECK_THROWS_AS((void)le::add_nonlinear_model(s, le::nonlinear_model_kind::weibull_growth, {0, 1, 2, 3}, {0}),
                    std::invalid_argument);
  }
}

}  // namespace nonlinear_models_node_test
