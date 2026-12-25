// Shared by the tests of fit(): the engine run by hand on a specification written by hand, small data, and the rows of a
// table by name.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/law_operations.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/fit.hpp>

#include "../engine/engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace fit_test {

namespace lm = laplace::model;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace et = engine_test;
using numbers = std::vector<double>;
using labels = std::vector<std::string>;
using code = lm::model_error_code;

inline le::row_model with_compiled_law(le::row_model_spec s, const lm::distrib_description& law) {
  const auto found = lm::find_compiled_form(
      law, {.capabilities = {.rows = true, .smooth_of_value = !s.smooths.empty()}});
  const int parameters = found.form.write_instance(law, 1, s);
  le::row_model m = le::build_row_model(s, parameters);
  le::attach_law(m, *found.form.operations);
  return m;
}

inline lo::optimizer_vector vector_of(const numbers& v) {
  lo::optimizer_vector o("fit_test", v.size());
  std::copy(v.begin(), v.end(), o.data());
  return o;
}

// the engine's own fit of the marginal criterion, from the start of the law
struct hand_fit {
  le::row_model model;
  le::law_criterion criterion;
  le::marginal_fit_report report;

  hand_fit(const le::row_model_spec& s, const std::string& law, std::vector<le::penalty_term> penalties,
           const numbers& hyper_start, std::vector<int> on_criterion,
           laplace::bijector::scalar_bijector outer_map = et::log_link())
      : hand_fit(with_compiled_law(s, lm::named_distrib(law)), std::move(penalties), hyper_start, std::move(on_criterion), {},
                 {}, outer_map) {}
  // from the start x, the law's when it is empty, with some coordinates held
  hand_fit(le::row_model m, std::vector<le::penalty_term> penalties, const numbers& hyper_start, std::vector<int> on_criterion,
           const std::vector<int>& held, numbers x, laplace::bijector::scalar_bijector outer_map = et::log_link())
      : model(std::move(m)),
        criterion(model, std::move(penalties),
                  std::vector<le::penalty_hyperparameter>(hyper_start.size(), le::penalty_hyperparameter{outer_map}),
                  on_criterion, held, x.empty() ? x = le::row_model_start_value<le::law_table>(model) : x) {
    numbers u = hyper_start;
    for (const int c : on_criterion) u.push_back(x[static_cast<std::size_t>(c)]);
    report = le::fit_marginal(criterion, vector_of(u), lo::newton_optimizer<>{});
    REQUIRE(lo::optimizer_succeeded(report.optimizer.status));
    REQUIRE(report.criterion_at_optimum);
  }
  double u(std::size_t a) const { return report.optimizer.point(a); }
  double x(std::size_t j) const { return report.inner_point_at_optimum.at(j); }
  // the standard error of the outer coordinate a, for at most two of them
  double error_of_u(std::size_t a) const {
    const numbers& h = report.outer_hessian;
    const std::size_t n = report.optimizer.point.extent(0);
    if (n == 1) return std::sqrt(1.0 / h[0]);
    REQUIRE(n == 2);
    return std::sqrt(h[a == 0 ? 3 : 0] / (h[0] * h[3] - h[1] * h[2]));
  }
};

// the row of a table where some columns of texts have these values
inline std::size_t row_of(const lm::result_table& t, const std::vector<std::pair<std::string, std::string>>& where) {
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (std::ranges::all_of(where, [&](const auto& w) { return t.text(w.first)[i] == w.second; })) return i;
  FAIL("no such row");
  return 0;
}
inline double coefficient(const lm::fitted_model& f, const std::string& equation, const std::string& label,
                          const std::string& column = "estimate") {
  const auto& t = f.coefficient_table();
  return t.numbers(column)[row_of(t, {{"equation", equation}, {"label", label}})];
}
inline double constant(const lm::fitted_model& f, const std::string& parameter, const std::string& column = "estimate") {
  const auto& t = f.constant_parameter_table();
  return t.numbers(column)[row_of(t, {{"parameter", parameter}})];
}

inline double relative(double a, double b) { return std::fabs(a - b) / std::fmax(1.0, std::fabs(b)); }

// Prints the error where LAPLACE_PRINT_ERRORS is set, and holds it to the bound.
inline void check_close(const std::string& what, double a, double b, double bound) {
  CAPTURE(what);
  CAPTURE(a);
  CAPTURE(b);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", what.c_str(), relative(a, b));
  CHECK(relative(a, b) <= bound);
}

template <class F>
lm::model_error error_of(F&& call) {
  try {
    std::forward<F>(call)();
  } catch (const lm::model_error& e) {
    return e;
  }
  FAIL("nothing was refused");
  return {code::unknown_name, {}, ""};
}

// y = 1 + 0.5 x1 - x2 + noise of standard deviation `sd`
struct linear_data {
  numbers y, x1, x2;
  lm::data_table table;
  explicit linear_data(int n, double sd = 0.7) {
    et::rng r(41);
    for (int i = 0; i < n; ++i) {
      x1.push_back(2.0 * r.unif() - 1.0), x2.push_back(r.unif());
      y.push_back(1.0 + 0.5 * x1.back() - x2.back() + sd * r.norm());
    }
    table.add_column("y", y);
    table.add_column("x1", x1);
    table.add_column("x2", x2);
  }
};

}  // namespace fit_test
