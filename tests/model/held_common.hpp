// Shared by the tests of fit() with a parameter of the response held at a value: the same model with an equation of that
// parameter that is an offset alone, a column with the link of the value in every row.
#pragma once

#include "fit_common.hpp"

#include <laplace/model/save_fit.hpp>

namespace held_test {

using namespace fit_test;

inline constexpr double held_bound = 1e-10;
inline const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

struct held_parameter {
  std::string name;
  double value, on_link;  // the value on its natural scale and through the link of the parameter
};

// Every column of numbers of two tables with the same rows.
inline void check_same_numbers(const std::string& what, const lm::result_table& a, const lm::result_table& b) {
  CAPTURE(what);
  REQUIRE(a.row_count() == b.row_count());
  REQUIRE(a.columns().size() == b.columns().size());
  double worst = 0.0;
  for (std::size_t c = 0; c < a.columns().size(); ++c) {
    const auto *p = std::get_if<numbers>(&a.columns()[c].values), *q = std::get_if<numbers>(&b.columns()[c].values);
    REQUIRE((p == nullptr) == (q == nullptr));
    if (!p) continue;
    for (std::size_t i = 0; i < p->size(); ++i) {
      if (std::isnan((*p)[i]) && std::isnan((*q)[i])) continue;
      if ((*p)[i] == (*q)[i]) continue;  // infinite ends
      const double error = relative((*p)[i], (*q)[i]);
      worst = std::isnan(error) ? HUGE_VAL : std::fmax(worst, error);
    }
  }
  check_close(what, worst, 0.0, held_bound);
}

struct held_fits {
  lm::fitted_model held, offset;
};

// Fits `m`, whose response has the law `law`, with the parameters `p` held, and with an offset in their equations. The table
// gets a column for each offset.
inline held_fits compare_held(const std::string& what, lm::model_description m, const lm::distrib_description& law,
                              lm::data_table t, const std::vector<held_parameter>& p, std::size_t rows,
                              const lm::fit_options& options = tight) {
  CAPTURE(what);
  lm::model_description other = m;
  lm::distrib_description with_held = law;
  lm::response_description of = m.content().response.value();
  for (std::size_t k = 0; k < p.size(); ++k) {
    with_held.hold(p[k].name, p[k].value);
    const std::string column = "held_" + std::to_string(k);
    t.add_column(column, numbers(rows, p[k].on_link));
    other.parameter(p[k].name) = lm::offset_term(column);
  }
  m.response(of, with_held);
  other.response(of, law);
  held_fits f{lm::fit(m, t, options), lm::fit(other, t, options)};
  const lm::fitted_model &a = f.held, &b = f.offset;
  CAPTURE(a.certificate().reason);
  CHECK(a.certificate().state == b.certificate().state);
  CHECK(a.certificate().state == lm::certificate_state::converged);
  check_close(what + ", log-likelihood", a.conditional_log_likelihood(), b.conditional_log_likelihood(), held_bound);
  check_same_numbers(what + ", coefficients", a.coefficient_table(), b.coefficient_table());
  check_same_numbers(what + ", hyperparameters", a.hyper_table(), b.hyper_table());
  check_same_numbers(what + ", rows", a.row_table(), b.row_table());
  if (options.method != lm::fit_method::penalized_likelihood)
    check_close(what + ", criterion", a.criterion().value, b.criterion().value, held_bound);
  for (const held_parameter& h : p) {
    const auto& constants = a.constant_parameter_table();
    const std::size_t row = row_of(constants, {{"parameter", h.name}});
    CHECK(constants.text("state")[row] == "held");
    CHECK(constants.numbers("estimate")[row] == h.value);
  }
  // a saved fit opens, with the same answers
  const lm::fitted_model opened = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(a));
  check_same_numbers(what + ", saved", opened.coefficient_table(), a.coefficient_table());
  check_same_numbers(what + ", saved constants", opened.constant_parameter_table(), a.constant_parameter_table());
  return f;
}

// The answers after the fit, for the laws that have them.
inline void check_answers(const std::string& what, const held_fits& f, const lm::data_table& t,
                          const std::vector<held_parameter>& p, std::size_t rows, bool residuals = true) {
  lm::data_table with = t;
  for (std::size_t k = 0; k < p.size(); ++k) with.add_column("held_" + std::to_string(k), numbers(rows, p[k].on_link));
  if (residuals) check_same_numbers(what + ", residuals", f.held.residual_table(), f.offset.residual_table());
  check_same_numbers(what + ", predictions", f.held.predict(t), f.offset.predict(with));
  check_same_numbers(what + ", draws", f.held.simulate(t, 2, 5), f.offset.simulate(with, 2, 5));
}

}  // namespace held_test
