// Shared helpers for tests of saving and loading a fitted_model.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/model_error.hpp>
#include <laplace/model/prediction_request.hpp>
#include <laplace/model/result_table.hpp>
#include <laplace/model/save_fit.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace save_test {

namespace lm = laplace::model;

inline bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

inline bool same_table(const lm::result_table& a, const lm::result_table& b) {
  const auto& ca = a.columns();
  const auto& cb = b.columns();
  if (ca.size() != cb.size()) return false;
  for (std::size_t i = 0; i < ca.size(); ++i) {
    if (ca[i].name != cb[i].name) return false;
    if (ca[i].values.index() != cb[i].values.index()) return false;
    if (const auto* ta = std::get_if<std::vector<std::string>>(&ca[i].values)) {
      if (*ta != std::get<std::vector<std::string>>(cb[i].values)) return false;
    } else {
      if (!same_bits(std::get<std::vector<double>>(ca[i].values), std::get<std::vector<double>>(cb[i].values)))
        return false;
    }
  }
  return true;
}

namespace detail {

inline bool same_double(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

inline bool same_answer_value(const lm::result_table& a, const lm::result_table& b) { return same_table(a, b); }

inline bool same_answer_value(const lm::named_covariance& a, const lm::named_covariance& b) {
  return same_table(a.names, b.names) && same_bits(a.values, b.values);
}

}  // namespace detail

template <class F>
void check_same_answer(const char* what, const lm::fitted_model& a, const lm::fitted_model& b, F f) {
  const std::string label(what);
  CAPTURE(label);
  bool a_threw = false;
  lm::model_error_code a_code{};
  std::string a_what;
  using result_t = std::decay_t<decltype(f(a))>;
  std::optional<result_t> ra;
  try {
    ra.emplace(f(a));
  } catch (const lm::model_error& e) {
    a_threw = true;
    a_code = e.code();
    a_what = e.what();
  }
  if (a_threw) {
    bool b_threw = false;
    try {
      (void)f(b);
    } catch (const lm::model_error& e) {
      b_threw = true;
      CHECK(e.code() == a_code);
      CHECK(std::string(e.what()) == a_what);
    }
    CHECK(b_threw);
  } else {
    const result_t rb = f(b);
    CHECK(detail::same_answer_value(*ra, rb));
  }
}

inline void check_saved(const lm::fitted_model& fit, const lm::data_table* new_rows = nullptr) {
  const std::vector<std::byte> bytes = lm::fitted_model_to_bytes(fit);
  const lm::fitted_model back = lm::fitted_model_from_bytes(bytes);
  CHECK(lm::fitted_model_to_bytes(back) == bytes);

  check_same_answer("coefficient_table", fit, back, [](const lm::fitted_model& m) { return m.coefficient_table(); });
  check_same_answer("effect_table", fit, back, [](const lm::fitted_model& m) { return m.effect_table(); });
  check_same_answer("hyper_table", fit, back, [](const lm::fitted_model& m) { return m.hyper_table(); });
  check_same_answer("constant_parameter_table", fit, back,
                    [](const lm::fitted_model& m) { return m.constant_parameter_table(); });
  check_same_answer("correlation_table", fit, back, [](const lm::fitted_model& m) { return m.correlation_table(); });
  check_same_answer("row_table", fit, back, [](const lm::fitted_model& m) { return m.row_table(); });
  check_same_answer("component_probability_table", fit, back,
                    [](const lm::fitted_model& m) { return m.component_probability_table(); });
  for (const auto given : {lm::state_information::whole_series, lm::state_information::rows_so_far, lm::state_information::earlier_rows})
    check_same_answer("state_probability_table", fit, back,
                      [given](const lm::fitted_model& m) { return m.state_probability_table(given); });
  check_same_answer("covariance", fit, back, [](const lm::fitted_model& m) { return m.covariance(); });
  check_same_answer("coefficient_table(conditional)", fit, back,
                    [](const lm::fitted_model& m) { return m.coefficient_table(lm::covariance_kind::conditional); });
  check_same_answer("constant_parameter_table(conditional)", fit, back,
                    [](const lm::fitted_model& m) { return m.constant_parameter_table(lm::covariance_kind::conditional); });
  check_same_answer("covariance with the numbers on the criterion known", fit, back, [](const lm::fitted_model& m) {
    return m.covariance(lm::covariance_kind::conditional);
  });
  check_same_answer("selection_table", fit, back, [](const lm::fitted_model& m) { return m.selection_table(); });
  check_same_answer("selection_coefficient_table", fit, back,
                    [](const lm::fitted_model& m) { return m.selection_coefficient_table(); });
  check_same_answer("criterion_covariance", fit, back,
                    [](const lm::fitted_model& m) { return m.criterion_covariance(); });
  check_same_answer("fitted_value_table", fit, back,
                    [](const lm::fitted_model& m) { return m.fitted_value_table(); });
  check_same_answer("fitted_value_table(parameters)", fit, back,
                    [](const lm::fitted_model& m) { return m.fitted_value_table({lm::predicted_parameters()}); });
  check_same_answer("fitted_value_table(link_values)", fit, back,
                    [](const lm::fitted_model& m) { return m.fitted_value_table({lm::predicted_link_values()}); });
  check_same_answer("fitted_value_table(correlations)", fit, back,
                    [](const lm::fitted_model& m) { return m.fitted_value_table({lm::predicted_correlations()}); });
  check_same_answer("fitted_value_table(mean, variance)", fit, back, [](const lm::fitted_model& m) {
    return m.fitted_value_table({lm::predicted_mean(), lm::predicted_variance()});
  });
  check_same_answer("fitted_value_table(quantile, probability)", fit, back, [](const lm::fitted_model& m) {
    return m.fitted_value_table({lm::predicted_quantile(0.3), lm::predicted_probability_at_most(1.0)});
  });
  for (const auto kind : {lm::residual_kind::quantile, lm::residual_kind::response, lm::residual_kind::pearson})
    check_same_answer("residual_table", fit, back, [kind](const lm::fitted_model& m) { return m.residual_table(kind); });
  check_same_answer("degrees_of_freedom_table", fit, back,
                    [](const lm::fitted_model& m) { return m.degrees_of_freedom_table(); });
  check_same_answer("information_criterion_table", fit, back,
                    [](const lm::fitted_model& m) { return m.information_criterion_table(); });
  if (new_rows != nullptr) {
    check_same_answer("predict", fit, back, [new_rows](const lm::fitted_model& m) { return m.predict(*new_rows); });
  }

  CHECK(fit.description() == back.description());
  CHECK(fit.plan() == back.plan());
  REQUIRE(fit.selection().has_value() == back.selection().has_value());
  if (fit.selection()) {
    CHECK(fit.selection()->rule == back.selection()->rule);
    CHECK(fit.selection()->chosen_row == back.selection()->chosen_row);
    CHECK(fit.selection()->at_end_of_grid == back.selection()->at_end_of_grid);
    CHECK(fit.selection()->fits == back.selection()->fits);
    CHECK(fit.selection()->seed == back.selection()->seed);
  }
  CHECK(fit.lowering_decisions() == back.lowering_decisions());
  CHECK(fit.certificate().state == back.certificate().state);
  CHECK(fit.certificate().reason == back.certificate().reason);
  CHECK(fit.certificate().boundary.size() == back.certificate().boundary.size());
  CHECK(fit.certificate().events.size() == back.certificate().events.size());
  CHECK(detail::same_double(fit.certificate().elapsed_seconds, back.certificate().elapsed_seconds));
  CHECK(fit.log_likelihood().kind == back.log_likelihood().kind);
  CHECK(detail::same_double(fit.log_likelihood().value, back.log_likelihood().value));

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    MESSAGE("saved bytes: " << bytes.size());
  }
}

}  // namespace save_test
