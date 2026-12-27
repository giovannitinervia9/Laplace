// Shared by the tests of the standard errors of predict(): the same errors from central differences of predict() in the
// coefficients of a fit, and from the matrix of the fit inverted here.
#pragma once

#include "after_fit_common.hpp"

#include <map>
#include <memory>

namespace prediction_error_test {

using namespace after_fit_test;

constexpr auto joint = lm::covariance_kind::with_criterion_uncertainty;
constexpr auto conditional = lm::covariance_kind::conditional;

// the inverse of a positive definite matrix of dimension n, by Gauss-Jordan
inline numbers inverse_of(numbers a, std::size_t n) {
  numbers b(n * n, 0.0);
  for (std::size_t k = 0; k < n; ++k) b[k * (n + 1)] = 1.0;
  for (std::size_t k = 0; k < n; ++k) {
    const double pivot = a[k * (n + 1)];
    REQUIRE(pivot > 0.0);
    for (std::size_t c = 0; c < n; ++c) a[k * n + c] /= pivot, b[k * n + c] /= pivot;
    for (std::size_t r = 0; r < n; ++r)
      if (const double v = a[r * n + k]; r != k)
        for (std::size_t c = 0; c < n; ++c) a[r * n + c] -= v * a[k * n + c], b[r * n + c] -= v * b[k * n + c];
  }
  return b;
}

// The standard errors of the columns of predict(), column after column, with (P + J W J') of the fit. The coordinates of a
// smooth are not identified one by one when its constant is beside it, but the matrix of the fit has an inverse.
inline std::map<std::string, numbers> reference_errors(const lm::fitted_model& f, const lm::data_table& at,
                                                       lm::prediction_request request, lm::covariance_kind kind,
                                                       double step = 1e-4) {
  request.standard_errors = false, request.covariance.reset();
  const lm::fitted_model_data& d = f.data();
  const std::size_t n = d.x.size(), outer = d.u.size();
  std::vector<int> free;
  for (std::size_t j = 0; j < n; ++j)
    if (d.roles[j] == lm::coordinate_role::integrated) free.push_back(static_cast<int>(j));
  const numbers p = inverse_of(curvature_of(f, free), free.size());
  const auto moved = [&](std::size_t j, double h) {
    auto data = std::make_shared<lm::fitted_model_data>(d);
    data->x[j] += h;
    return lm::fitted_model(std::move(data)).predict(at, request);
  };
  std::map<std::string, std::vector<numbers>> slope;  // by column, row and coordinate
  const lm::result_table here = f.predict(at, request);
  for (const auto& c : here.columns()) slope[c.name].assign(here.row_count(), numbers(n, 0.0));
  for (std::size_t j = 0; j < n; ++j) {
    if (!d.roles[j]) continue;
    // of fourth order
    const lm::result_table a = moved(j, step), b = moved(j, -step), c = moved(j, 2.0 * step), e = moved(j, -2.0 * step);
    for (auto& [name, by_row] : slope)
      for (std::size_t i = 0; i < by_row.size(); ++i)
        by_row[i][j] = (8.0 * (a.numbers(name)[i] - b.numbers(name)[i]) - (c.numbers(name)[i] - e.numbers(name)[i])) / (12.0 * step);
  }
  std::map<std::string, numbers> out;
  for (const auto& [name, by_row] : slope)
    for (const numbers& g : by_row) {
      double v = 0.0;
      for (std::size_t r = 0; r < free.size(); ++r)
        for (std::size_t c = 0; c < free.size(); ++c)
          v += g[static_cast<std::size_t>(free[r])] * p[r * free.size() + c] * g[static_cast<std::size_t>(free[c])];
      numbers in_u(outer, 0.0);
      bool on_criterion = kind == joint;
      for (std::size_t j = 0; j < n; ++j) on_criterion |= d.roles[j] == lm::coordinate_role::on_criterion && g[j] != 0.0;
      for (std::size_t a = 0; a < outer && on_criterion; ++a)
        for (std::size_t j = 0; j < n; ++j) in_u[a] += g[j] * d.mode_derivative[a * n + j];
      for (std::size_t a = 0; a < outer; ++a)
        for (std::size_t b = 0; b < outer; ++b) v += in_u[a] * d.criterion_covariance[b * outer + a] * in_u[b];
      out[name].push_back(std::sqrt(v));
    }
  return out;
}

// predict() with standard errors of the kind against the reference, and its values against predict() without them
inline lm::result_table check_errors(const std::string& what, const lm::fitted_model& f, const lm::data_table& at,
                                     lm::prediction_request request, lm::covariance_kind kind, double bound) {
  CAPTURE(what);
  const auto reference = reference_errors(f, at, request, kind);
  const lm::result_table plain = f.predict(at, request);
  request.covariance = kind;
  const lm::result_table t = f.predict(at, request);
  REQUIRE(t.columns().size() == 2 * plain.columns().size() + 2);
  for (std::size_t c = 0; c < plain.columns().size(); ++c) {
    const std::string& name = plain.columns()[c].name;
    CHECK(t.columns()[c] == plain.columns()[c]);
    CHECK(t.columns()[plain.columns().size() + c].name == name + ".standard_error");
    double worst = 0.0;
    for (std::size_t i = 0; i < t.row_count(); ++i) {
      const double a = t.numbers(name + ".standard_error")[i], b = reference.at(name)[i];
      CHECK(a > 0.0);
      worst = std::fmax(worst, std::isnan(a) ? 1.0 : std::fabs(a / b - 1.0));
    }
    check_close(what + ", " + name, 1.0 + worst, 1.0, bound);
  }
  for (const std::string& text : t.text("no_error_because")) CHECK(text.empty());
  for (const std::string& text : t.text("covariance"))
    CHECK(text == (kind == joint ? "with_criterion_uncertainty" : "conditional"));
  return t;
}

const std::vector<lm::predicted_quantity> both{lm::predicted_parameters(), lm::predicted_link_values()};

}  // namespace prediction_error_test
