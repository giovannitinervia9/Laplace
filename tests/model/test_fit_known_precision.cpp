// fit() with penalized terms whose law is Gaussian with a precision given in the data: against the same model with the law
// `quadratic`, with the design multiplied by the inverse of the Cholesky factor, and with two equations joined, with a
// covariance whose numbers are held. The rows of the matrices are not in the order of the coefficients.
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>

using namespace fit_test;

namespace {

constexpr std::size_t p = 6;

// a positive definite matrix of n rows with every entry different, by rows
numbers precision(std::size_t n) {
  numbers k(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      k[i * n + j] = i == j ? 1.0 + static_cast<double>(i) : 0.9 * std::cos(static_cast<double>(i + 1) * static_cast<double>(j + 1)) / static_cast<double>(n);
  return k;
}

// the lower factor of k = L L', by rows
numbers cholesky(const numbers& k, std::size_t n) {
  numbers l(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      double s = k[i * n + j];
      for (std::size_t h = 0; h < j; ++h) s -= l[i * n + h] * l[j * n + h];
      l[i * n + j] = i == j ? std::sqrt(s) : s / l[j * n + j];
    }
  return l;
}

numbers reordered(const numbers& k, const std::vector<std::size_t>& order) {
  const std::size_t n = order.size();
  numbers r(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) r[i * n + j] = k[order[i] * n + order[j]];
  return r;
}

// so that two searches over one criterion end at the same place
const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
const labels names = {"a", "b", "c", "d", "e", "f"};

struct known_data {
  numbers x;  // by rows
  lm::data_table table;
  known_data() {
    et::rng r(29);
    const int n = 160;
    const numbers beta = {0.9, -0.6, 0.5, 0.1, -0.3, 0.4}, gamma = {0.3, -0.2, 0.2, 0.1, 0.0, -0.1};
    numbers y;
    for (int i = 0; i < n; ++i) {
      double mu = 1.0, log_sigma = -0.5;
      for (std::size_t j = 0; j < p; ++j) {
        x.push_back(2.0 * r.unif() - 1.0);
        mu += beta[j] * x.back(), log_sigma += gamma[j] * x.back();
      }
      y.push_back(mu + std::exp(log_sigma) * r.norm());
    }
    table.add_column("y", std::move(y));
    for (std::size_t j = 0; j < p; ++j) {
      numbers column;
      for (int i = 0; i < n; ++i) column.push_back(x[static_cast<std::size_t>(i) * p + j]);
      table.add_column(names[j], std::move(column));
    }
  }
  void add(const std::string& name, numbers matrix, std::size_t n, labels rows = {}) {
    const auto size = static_cast<std::int64_t>(n);
    table.add_auxiliary_matrix(name, lm::dense_matrix(std::move(matrix), size, size, lm::matrix_order::row_major), std::move(rows));
  }
};

lm::model_description with(const lm::term_sum& penalized) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + penalized;
  m.parameter("sigma") = lm::intercept_term();
  return m;
}

lm::distrib_description known(const std::string& matrix) { return lm::mvgaussian_distrib(lm::known_precision(matrix)); }

void check_same_fit(const std::string& what, const lm::fitted_model& f, const lm::fitted_model& g, double bound) {
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  check_close(what + ": criterion", f.criterion().value, g.criterion().value, 1e-14);
  for (const std::string column : {"estimate", "standard_error"}) {
    const numbers &a = f.coefficient_table().numbers(column), &b = g.coefficient_table().numbers(column);
    REQUIRE(a.size() == b.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) worst = std::fmax(worst, relative(a[k], b[k]));
    check_close(what + ": " + column, worst, 0.0, bound);
  }
}

double log_value(const lm::fitted_model& f) { return std::log(f.hyper_table().numbers("estimate").at(0)); }

}  // namespace

TEST_CASE("fit: a known precision of the columns of a penalized term") {
  known_data d;
  const numbers k = precision(p);
  const std::vector<std::size_t> order = {3, 0, 5, 1, 4, 2};
  labels rows;
  for (const std::size_t j : order) rows.push_back(names[j]);
  d.add("in_order", k, p);
  d.add("labelled", reordered(k, order), p, rows);
  d.add("no_labels", reordered(k, order), p);
  const lm::fitted_model f = lm::fit(with(lm::penalized_term(names, known("labelled"))), d.table, tight);

  const lm::fitted_model g = lm::fit(with(lm::penalized_term(names, lm::quadratic_law("in_order"))), d.table, tight);
  check_same_fit("against quadratic", f, g, 3e-9);
  check_close("against quadratic: lambda = 1 / sd^2", -2.0 * log_value(f), log_value(g), 2e-8);
  // without labels the rows are those of the columns
  check_same_fit("without labels", lm::fit(with(lm::penalized_term(names, known("in_order"))), d.table, tight), g, 3e-9);
  CHECK(std::fabs(lm::fit(with(lm::penalized_term(names, known("no_labels"))), d.table, tight).criterion().value - g.criterion().value) > 1e-3);

  // b = L'^-1 z with z independent of variance sd^2: the design of z is X L'^-1, its rows w solve L w = x
  const numbers l = cholesky(k, p);
  numbers w = d.x;
  for (std::size_t i = 0; i < w.size(); i += p)
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t h = 0; h < j; ++h) w[i + j] -= l[j * p + h] * w[i + h];
      w[i + j] /= l[j * p + j];
    }
  d.table.add_matrix("W", w, static_cast<std::int64_t>(w.size() / p), static_cast<std::int64_t>(p), lm::matrix_order::row_major);
  const lm::fitted_model h =
      lm::fit(with(lm::penalized_term("W", lm::mvgaussian_distrib(lm::scaled_identity_structure()))), d.table, tight);
  check_close("against the Cholesky factor: criterion", f.criterion().value, h.criterion().value, 1e-14);
  check_close("against the Cholesky factor: log sd", log_value(f), log_value(h), 3e-10);
  numbers b(p);
  for (std::size_t j = p; j-- > 0;) {
    b[j] = coefficient(h, "mu", "W[" + std::to_string(j + 1) + "]");
    for (std::size_t i = j + 1; i < p; ++i) b[j] -= l[i * p + j] * b[i];
    b[j] /= l[j * p + j];
    check_close("against the Cholesky factor: " + names[j], coefficient(f, "mu", names[j]), b[j], 3e-10);
  }
  // the last coefficient is the last of z over the last pivot
  check_close("against the Cholesky factor: standard error", coefficient(f, "mu", "f", "standard_error"),
              coefficient(h, "mu", "W[6]", "standard_error") / l[p * p - 1], 3e-10);
}

TEST_CASE("fit: a known precision of the columns of a group") {
  known_data d;
  const std::vector<int> groups = {1, 2, 2, 1, 1, 2};
  const std::vector<std::size_t> own[2] = {{0, 3, 4}, {1, 2, 5}};
  const numbers k = precision(3);
  numbers whole(p * p, 0.0);
  for (const auto& columns : own)
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) whole[columns[i] * p + columns[j]] = k[i * 3 + j];
  d.add("K", k, 3);
  d.add("whole", whole, p);
  const lm::fitted_model f = lm::fit(with(lm::penalized_term(names, known("K"), {.groups = groups})), d.table, tight);
  const lm::fitted_model g = lm::fit(with(lm::penalized_term(names, lm::quadratic_law("whole"))), d.table, tight);
  check_same_fit("groups", f, g, 3e-9);
  check_close("groups: lambda = 1 / sd^2", -2.0 * log_value(f), log_value(g), 2e-8);
}

TEST_CASE("fit: a known precision of the coefficients of a column in two equations") {
  // the inverse of the covariance of standard deviations 1 and 1/2 and correlation 0.6, its first row that of sigma
  known_data d;
  const double r = 0.6, s = 0.5, v = 1.0 - r * r;
  d.add("K", {1.0 / (s * s * v), -r / (s * v), -r / (s * v), 1.0 / v}, 2, {"sigma", "mu"});
  const auto joined = [&](const lm::distrib_description& law) {
    const auto term = [&] { return lm::penalized_term(names, law).joined("both"); };
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + term();
    m.parameter("sigma") = lm::intercept_term() + term();
    return m;
  };
  const auto covariance = [&](double sd) {
    auto law = lm::mvgaussian_distrib(lm::scaled_structure(lm::ar1_correlation()));
    return law.hold("sd[mu]", sd).hold("sd[sigma]", sd * s).hold("correlation", r);
  };
  auto held = known("K");
  held.hold("sd", 0.4);
  check_same_fit("joined, sd held", lm::fit(joined(held), d.table, tight), lm::fit(joined(covariance(0.4)), d.table, tight), 1e-13);

  const lm::fitted_model f = lm::fit(joined(known("K")), d.table, tight);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const double sd = std::exp(log_value(f));
  check_close("joined: criterion", f.criterion().value, lm::fit(joined(covariance(sd)), d.table, tight).criterion().value, 1e-14);
  for (const double factor : {0.9, 1.1})
    CHECK(lm::fit(joined(covariance(sd * factor)), d.table, tight).criterion().value > f.criterion().value);
}
