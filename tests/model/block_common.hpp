// Shared by the tests of the compiled penalties of blocks (laplace/model/block_penalties.hpp): a penalty term evaluated
// as the engine does, against the penalty type built by hand.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/block_penalties.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace block_test {

namespace lm = laplace::model;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;

inline std::vector<std::string> labels(int d) {
  const std::vector<std::string> all = {"a", "b", "c", "d", "e", "f"};
  return {all.begin(), all.begin() + d};
}

inline lm::block_law_table describe(const lm::distrib_description& law, int d, int difference_order = 0,
                                    std::vector<double> weights = {}) {
  return lm::describe_block_law({{law}, labels(d), difference_order, std::move(weights), 1});
}

// free coordinates that are neither zero nor alike
inline std::vector<double> some_free(std::size_t n) {
  std::vector<double> u(n);
  for (std::size_t k = 0; k < n; ++k) u[k] = 0.35 * std::sin(1.7 * static_cast<double>(k) + 0.6);
  return u;
}

inline std::vector<double> some_coefficients(int d) {
  const std::vector<double> all = {0.31, -0.74, 1.12, 0.45, -0.22, 0.93};
  return {all.begin(), all.begin() + d};
}

// The numbers that the engine gives to the penalty of a term when its outer coordinates are `u`.
inline std::vector<double> engine_theta(const lm::block_law_table& t, const le::penalty_term& term,
                                        const std::vector<double>& u) {
  std::vector<double> theta;
  for (std::size_t j = 0; j < term.theta_source.size(); ++j) {
    const int s = term.theta_source[j];
    theta.push_back(s < 0 ? term.theta_value[j]
                          : lm::engine_hyperparameter(t.hyperparameters[static_cast<std::size_t>(s)])
                                .map.inverse(u[static_cast<std::size_t>(s)]));
  }
  return theta;
}

struct value_and_gradient {
  double value = 0.0;
  std::vector<double> in_beta, in_theta;
};

inline value_and_gradient evaluate(const le::penalty_term& term, const std::vector<double>& theta,
                                   const std::vector<double>& beta) {
  const auto e = term.penalty->clone();
  value_and_gradient r;
  e->set_theta(theta.data());
  r.value = e->value(beta.data());
  r.in_beta.assign(static_cast<std::size_t>(e->tensor_size(1)), 0.0);
  if (e->beta_regularity() >= 1) e->derivative(1, 0, nullptr, beta.data(), r.in_beta.data());
  for (int j = 0; j < e->theta_size(); ++j) {
    double v = 0.0;
    e->derivative(0, 1, &j, beta.data(), &v);
    r.in_theta.push_back(v);
  }
  return r;
}

template <class P>
value_and_gradient evaluate_type(const P& p, const std::vector<double>& theta, const std::vector<double>& beta) {
  value_and_gradient r;
  std::vector<double> w(static_cast<std::size_t>(p.state_size() + p.scratch_size()) + 1);
  const auto st = p.theta_state(theta.data(), w.data());
  double* scratch = w.data() + p.state_size();
  r.value = p.value(st, beta.data(), scratch);
  r.in_beta.assign(beta.size(), 0.0);
  if constexpr (P::beta_regularity >= 1)
    p.template value_dbeta_dk<1, 0>(st, beta.data(), nullptr, r.in_beta.data(), scratch);
  for (int j = 0; j < p.theta_size(); ++j) {
    double v = 0.0;
    p.template value_dbeta_dk<0, 1>(st, beta.data(), &j, &v, scratch);
    r.in_theta.push_back(v);
  }
  return r;
}

inline double difference(double a, double b) { return std::fabs(a - b) / std::fmax(1.0, std::fabs(b)); }

inline double largest_difference(const value_and_gradient& a, const value_and_gradient& b) {
  REQUIRE(a.in_beta.size() == b.in_beta.size());
  REQUIRE(a.in_theta.size() == b.in_theta.size());
  CHECK(std::isfinite(b.value));
  double worst = difference(a.value, b.value);
  for (std::size_t k = 0; k < a.in_beta.size(); ++k) worst = std::fmax(worst, difference(a.in_beta[k], b.in_beta[k]));
  for (std::size_t k = 0; k < a.in_theta.size(); ++k) worst = std::fmax(worst, difference(a.in_theta[k], b.in_theta[k]));
  return worst;
}

inline void print_error(const std::string& what, double error) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", what.c_str(), error);
}

// two compilations of the same formulas: no difference at all with gcc, a few roundings allowed
inline constexpr double same_formula_bound = 1e-14;

// The one term of a block whose hyperparameters are all read from outer coordinates, against `by_hand`, a penalty type
// that takes the same numbers.
template <class P>
void check_against_type(const std::string& what, const lm::block_law_table& t, const P& by_hand,
                        const std::vector<lm::block_matrix>& matrices = {}) {
  CAPTURE(what);
  const int d = static_cast<int>(t.coordinates.size());
  const std::size_t count = t.hyperparameters.size();
  std::vector<int> coordinates(static_cast<std::size_t>(d)), outer(count);
  std::iota(coordinates.begin(), coordinates.end(), 0);
  std::iota(outer.begin(), outer.end(), 0);
  const auto terms = lm::make_block_penalty_terms(t, {coordinates}, outer, std::vector<double>(count, 0.0), matrices);
  REQUIRE(terms.size() == 1);
  CHECK(terms[0].penalty->kinks() == P::kinks);
  CHECK(terms[0].penalty->normalization() == P::normalization);
  const std::vector<double> theta = engine_theta(t, terms[0], some_free(count)), beta = some_coefficients(d);
  REQUIRE(static_cast<int>(theta.size()) == by_hand.theta_size());
  const double error = largest_difference(evaluate(terms[0], theta, beta), evaluate_type(by_hand, theta, beta));
  print_error(what, error);
  CHECK(error <= same_formula_bound);
}

}  // namespace block_test
