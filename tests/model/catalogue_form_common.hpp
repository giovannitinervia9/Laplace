// Shared by the tests of the compiled forms (laplace/model/compiled_forms.hpp): a small model of each form, fitted
// through the operations that the catalogue gives and through the list of its type.
#pragma once

#include "../engine/law_table_common.hpp"

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_error.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace catalogue_form_test {

namespace lm = laplace::model;
using namespace law_table_test;

// a model without its law, and the point where it is compared
struct small_model {
  le::row_model_spec spec;
  std::vector<double> x0;
  std::vector<le::penalty_term> penalties;
  std::vector<le::penalty_hyperparameter> hyperparameters = {{engine_test::log_link()}};
  double u0 = std::log(0.4);
};

// a Gaussian effect of the groups on the first coordinate of each group
inline small_model with_group_prior(le::row_model_spec s, std::vector<double> x0) {
  small_model a;
  a.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  a.spec = std::move(s), a.x0 = std::move(x0);
  return a;
}

inline law_case case_of(const std::string& name, const small_model& a, le::row_model model) {
  law_case c;
  c.name = name;
  c.x0 = padded(a.x0, model);
  c.model = std::move(model), c.penalties = a.penalties, c.hyperparameters = a.hyperparameters, c.u0 = {a.u0};
  return c;
}

// the model with the law that the catalogue gives; the choice goes to `choice` when it is not null
inline law_case catalogue_case(const lm::distrib_description& law, const lm::compiled_form_request& request, small_model a,
                               lm::compiled_form_choice* choice = nullptr) {
  const lm::compiled_form_choice found = lm::find_compiled_form(law, request);
  const int n_params = found.form.write_instance(law, a.spec.response_dimension, a.spec);
  REQUIRE(n_params == static_cast<int>(a.spec.param_value.size()));
  le::row_model m = le::build_row_model(a.spec, n_params);
  le::attach_law(m, *found.form.operations);
  if (choice != nullptr) *choice = found;
  return case_of(law.name + ", " + lm::form_text(found.form.form), a, std::move(m));
}

// the same model with `instance` as its law, for a list that holds the type T alone
template <class T>
law_case list_case(const T& instance, small_model a) {
  a.spec.distrib = 0;
  a.spec.distrib_instance = le::make_row_distrib_instance(instance);
  return case_of("list", a, le::build_row_model(a.spec, static_cast<int>(a.spec.param_value.size())));
}

// the criterion with its derivatives and the outer fit: equal through the catalogue and through the list
template <class List>
void compare_form(const law_case& list, const law_case& catalogue) {
  const auto none = [](auto&) {};
  const outcome a = criterion<List>(list, none);
  check_runs(a);
  check_equal(catalogue.name + ", criterion", a, criterion<le::law_table>(catalogue, none));
  const outcome b = marginal_fit<List>(list, none);
  check_runs(b);
  check_equal(catalogue.name + ", marginal fit", b, marginal_fit<le::law_table>(catalogue, none));
}

// The largest difference between the numbers of two runs, relative to the largest number of the entry or to 1. Every number
// must be finite: a NaN would pass through std::max unseen. LAPLACE_PRINT_ERRORS prints the difference of each entry.
inline double largest_difference(const std::string& name, const outcome& a, const outcome& b) {
  check_runs(a), check_runs(b);
  REQUIRE(a.entries.size() == b.entries.size());
  double largest = 0.0;
  for (std::size_t e = 0; e < a.entries.size(); ++e) {
    const entry &p = a.entries[e], &q = b.entries[e];
    if (p.count) continue;
    REQUIRE(!p.numbers.empty());
    REQUIRE(p.numbers.size() == q.numbers.size());
    double error = 0.0, size = 1.0;
    for (std::size_t j = 0; j < p.numbers.size(); ++j) {
      REQUIRE(std::isfinite(p.numbers[j]));
      REQUIRE(std::isfinite(q.numbers[j]));
      error = std::max(error, std::abs(p.numbers[j] - q.numbers[j])), size = std::max(size, std::abs(p.numbers[j]));
    }
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%s, %s: %.2g of %.10g\n", name.c_str(), p.name.c_str(), error / size, size);
    largest = std::max(largest, error / size);
  }
  return largest;
}

// Two laws that are equal but computed by different types: the criterion, its derivatives and the outer fit agree.
template <class List>
void compare_laws(const law_case& list, const law_case& catalogue) {
  const auto none = [](auto&) {};
  CHECK(largest_difference(catalogue.name, criterion<List>(list, none), criterion<le::law_table>(catalogue, none)) <= rounding);
  CHECK(largest_difference(catalogue.name, marginal_fit<List>(list, none), marginal_fit<le::law_table>(catalogue, none)) <=
        rounding);
}

// ------------------------------------------------- models

// y with log mu = b0 + b1 x + u_g for a positive or a count response, drawn by `draw(r, mu)`; a second parameter, when
// `log_second` is given, constant on the log scale
template <class Draw>
small_model log_mean_model(int n, int G, std::uint64_t seed, const Draw& draw, const std::vector<double>& log_second = {}) {
  engine_test::rng r(seed);
  le::row_model_spec s;
  const int R = 1 + static_cast<int>(log_second.size());
  std::vector<double> x(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.4 * r.norm();
  s.y.resize(n), s.group.resize(n);
  for (int i = 0; i < n; ++i) x[i] = r.unif() - 0.5, s.group[i] = i % G, s.y[i] = draw(r, std::exp(0.8 + 0.5 * x[i] + u[i % G]));
  s.n_predictors = R, s.n_global = 1 + R, s.n_groups = G, s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  std::vector<double> x0 = {0.8, 0.5};
  s.param_value.clear();
  for (int p = 0; p < R; ++p) {
    if (p > 0) s.design.push_back(le::design_column(p, one, 1 + p)), x0.push_back(log_second[p - 1]);
    s.nodes.push_back(engine_test::link_node(p)), s.param_value.push_back(R + p);
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  return with_group_prior(std::move(s), x0);
}

inline double poisson_draw(engine_test::rng& r, double mu) {
  double p = std::exp(-mu), cdf = p, y = 0.0;
  for (const double u = r.unif(); u > cdf && y < 1000.0;) y += 1.0, p *= mu / y, cdf += p;
  return y;
}

// a model of gauss_spec(), whose parameters are the mean and the logarithm of the standard deviation
inline small_model gaussian_model() {
  return with_group_prior(engine_test::gauss_spec(200, 10, 11), {1.0, 0.5, -0.3, 0.8});
}

// The columns of a windowed form for a response that is exact in every row, under one window: the data fields `entry`,
// `exit` and `upper` read the columns first, first + 1 and first + 2.
inline void write_window(le::row_model_spec& s, const lm::constant_window& w) {
  const int first = static_cast<int>(s.data_column.size());
  s.data_column.push_back(std::vector<double>(s.y.size(), w.after));
  s.data_column.push_back(std::vector<double>(s.y.size(), w.up_to));
  s.data_column.push_back(s.y);
  for (int j = 0; j < 3; ++j) s.distrib_data.push_back(first + j);
}

// the plain form of the catalogue against the list of the type D
template <class D>
void check_plain(const char* name, const small_model& a) {
  compare_form<le::distrib_list<D>>(list_case(D{}, a), catalogue_case(lm::named_distrib(name), {}, a));
}

}  // namespace catalogue_form_test
