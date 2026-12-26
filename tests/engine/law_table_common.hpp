// Comparison of the engine on a list of laws with the engine on the table of operations of the same list (law_table):
// the same function template runs once with the list and once with law_table on the same model, and the numbers, or the
// text of the refusal, must be equal. At one thread the comparison is ==; with more threads the sums over the rows may
// change order, and the numbers agree within `rounding`.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/law_operations.hpp>

#include "engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace law_table_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;

inline constexpr double rounding = 1e-9;  // relative to the largest number of the entry, more than one thread

inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

// a model, its penalties and the points at which it is compared
struct law_case {
  std::string name;
  le::row_model model;
  std::vector<le::penalty_term> penalties;
  std::vector<le::penalty_hyperparameter> hyperparameters;
  std::vector<int> outer, fixed;  // coordinates on the criterion, coordinates held
  std::vector<double> x0, u0;
};

struct entry {
  std::string name;
  std::vector<double> numbers;
  bool count = false;  // iterations or evaluations: compared at one thread only
};

// what a run gives: its numbers, or the text of the std::invalid_argument it throws
struct outcome {
  std::vector<entry> entries;
  std::string refusal;
};

inline outcome outcome_of(const std::function<std::vector<entry>()>& run) {
  outcome o;
  try {
    o.entries = run();
  } catch (const std::invalid_argument& e) {
    o.refusal = e.what();
  }
  return o;
}

inline void check_runs(const outcome& o) {
  INFO(o.refusal);
  CHECK(o.refusal.empty());
}

inline void check_equal(const std::string& name, const outcome& list, const outcome& table) {
  INFO(name, "; list: ", list.refusal, "; table: ", table.refusal);
  CHECK(list.refusal == table.refusal);
  REQUIRE(list.entries.size() == table.entries.size());
  const bool one_thread = Kokkos::DefaultExecutionSpace().concurrency() == 1;
  for (std::size_t k = 0; k < list.entries.size(); ++k) {
    const entry &a = list.entries[k], &b = table.entries[k];
    INFO(a.name);
    REQUIRE(a.numbers.size() == b.numbers.size());
    REQUIRE(!a.numbers.empty());
    long different = 0;
    double error = 0.0, size = 1.0;
    for (std::size_t j = 0; j < a.numbers.size(); ++j) {
      CHECK((std::isfinite(a.numbers[j]) && std::isfinite(b.numbers[j])));
      different += !(a.numbers[j] == b.numbers[j]);
      error = std::max(error, std::abs(a.numbers[j] - b.numbers[j])), size = std::max(size, std::abs(a.numbers[j]));
    }
    if (one_thread) CHECK(different == 0);
    else if (!a.count) CHECK(error <= rounding * size);
    if (!a.count && std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      MESSAGE(name, ", ", a.name, ": relative difference ", error / size);
  }
}

// both runs must be refused, with the same text, which contains `part`
inline void check_same_refusal(const std::string& name, const outcome& list, const outcome& table, const char* part) {
  check_equal(name, list, table);
  INFO(name, ": ", table.refusal);
  CHECK(table.refusal.find(part) != std::string::npos);
}

// a run on the table refused because the law compiles no kernels for the model: the whole text
inline void check_uncompiled(const std::string& name, const outcome& table, const std::string& text) {
  INFO(name);
  CHECK(table.refusal == text);
}

inline Kokkos::View<double*, le::row_model_view::mem> device_point(const std::vector<double>& v) {
  Kokkos::View<double*, le::row_model_view::mem> x("x", v.size());
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t j = 0; j < v.size(); ++j) h(j) = v[j];
  Kokkos::deep_copy(x, h);
  return x;
}

template <class L>
outcome rows(const law_case& c, le::row_quantity q) {
  return outcome_of([&] {
    le::row_assembly a;
    le::assemble_row_model<L>(c.model, device_point(c.x0), q, a);
    std::vector<entry> e = {{"value", {a.value}}};
    if (!a.gradient.empty()) e.push_back({"gradient", a.gradient});
    if (!a.information.empty()) e.push_back({"information", a.information});
    return e;
  });
}

template <class L>
outcome start(const law_case& c) {
  return outcome_of([&] { return std::vector<entry>{{"start", le::row_model_start_value<L>(c.model)}}; });
}

inline std::vector<double> natural_values(const law_case& c) {
  std::vector<double> v;
  for (std::size_t a = 0; a < c.hyperparameters.size(); ++a) v.push_back(c.hyperparameters[a].map.inverse(c.u0[a]));
  return v;
}

// the inner fit from x0 with the hyperparameters at u0
template <class L, class Curvature>
outcome inner_fit(const law_case& c) {
  return outcome_of([&] {
    le::row_model_objective<L, Curvature> o(c.model, c.penalties, natural_values(c));
    const auto r = le::fit_inner(o, lo::optimizer_point(vec(c.x0)), lo::newton_optimizer<>{});
    const auto& p = r.optimizer.point;
    return std::vector<entry>{{"point", {p.data(), p.data() + p.extent(0)}},
                              {"value", {r.optimizer.value}},
                              {"iterations", {static_cast<double>(r.optimizer.iterations)}, true}};
  });
}

template <class L>
using criterion_setup = std::function<void(le::laplace_marginal_criterion<L>&)>;

template <class L>
outcome criterion(const law_case& c, const criterion_setup<L>& setup) {
  return outcome_of([&] {
    le::laplace_marginal_criterion<L> crit(c.model, c.penalties, c.hyperparameters, c.outer, c.fixed, c.x0, tight());
    if (setup) setup(crit);
    const int A = static_cast<int>(c.u0.size());
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double v = crit.value_gradient_curvature(vec(c.u0), g, H);
    std::vector<double> h;
    for (int a = 0; a < A; ++a)
      for (int b = 0; b < A; ++b) h.push_back(H(a, b));
    return std::vector<entry>{
        {"value", {v}}, {"gradient", {g.data(), g.data() + A}}, {"Hessian", h}, {"inner point", crit.inner_point()}};
  });
}

template <class L>
outcome marginal_fit(const law_case& c, const criterion_setup<L>& setup) {
  return outcome_of([&] {
    le::laplace_marginal_criterion<L> crit(c.model, c.penalties, c.hyperparameters, c.outer, c.fixed, c.x0);
    if (setup) setup(crit);
    const auto r = le::fit_marginal(crit, lo::optimizer_point(vec(c.u0)), lo::newton_optimizer<>{});
    const auto& p = r.optimizer.point;
    return std::vector<entry>{{"outer point", {p.data(), p.data() + p.extent(0)}},
                              {"criterion", {r.optimizer.value}},
                              {"inner point", r.inner_point},
                              {"outer iterations", {static_cast<double>(r.optimizer.iterations)}, true},
                              {"inner fits", {static_cast<double>(r.counts.inner_fits)}, true}};
  });
}

// the parameters and the log-density of every unit
template <class L>
outcome unit_values(const law_case& c) {
  return outcome_of([&] {
    const le::unit_law_values v = le::row_model_unit_law_values<L>(c.model, c.x0);
    std::vector<entry> e = {{"parameters", v.parameters}, {"log-density", v.log_density}, {"weight", v.weight}};
    if (v.n_components > 0) e.push_back({"components", v.component_log_density});
    if (v.n_groups > 0) e.push_back({"groups", v.group_log_density}), e.push_back({"classes", v.class_probability});
    if (v.n_levels > 0) e.push_back({"levels", v.recursion_level});
    if (v.n_components > 0) e.push_back({"weights", v.component_weight});
    if (!v.component_probability.empty()) e.push_back({"probabilities", v.component_probability});
    if (!v.state_probability.empty()) e.push_back({"states", v.state_probability});
    if (!v.transformed_response.empty()) e.push_back({"response", v.transformed_response});
    return e;
  });
}

// the row passes of the first n_quantities quantities, in the order value, gradient, observed, expected,
// and the values of the units
template <class List>
void compare_rows(const law_case& c, int n_quantities = 4) {
  const le::row_quantity q[] = {le::row_quantity::value, le::row_quantity::gradient,
                                le::row_quantity::observed_information, le::row_quantity::expected_information};
  for (int k = 0; k < n_quantities; ++k) {
    const outcome list = rows<List>(c, q[k]);
    check_runs(list);
    check_equal(c.name + ", rows, quantity " + std::to_string(k), list, rows<le::law_table>(c, q[k]));
  }
  const outcome list = unit_values<List>(c);
  check_runs(list);
  check_equal(c.name + ", values of the units", list, unit_values<le::law_table>(c));
}

template <class List>
void compare_start(const law_case& c) {
  const outcome list = start<List>(c);
  check_runs(list);
  check_equal(c.name + ", start", list, start<le::law_table>(c));
}

template <class List, class Curvature = lo::sparse_curvature_matrix>
void compare_inner_fit(const law_case& c) {
  const outcome list = inner_fit<List, Curvature>(c);
  check_runs(list);
  check_equal(c.name + ", inner fit", list, inner_fit<le::law_table, Curvature>(c));
}

// the criterion with its derivatives and the outer fit; `setup` is a generic function of the criterion
template <class List, class Setup>
void compare_criterion(const law_case& c, const Setup& setup, bool fit = true) {
  const outcome list = criterion<List>(c, setup);
  check_runs(list);
  check_equal(c.name + ", criterion", list, criterion<le::law_table>(c, setup));
  if (!fit) return;
  const outcome list_fit = marginal_fit<List>(c, setup);
  check_runs(list_fit);
  check_equal(c.name + ", marginal fit", list_fit, marginal_fit<le::law_table>(c, setup));
}

template <class List>
void compare_criterion(const law_case& c, bool fit = true) {
  compare_criterion<List>(c, [](auto&) {}, fit);
}

inline std::vector<double> padded(std::vector<double> x, const le::row_model& m) {
  x.resize(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  return x;
}

}  // namespace law_table_test
