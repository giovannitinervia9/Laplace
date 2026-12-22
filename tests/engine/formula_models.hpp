// Shared helpers for the formula node tests: replacing link and logistic_curve nodes with
// equivalent formula nodes, evaluating all row and outer quantities, and comparing twins.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace formula_node_test {

namespace le = laplace::engine;
using mem = le::row_model_view::mem;

// Returns a copy of `s` with log-link and logistic_curve nodes replaced by equivalent formula nodes.
// Each node keeps its position in `s.nodes`, so every value index (R + k) stays the same for later
// node inputs, param_value, and reduction references.
inline le::row_model_spec formula_twin(le::row_model_spec s) {
  auto nodes = std::move(s.nodes);
  s.nodes.clear();
  bool replaced = false;
  for (const auto& nd : nodes) {
    if (nd.kind == le::pointwise_node_kind::link && !nd.link.inverted &&
        nd.link.map == laplace::bijector::scalar_bijector_map::log) {
      le::add_formula_node(s, "exp(a)", {{"a", nd.input[0]}});
      replaced = true;
    } else if (nd.kind == le::pointwise_node_kind::logistic_curve) {
      le::add_formula_node(s, "A * plogis((t - xm) / s)",
                           {{"A", nd.input[0]}, {"xm", nd.input[1]}, {"s", nd.input[2]}}, {{"t", nd.data_column}});
      replaced = true;
    } else {
      s.nodes.push_back(nd);
    }
  }
  if (!replaced) throw std::logic_error("formula_twin: no node was replaced");
  return s;
}

inline double relative_diff(const std::vector<double>& u, const std::vector<double>& v) {
  if (u.size() != v.size()) return std::numeric_limits<double>::infinity();
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < u.size(); ++i) {
    const double diff = std::abs(u[i] - v[i]);
    if (!std::isfinite(diff) || !std::isfinite(v[i])) return std::numeric_limits<double>::infinity();
    num = std::max(num, diff);
    den = std::max(den, std::abs(v[i]));
  }
  if (num == 0.0 && den == 0.0) return 0.0;
  if (den == 0.0) return std::numeric_limits<double>::infinity();
  return num / den;
}

template <class List>
std::vector<std::pair<std::string, std::vector<double>>> model_quantities(const le::row_model& m,
                                                                          const std::vector<double>& x, int max_order,
                                                                          bool expected, bool expected_outer = true) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  REQUIRE(static_cast<int>(x.size()) == N);

  Kokkos::View<double*, mem> xd("xd", N), Hi("Hi", I), kappa("kappa", 27);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 6);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < 6; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kappa);
  for (int a = 0; a < 27; ++a)
    hk(a) = 0.3 / (1.0 + a / 9 + (a / 3) % 3 + a % 3) + 0.05 * (a / 9) * ((a / 3) % 3) * (a % 3);
  Kokkos::deep_copy(kappa, hk);

  std::vector<std::pair<std::string, std::vector<double>>> entries;
  const std::pair<const char*, le::row_quantity> row_cases[] = {
      {"value", le::row_quantity::value},
      {"gradient", le::row_quantity::gradient},
      {"observed", le::row_quantity::observed_information},
      {"expected", le::row_quantity::expected_information},
  };
  const int n_row = expected ? 4 : 3;
  for (int idx = 0; idx < n_row; ++idx) {
    le::row_assembly a;
    le::assemble_row_model<List>(m, xd, row_cases[idx].second, a);
    std::vector<double> vals;
    vals.reserve(1 + a.gradient.size() + a.information.size());
    vals.push_back(a.value);
    vals.insert(vals.end(), a.gradient.begin(), a.gradient.end());
    vals.insert(vals.end(), a.information.begin(), a.information.end());
    entries.emplace_back(row_cases[idx].first, std::move(vals));
  }

  std::vector<double> out;
  for (int o = 3; o <= max_order; ++o) {
    if (max_order >= 5) {
      le::assemble_outer_row_model<List, 5>(m, o, xd, Hi, V, 2, out,
                                            le::marginal_determinant_information::observed, o == 5 ? 3 : 0, kappa);
    } else {
      le::assemble_outer_row_model<List, 4>(m, o, xd, Hi, V, 2, out,
                                            le::marginal_determinant_information::observed);
    }
    entries.emplace_back("outer" + std::to_string(o) + " observed", out);
  }
  if (expected && expected_outer) {
    for (int o = 3; o <= std::min(max_order, 4); ++o) {
      le::assemble_outer_row_model<List, 4>(m, o, xd, Hi, V, 2, out,
                                            le::marginal_determinant_information::expected);
      entries.emplace_back("outer" + std::to_string(o) + " expected", out);
    }
  }
  return entries;
}

template <class List>
void check_twin(const char* name, const le::row_model_spec& s, int P, const std::vector<double>& x, int max_order,
                bool expected, double bound, bool expected_outer = true) {
  const le::row_model m0 = le::build_row_model(s, P, 7);
  const le::row_model m1 = le::build_row_model(formula_twin(s), P, 7);
  const auto q0 = model_quantities<List>(m0, x, max_order, expected, expected_outer);
  const auto q1 = model_quantities<List>(m1, x, max_order, expected, expected_outer);
  REQUIRE(q0.size() == q1.size());
  for (std::size_t k = 0; k < q0.size(); ++k) {
    REQUIRE(q0[k].first == q1[k].first);
    const double err = relative_diff(q1[k].second, q0[k].second);
    std::printf("MEASURE %s %s %.3e\n", name, q0[k].first.c_str(), err);
    INFO(std::string(name), " ", q0[k].first);
    CHECK(err <= bound);
  }
}

}  // namespace formula_node_test
