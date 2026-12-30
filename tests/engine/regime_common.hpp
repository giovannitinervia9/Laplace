// Shared helpers of the engine tests on a two-state hidden Markov model (regime2 recursion step): the data and
// reference of tools/reference/engine_regime_inner.py and the model on them.
//
//   y_t ~ pi_t Poisson(mu_0,t) + (1 - pi_t) Poisson(mu_1,t), log mu_k,t = b_k0 + b_k1 x_t + r_s,
//   pi_t the predicted probability of state 0, a symmetric chain with stay probability sigma(gamma),
//   a uniform initial law (the stationary start, z_1 = 0)
//   predictors: 0 log mu_0, 1 log mu_1, 2 the state (the predicted log-odds), 3 gamma (feeds both step inputs)
//   coordinates b00, b01, b10, b11, gamma, then r_s (one per series)

#pragma once

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/recursion_model.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "engine_models.hpp"
#include "recursion_models.hpp"

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace regime_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

using poisson_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 2>;
using regime_distribs = le::hidden_chain_distrib_list<poisson_mixture>;
using poisson_chain = le::detail_recursion::chain_law<poisson_mixture>;  // the law of that list inside the passes

inline std::vector<std::vector<std::string>> read_csv(const std::string& file) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<std::vector<std::string>> rows;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f;
    std::vector<std::string> c;
    while (std::getline(ss, f, ',')) c.push_back(f);
    rows.push_back(c);
  }
  return rows;
}

inline double hex(const std::string& s) { return std::strtod(s.c_str(), nullptr); }

// the model on series of the data file (series, t, x, y)
inline le::row_model_spec regime_spec(const std::vector<int>& series, const std::vector<double>& t,
                                      const std::vector<double>& x, const std::vector<double>& y) {
  const int n = static_cast<int>(y.size());
  int S = 0;
  for (int s : series) S = std::max(S, s + 1);
  const std::vector<double> one(n, 1.0);
  le::row_model_spec m;
  m.n_predictors = 4;
  m.y = y;
  m.n_global = 5;
  m.group = series, m.n_groups = S, m.group_width = 1;
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, x, 3), le::design_column(3, one, 4)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};  // values 4, 5
  m.distrib_instance = le::make_row_distrib_instance(poisson_mixture{});
  m.param_value = {4, 5, 2};  // mu_0, mu_1, the log-ratio coordinate fed by the state's predictor
  m.reduction.kind = le::row_reduction_kind::recursion;
  m.reduction.recursion.series = series;
  m.reduction.recursion.order = t;
  m.reduction.recursion.step = static_cast<int>(le::recursion_step_kind::regime2);
  m.reduction.recursion.state_predictor = 2;
  m.reduction.recursion.step_value = {3, 3};  // gamma_0 = gamma_1: a symmetric chain
  return m;
}

inline le::row_model_spec regime_reference_spec() {
  std::vector<int> series;
  std::vector<double> t, x, y;
  for (const auto& c : read_csv("engine_regime_inner_data.csv")) {
    series.push_back(std::stoi(c[0]));
    t.push_back(std::stod(c[1]));
    x.push_back(hex(c[2]));
    y.push_back(std::stod(c[3]));
  }
  return regime_spec(series, t, x, y);
}

// a template for the reason given at engine_test::run()
template <class List = regime_distribs>
le::row_assembly run(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

inline std::vector<double> dense_information(const le::row_model& m, const le::row_assembly& a) {
  const int N = m.n_coordinates();
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    H[static_cast<std::size_t>(r) * N + c] += a.information[q];
    if (r != c) H[static_cast<std::size_t>(c) * N + r] += a.information[q];
  }
  return H;
}

}  // namespace regime_test

// The recursion passes of the two-state chain and the criterion kernels of its list, compiled once in
// test_recursion_inst_regime2_*.cpp (see recursion_instances.hpp); a program that does not link those units
// defines LAPLACE_TEST_NO_EXTERN_INSTANCES.
#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES
// regime_test::poisson_mixture compiles the vector route up to 5 linear predictors for the wide regime tests.
template <>
inline constexpr int laplace::engine::recursion_max_predictors<regime_test::poisson_mixture> = 5;

LAPLACE_TEST_RECURSION_INNER(extern, regime_test::poisson_chain)
LAPLACE_TEST_RECURSION_OUTER(extern, regime_test::poisson_chain)
LAPLACE_TEST_RECURSION_INNER_AT(extern, regime_test::poisson_chain, 2)
LAPLACE_TEST_RECURSION_INNER_AT(extern, regime_test::poisson_chain, 3)
LAPLACE_TEST_RECURSION_INNER_AT(extern, regime_test::poisson_chain, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_test::poisson_chain, 2)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_test::poisson_chain, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_test::poisson_chain, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_test::poisson_chain, 5)
LAPLACE_TEST_RECURSION_OUTER_AT(extern, regime_test::poisson_chain, 2)
LAPLACE_TEST_RECURSION_OUTER_AT(extern, regime_test::poisson_chain, 3)
LAPLACE_TEST_RECURSION_OUTER_AT(extern, regime_test::poisson_chain, 4)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_test::poisson_chain, 2)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_test::poisson_chain, 3)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_test::poisson_chain, 4)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_test::poisson_chain, 5)
LAPLACE_TEST_RECURSION_LIST(extern, regime_test::regime_distribs)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_test::regime_distribs, 4)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_test::regime_distribs, 5)
#endif
