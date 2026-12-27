// Shared helpers of the engine tests on hidden Markov chains of K states on the vector route (recursion_step_kind
// regime): the data and references of tools/reference/engine_regime_k_inner.py and the models on them.
//
//   y_t ~ sum_k pi_t(k) Poisson(mu_k,t), pi_t the predicted law, the chain's rows softmax with the stay entry as
//   reference (gamma_jm = log(Gamma_jj / Gamma_jm), row-major, diagonal skipped), a uniform initial law (z_1 = 0)
//   K = 3: log mu_k,t = b_k0 + b_k1 x_t + r_s; predictors 0, 1, 2 log mu_k, 3, 4 the state (z_0, z_1)
//          coordinates b00, b01, b10, b11, b20, b21, gamma (6), then r_s (one per series)
//   K = 4: log mu_k,t = b_k + r_s; predictors 0 .. 3 log mu_k, 4, 5, 6 the state
//          coordinates b0 .. b3, gamma (12), then r_s
//   K = 2 on the vector route: regime2's symmetric model (regime_common.hpp) with gamma read as a slot by both
//          transition coordinates; predictors 0, 1 log mu_k, 2 the state

#pragma once

#include "regime_common.hpp"

#include <string>
#include <vector>

namespace regime_k_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using regime_test::hex;
using regime_test::read_csv;

using poisson_mixture3 = ld::finite_mixture_distrib<ld::poisson_distrib, 3>;
using poisson_mixture4 = ld::finite_mixture_distrib<ld::poisson_distrib, 4>;
using regime3_distribs = le::hidden_chain_distrib_list<poisson_mixture3>;
using regime4_distribs = le::hidden_chain_distrib_list<poisson_mixture4>;
using poisson_chain3 = le::detail_recursion::chain_law<poisson_mixture3>;  // the laws of those lists inside the passes
using poisson_chain4 = le::detail_recursion::chain_law<poisson_mixture4>;

struct regime_data {
  std::vector<int> series;
  std::vector<double> t, x, y;
};

inline regime_data read_data(const std::string& file) {
  regime_data d;
  for (const auto& c : read_csv(file)) {
    d.series.push_back(std::stoi(c[0]));
    d.t.push_back(std::stod(c[1]));
    d.x.push_back(hex(c[2]));
    d.y.push_back(std::stod(c[3]));
  }
  return d;
}

// The chain of K states over Poisson emissions (K = 3 with a slope, K = 4 intercepts only), on the vector route
inline le::row_model_spec regime_k_spec(int K, const regime_data& d) {
  const int n = static_cast<int>(d.y.size()), S = K - 1;
  int n_series = 0;
  for (int s : d.series) n_series = std::max(n_series, s + 1);
  const std::vector<double> one(n, 1.0);
  const bool slope = K == 3;
  const int nb = slope ? 2 * K : K;
  le::row_model_spec m;
  m.n_predictors = K + S;
  m.y = d.y;
  m.n_global = nb + K * S;
  m.group = d.series, m.n_groups = n_series, m.group_width = 1;
  for (int k = 0; k < K; ++k) {
    if (slope) {
      m.design.push_back(le::design_column(k, one, 2 * k));
      m.design.push_back(le::design_column(k, d.x, 2 * k + 1));
    } else {
      m.design.push_back(le::design_column(k, one, k));
    }
  }
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_group_effect(m, k, one, 0));
  for (int k = 0; k < K; ++k) m.nodes.push_back(engine_test::link_node(k));  // values K + S + k
  if (K == 3) m.distrib_instance = le::make_row_distrib_instance(poisson_mixture3{});
  else m.distrib_instance = le::make_row_distrib_instance(poisson_mixture4{});
  m.param_value.clear();
  for (int k = 0; k < K; ++k) m.param_value.push_back(K + S + k);  // the means
  for (int k = 0; k < S; ++k) m.param_value.push_back(K + k);      // the log-ratio coordinates, fed by the state
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = K;
  for (int k = 0; k < S; ++k) r.filtered_predictors.push_back(K + k);
  for (int e = 0; e < K * S; ++e) r.step_slot.push_back(nb + e);
  return m;
}

// regime2's symmetric two-state model on the vector route: the same coordinates (b00, b01, b10, b11, gamma, r_s), gamma
// read from its slot by both transition coordinates (gamma_01 = gamma_0, gamma_10 = gamma_1)
inline le::row_model_spec regime2_vector_spec() {
  const regime_data d = read_data("engine_regime_inner_data.csv");
  le::row_model_spec m = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  const int n = static_cast<int>(m.y.size());
  const std::vector<double> one(n, 1.0);
  m.n_predictors = 3;
  m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
              le::design_column(1, d.x, 3)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};  // values 3, 4
  m.param_value = {3, 4, 2};
  auto& r = m.reduction.recursion;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = 2;
  r.step_value.clear();
  r.filtered_predictors = {2};
  r.step_slot = {4, 4};
  return m;
}

template <class List>
le::row_assembly run(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

// The reference point x, value F, gradient g and Hessian H (dense N x N) of a reference file
struct inner_reference {
  std::vector<double> x, g, H;
  double F = 0.0;
};

inline inner_reference read_inner_reference(const std::string& file, int N) {
  inner_reference r;
  r.g.assign(N, 0.0);
  r.H.assign(static_cast<std::size_t>(N) * N, 0.0);
  for (const auto& c : read_csv(file)) {
    const double v = hex(c[3]) + hex(c[4]);
    if (c[0] == "x") r.x.push_back(hex(c[3]));
    if (c[0] == "F") r.F = v;
    if (c[0] == "g") r.g[std::stoi(c[1])] = v;
    if (c[0] == "H") {
      const int i = std::stoi(c[1]), j = std::stoi(c[2]);
      r.H[static_cast<std::size_t>(i) * N + j] = r.H[static_cast<std::size_t>(j) * N + i] = v;
    }
  }
  return r;
}

}  // namespace regime_k_test

// The inner and outer passes of the chains of 3 and 4 states, from 3 or 4 to 8 linear predictors on the vector route, and
// the kernels of their lists, compiled once in test_recursion_inst_regimek*.cpp; a program that does not link those units defines
// LAPLACE_TEST_NO_EXTERN_INSTANCES.
#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES
LAPLACE_TEST_RECURSION_INNER(extern, regime_k_test::poisson_chain3)
LAPLACE_TEST_RECURSION_OUTER(extern, regime_k_test::poisson_chain3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 5)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 6)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 7)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 8)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 3)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 4)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 5)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 6)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 7)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain3, 8)
LAPLACE_TEST_RECURSION_LIST(extern, regime_k_test::regime3_distribs)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_k_test::regime3_distribs, 4)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_k_test::regime3_distribs, 5)
LAPLACE_TEST_RECURSION_INNER(extern, regime_k_test::poisson_chain4)
LAPLACE_TEST_RECURSION_OUTER(extern, regime_k_test::poisson_chain4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 5)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 6)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 7)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 8)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 4)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 5)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 6)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 7)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, regime_k_test::poisson_chain4, 8)
LAPLACE_TEST_RECURSION_LIST(extern, regime_k_test::regime4_distribs)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_k_test::regime4_distribs, 4)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, regime_k_test::regime4_distribs, 5)
#endif
