// Shared helpers of the engine tests on a latent class per group (row_reduction_kind::log_sum_exp): the data and
// references of tools/reference/engine_latent_class_reference.py and the models on them.
//
//   p2: K = 2, Poisson, log mu_k = b_k0 + b_k1 x + r_g; predictors 0 log mu_0, 1 log mu_1, 2 the weight a;
//       coordinates b00, b01, b10, b11, a, then r_g
//   p3: K = 3, Poisson, mu_0 = exp(eta_0), mu_1 = exp(eta_1), mu_2 = eta_1; predictors 0, 1 and the weights a0 (2),
//       a1 (3); coordinates b00, b01, b10, b11, a0, a1, then r_g
//   g2: K = 2, Gaussian, mu_k = b_k0 + b_k1 x + r_g, log sigma = s shared; predictors 0 mu_0, 1 mu_1, 2 s,
//       3 the weight a; coordinates b00, b01, b10, b11, s, a, then r_g

#pragma once

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "engine_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace latent_class_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

using p2_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 2>;
using p3_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 3>;
using g2_mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>;
// one list per mixture, so that no unit compiles the kernels of more than one
template <class D>
using latent_list = le::latent_class_distrib_list<D>;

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

struct latent_data {
  std::vector<int> group;
  std::vector<double> x, y;
};

inline latent_data read_data(const std::string& name) {
  latent_data d;
  for (const auto& c : read_csv("engine_latent_class_data_" + name + ".csv")) {
    d.group.push_back(std::stoi(c[0]));
    d.x.push_back(hex(c[1]));
    d.y.push_back(hex(c[2]));
  }
  return d;
}

// the model of name p2, p3 or g2 on the data d
inline le::row_model_spec latent_spec(const std::string& name, const latent_data& d) {
  const int n = static_cast<int>(d.y.size());
  int G = 0;
  for (int g : d.group) G = std::max(G, g + 1);
  const std::vector<double> one(n, 1.0);
  le::row_model_spec m;
  m.y = d.y;
  m.group = d.group, m.n_groups = G, m.group_width = 1;
  m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
              le::design_column(1, d.x, 3)};
  m.reduction.kind = le::row_reduction_kind::log_sum_exp;
  if (name == "p2") {
    m.n_predictors = 3, m.n_global = 5, m.distrib = 0, m.latent_classes = 2;
    m.design.push_back(le::design_column(2, one, 4));
    m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};  // values 3, 4
    m.distrib_instance = le::make_row_distrib_instance(p2_mixture{});
    m.param_value = {3, 4, 2};
  } else if (name == "p3") {
    m.n_predictors = 4, m.n_global = 6, m.distrib = 0, m.latent_classes = 3;
    m.design.push_back(le::design_column(2, one, 4));
    m.design.push_back(le::design_column(3, one, 5));
    m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};  // values 4, 5
    m.distrib_instance = le::make_row_distrib_instance(p3_mixture{});
    m.param_value = {4, 5, 1, 2, 3};  // mu_0, mu_1, mu_2 = eta_1, a0, a1
  } else {
    m.n_predictors = 4, m.n_global = 6, m.distrib = 0, m.latent_classes = 2;
    m.design.push_back(le::design_column(2, one, 4));
    m.design.push_back(le::design_column(3, one, 5));
    m.nodes = {engine_test::link_node(2)};  // value 4: sigma
    m.distrib_instance = le::make_row_distrib_instance(g2_mixture{});
    m.param_value = {0, 4, 1, 4, 3};  // (mu_0, sigma), (mu_1, sigma), a
  }
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  return m;
}

inline le::row_model_spec latent_reference_spec(const std::string& name) { return latent_spec(name, read_data(name)); }

// the inner reference: the point x, F, g and the dense H
struct inner_reference {
  std::vector<double> x, g, H;
  double F = 0.0;
};

inline inner_reference read_inner(const std::string& name) {
  inner_reference r;
  const auto rows = read_csv("engine_latent_class_inner_" + name + ".csv");
  for (const auto& c : rows)
    if (c[0] == "x") r.x.push_back(hex(c[3]));
  const std::size_t N = r.x.size();
  r.g.assign(N, 0.0), r.H.assign(N * N, 0.0);
  for (const auto& c : rows) {
    const int i = std::stoi(c[1]), j = std::stoi(c[2]);
    const double v = hex(c[3]) + hex(c[4]);
    if (c[0] == "F") r.F = v;
    else if (c[0] == "g") r.g[i] = v;
    else if (c[0] == "H") r.H[i * N + j] = r.H[j * N + i] = v;
  }
  return r;
}

template <class D>
le::row_assembly run(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<latent_list<D>>(m, xd, q, a);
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

// the largest |a - b| / max(1, |b|)
inline double worst_relative(const std::vector<double>& a, const std::vector<double>& b) {
  double w = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) w = std::max(w, std::abs(a[k] - b[k]) / std::max(1.0, std::abs(b[k])));
  return w;
}

}  // namespace latent_class_test

// The kernels of the latent-class list, compiled once in test_latent_class_inst_*.cpp; a program that does not link
// those units defines LAPLACE_TEST_NO_EXTERN_INSTANCES.
#define LAPLACE_TEST_LATENT_PASSES(EXT, D)                                                                       \
  EXT template void laplace::engine::detail_latent::assemble_latent<D>(                                          \
      const laplace::engine::row_model&, const D&,                                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, laplace::engine::row_quantity,  \
      const laplace::engine::row_model_view::dview&);
#define LAPLACE_TEST_LATENT_LIST(EXT, L)                                                                         \
  EXT template void laplace::engine::detail_rows::assemble_row_model_x<L>(                                      \
      const laplace::engine::row_model&, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      laplace::engine::row_quantity, laplace::engine::row_assembly&);                                           \
  EXT template void laplace::engine::assemble_row_model<L>(                                                     \
      const laplace::engine::row_model&, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      laplace::engine::row_quantity, laplace::engine::row_assembly&);                                           \
  EXT template std::vector<double> laplace::engine::row_model_start_value<L>(const laplace::engine::row_model&);
#define LAPLACE_TEST_LATENT_OUTER(EXT, D)                                                                        \
  EXT template void laplace::engine::detail_latent::outer_latent<D>(                                             \
      const laplace::engine::row_model&, const D&,                                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                 \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,           \
      const laplace::engine::row_model_view::dview&);
#define LAPLACE_TEST_LATENT_LIST_OUTER(EXT, L, O)                                                                \
  EXT template void laplace::engine::assemble_outer_row_model<L, O>(                                            \
      const laplace::engine::row_model&, int, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,           \
      std::vector<double>&, laplace::engine::marginal_determinant_information, int,                             \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                  \
      const Kokkos::View<const int*, laplace::engine::row_model_view::mem>&);
#define LAPLACE_TEST_LATENT_ALL(EXT, D)                                                                          \
  LAPLACE_TEST_LATENT_PASSES(EXT, D)                                                                             \
  LAPLACE_TEST_LATENT_OUTER(EXT, D)                                                                              \
  LAPLACE_TEST_LATENT_LIST(EXT, latent_class_test::latent_list<D>)                                               \
  LAPLACE_TEST_LATENT_LIST_OUTER(EXT, latent_class_test::latent_list<D>, 4)
#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES
LAPLACE_TEST_LATENT_ALL(extern, latent_class_test::p2_mixture)
LAPLACE_TEST_LATENT_ALL(extern, latent_class_test::p3_mixture)
LAPLACE_TEST_LATENT_ALL(extern, latent_class_test::g2_mixture)
// the row kernels of the g2 mixture (the gaussian mixture of mixture_common.hpp, the same type), which the list's
// passes reach on a model without latent classes, compiled once in test_engine_inst_gaussian_mixture*.cpp
LAPLACE_TEST_ENGINE_ROWS(extern, latent_class_test::g2_mixture, false)
LAPLACE_TEST_ENGINE_OUTER3(extern, latent_class_test::g2_mixture, false)
LAPLACE_TEST_ENGINE_OUTER_AT(extern, latent_class_test::g2_mixture, 4, observed, false)
LAPLACE_TEST_ENGINE_OUTER5(extern, latent_class_test::g2_mixture, false)
// Its outer pass of order 4 with the expected information takes nvcc half an hour, and no test runs it: a
// specialization that throws takes its place (test_engine_inst_gaussian_mixture_outer45.cpp). The unit poisson-mixture2
// of the compiled laws compiles that pass for a mixture.
template <>
void laplace::engine::assemble_outer_rows<latent_class_test::g2_mixture, 4,
                                          laplace::engine::marginal_determinant_information::expected, false, false>(
    const laplace::engine::row_model_view&, const latent_class_test::g2_mixture&,
    const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,
    const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,
    const laplace::engine::row_model_view::dview&, int,
    const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&);
LAPLACE_TEST_LATENT_LIST_OUTER(extern, latent_class_test::latent_list<latent_class_test::p2_mixture>, 5)
#endif
