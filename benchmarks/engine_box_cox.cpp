// Timing benchmark of a response through a Box-Cox node against the plain Gaussian model
// on the same grouped data (n = 20000, 200 groups):
//
//   engine_box_cox [reps]
//
// Runs each quantity (row gradient, row observed information, outer order 4 observed, outer
// order 5 observed) reps times (default 20), reporting best and median in ms.

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using mem = le::row_model_view::mem;

namespace {

using bc_distribs = le::response_distrib_list<ld::gaussian1_distrib>;
using plain_distribs = le::distrib_list<ld::gaussian1_distrib>;

le::pointwise_node log_link_node(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log};
  return nd;
}

le::pointwise_node box_cox_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_of_data;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

le::pointwise_node box_cox_jacobian_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_log_jacobian;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

struct bench_data {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<int> group;
};

bench_data make_data(int n, int G) {
  bench_data d;
  d.x.resize(n);
  d.y.resize(n);
  d.group.resize(n);
  for (int i = 0; i < n; ++i) {
    d.x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    d.y[i] = std::exp(0.4 + 0.3 * d.x[i] + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
    d.group[i] = i % G;
  }
  return d;
}

le::row_model_spec bcg_spec(const bench_data& d, int G) {
  const int n = static_cast<int>(d.x.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 1;
  s.group = d.group;
  s.y = d.y;
  s.data_column = {d.y};
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(0, d.x, 1),
      le::design_column(1, one, 2),
      le::design_column(2, one, 3),
  };
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {log_link_node(1), box_cox_node(2, 0), box_cox_jacobian_node(2, 0)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  return s;
}

le::row_model_spec plain_spec(const bench_data& d, int G) {
  const int n = static_cast<int>(d.x.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.n_global = 3;
  s.n_groups = G;
  s.group_width = 1;
  s.group = d.group;
  s.y = d.y;
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(0, d.x, 1),
      le::design_column(1, one, 2),
  };
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {log_link_node(1)};
  s.param_value = {0, 2};
  return s;
}

template <class Fn>
void time_and_print(const char* label, const char* quantity, int reps, Fn&& fn) {
  std::vector<double> ms(reps);
  for (int k = 0; k < reps; ++k) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    Kokkos::fence();
    ms[k] = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(ms.begin(), ms.end());
  const double best = ms[0];
  const double median = (reps % 2 == 1) ? ms[reps / 2] : 0.5 * (ms[reps / 2 - 1] + ms[reps / 2]);
  std::printf("%s %s best %.3f median %.3f\n", label, quantity, best, median);
}

template <class List>
void bench_model(const le::row_model& m, const std::vector<double>& pt, int reps, const char* label) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  const int A = 2, J = 3;
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I), kappa("kappa", static_cast<std::size_t>(J) * J * J);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, A + 1 + J);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = pt[j];
  Kokkos::deep_copy(x, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < A + 1 + J; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kappa);
  for (int a = 0; a < J; ++a)
    for (int b = 0; b < J; ++b)
      for (int d = 0; d < J; ++d) hk((a * J + b) * J + d) = 0.3 / (1.0 + a + b + d);
  Kokkos::deep_copy(kappa, hk);

  le::row_assembly a;
  std::vector<double> out;
  time_and_print(label, "row_gradient", reps,
                 [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::gradient, a); });
  time_and_print(label, "row_observed", reps,
                 [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::observed_information, a); });
  time_and_print(label, "outer_order4", reps, [&]() {
    le::assemble_outer_row_model<List, 5>(m, 4, x, Hi, V, A, out,
                                          le::marginal_determinant_information::observed);
  });
  time_and_print(label, "outer_order5", reps, [&]() {
    le::assemble_outer_row_model<List, 5>(m, 5, x, Hi, V, A, out,
                                          le::marginal_determinant_information::observed, J, kappa);
  });
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 20;
  std::printf("exec %s, reps %d\n", Kokkos::DefaultExecutionSpace::name(), reps);

  const int n = 20000;
  const int G = 200;
  const bench_data d = make_data(n, G);

  const le::row_model m_bc = le::build_row_model(bcg_spec(d, G), 2);
  std::vector<double> pt_bc = {0.6, 0.35, -0.9, 0.3};
  for (int g = 0; g < G; ++g) pt_bc.push_back(0.1 * std::sin(static_cast<double>(g)));
  bench_model<bc_distribs>(m_bc, pt_bc, reps, "box_cox");

  const le::row_model m_plain = le::build_row_model(plain_spec(d, G), 2);
  std::vector<double> pt_plain = {0.6, 0.35, -0.9};
  for (int g = 0; g < G; ++g) pt_plain.push_back(0.1 * std::sin(static_cast<double>(g)));
  bench_model<plain_distribs>(m_plain, pt_plain, reps, "plain");

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_box_cox: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
