// Timing and value-comparison benchmark of latent-class per-group models (row_reduction_kind::log_sum_exp):
// p2, p3, g2, g3, k5.
//
//   engine_latent_class [--groups=2000] [--units=10] [--reps=10] [--values]
//
// In timing mode (default), builds each model on simulated data (skipping any that build_row_model refuses) and
// times value, gradient, observed information, and outer passes of order 3 and order 4 with 2 and 4 directions, reporting
// model,quantity,min,median in milliseconds. With --values, prints exact %a values of every inner and outer object
// for p2, p3 and g2 across 20 points on 5 groups of 6 units.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using mem = le::row_model_view::mem;

namespace {

using p2_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 2>;
using p3_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 3>;
using g2_mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>;
using g3_mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 3>;
using k5_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 5>;

template <class D>
using latent_list = le::latent_class_distrib_list<D>;

le::pointwise_node log_link_node(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log};
  nd.input[0] = input;
  return nd;
}

struct timing {
  double best_ms = 0.0;
  double median_ms = 0.0;
};

template <class Fn>
timing measure(int reps, Fn&& fn) {
  fn();
  Kokkos::fence();
  std::vector<double> ms(static_cast<std::size_t>(reps));
  for (int k = 0; k < reps; ++k) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    Kokkos::fence();
    ms[static_cast<std::size_t>(k)] =
        1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(ms.begin(), ms.end());
  const double best = ms[0];
  const double median =
      (reps % 2 == 1)
          ? ms[static_cast<std::size_t>(reps / 2)]
          : 0.5 * (ms[static_cast<std::size_t>(reps / 2 - 1)] + ms[static_cast<std::size_t>(reps / 2)]);
  return {best, median};
}

struct sim_data {
  std::vector<int> group;
  std::vector<double> x, y;
};

sim_data simulate_model(const std::string& name, int n_groups, int units_per_group, std::mt19937_64& rng) {
  sim_data d;
  const int n = n_groups * units_per_group;
  d.group.reserve(static_cast<std::size_t>(n));
  d.x.reserve(static_cast<std::size_t>(n));
  d.y.reserve(static_cast<std::size_t>(n));
  std::normal_distribution<double> z01(0.0, 1.0);
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  for (int g = 0; g < n_groups; ++g) {
    const double rg = 0.3 * z01(rng);
    if (name == "p2") {
      const int k = u01(rng) < 0.5 ? 0 : 1;
      const double b0 = k == 0 ? 0.2 : 1.5;
      const double b1 = 0.3;
      for (int u = 0; u < units_per_group; ++u) {
        const double x = 0.5 * z01(rng);
        std::poisson_distribution<int> pd(std::exp(b0 + b1 * x + rg));
        d.group.push_back(g), d.x.push_back(x), d.y.push_back(static_cast<double>(pd(rng)));
      }
    } else if (name == "p3") {
      const double r = u01(rng);
      const int k = r < 0.33 ? 0 : (r < 0.66 ? 1 : 2);
      for (int u = 0; u < units_per_group; ++u) {
        const double x = 0.5 * z01(rng);
        const double e0 = 0.2 + 0.35 * x + rg;
        const double e1 = 2.5 + 0.15 * x + rg;
        const double mu = k == 0 ? std::exp(e0) : (k == 1 ? std::exp(e1) : std::max(0.2, e1));
        std::poisson_distribution<int> pd(mu);
        d.group.push_back(g), d.x.push_back(x), d.y.push_back(static_cast<double>(pd(rng)));
      }
    } else if (name == "g2") {
      const int k = u01(rng) < 0.5 ? 0 : 1;
      const double b0 = k == 0 ? 0.1 : 1.8;
      const double b1 = k == 0 ? 0.9 : -0.4;
      for (int u = 0; u < units_per_group; ++u) {
        const double x = z01(rng);
        d.group.push_back(g), d.x.push_back(x), d.y.push_back(b0 + b1 * x + rg + 0.7 * z01(rng));
      }
    } else if (name == "g3") {
      const double r = u01(rng);
      const int k = r < 0.33 ? 0 : (r < 0.66 ? 1 : 2);
      const double b0[3] = {-0.4, 0.5, 1.3};
      const double b1[3] = {0.7, -0.3, 0.25};
      const double sg[3] = {0.65, 0.8, 0.7};
      for (int u = 0; u < units_per_group; ++u) {
        const double x = z01(rng);
        d.group.push_back(g), d.x.push_back(x), d.y.push_back(b0[k] + b1[k] * x + rg + sg[k] * z01(rng));
      }
    } else {
      const int k = std::min(4, static_cast<int>(u01(rng) * 5.0));
      const double b[5] = {0.1, 0.55, 0.95, 1.35, 1.7};
      for (int u = 0; u < units_per_group; ++u) {
        const double x = z01(rng);
        std::poisson_distribution<int> pd(std::exp(b[k] + rg));
        d.group.push_back(g), d.x.push_back(x), d.y.push_back(static_cast<double>(pd(rng)));
      }
    }
  }
  return d;
}

le::row_model_spec make_spec(const std::string& name, const sim_data& d, int n_groups, std::vector<double>& centre) {
  const int n = static_cast<int>(d.y.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec m;
  m.y = d.y;
  m.group = d.group, m.n_groups = n_groups, m.group_width = 1;
  m.reduction.kind = le::row_reduction_kind::log_sum_exp;
  if (name == "p2") {
    m.n_predictors = 3, m.n_global = 5, m.distrib = 0, m.latent_classes = 2;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
                le::design_column(1, d.x, 3), le::design_column(2, one, 4),
                le::design_group_effect(m, 0, one, 0), le::design_group_effect(m, 1, one, 0)};
    m.nodes = {log_link_node(0), log_link_node(1)};
    m.distrib_instance = le::make_row_distrib_instance(p2_mixture{});
    m.param_value = {3, 4, 2};
    centre = {0.15, 0.3, 1.5, 0.25, 0.2};
  } else if (name == "p3") {
    m.n_predictors = 4, m.n_global = 6, m.distrib = 0, m.latent_classes = 3;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
                le::design_column(1, d.x, 3), le::design_column(2, one, 4), le::design_column(3, one, 5),
                le::design_group_effect(m, 0, one, 0), le::design_group_effect(m, 1, one, 0)};
    m.nodes = {log_link_node(0), log_link_node(1)};
    m.distrib_instance = le::make_row_distrib_instance(p3_mixture{});
    m.param_value = {4, 5, 1, 2, 3};
    centre = {0.2, 0.35, 3.0, 0.15, 0.3, -0.2};
  } else if (name == "g2") {
    m.n_predictors = 4, m.n_global = 6, m.distrib = 0, m.latent_classes = 2;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
                le::design_column(1, d.x, 3), le::design_column(2, one, 4), le::design_column(3, one, 5),
                le::design_group_effect(m, 0, one, 0), le::design_group_effect(m, 1, one, 0)};
    m.nodes = {log_link_node(2)};
    m.distrib_instance = le::make_row_distrib_instance(g2_mixture{});
    m.param_value = {0, 4, 1, 4, 3};
    centre = {0.1, 0.9, 1.8, -0.4, -0.3, 0.2};
  } else if (name == "g3") {
    m.n_predictors = 8, m.n_global = 11, m.distrib = 0, m.latent_classes = 3;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 6),
                le::design_column(2, one, 2), le::design_column(2, d.x, 3), le::design_column(3, one, 7),
                le::design_column(4, one, 4), le::design_column(4, d.x, 5), le::design_column(5, one, 8),
                le::design_column(6, one, 9), le::design_column(7, one, 10),
                le::design_group_effect(m, 0, one, 0), le::design_group_effect(m, 2, one, 0),
                le::design_group_effect(m, 4, one, 0)};
    m.nodes = {log_link_node(1), log_link_node(3), log_link_node(5)};
    m.distrib_instance = le::make_row_distrib_instance(g3_mixture{});
    m.param_value = {0, 8, 2, 9, 4, 10, 6, 7};
    centre = {-0.4, 0.7, 0.5, -0.3, 1.3, 0.25, -0.4, -0.2, -0.35, 0.15, -0.25};
  } else {
    m.n_predictors = 9, m.n_global = 9, m.distrib = 0, m.latent_classes = 5;
    for (int k = 0; k < 5; ++k) {
      m.design.push_back(le::design_column(k, one, k));
      m.design.push_back(le::design_group_effect(m, k, one, 0));
      m.nodes.push_back(log_link_node(k));
    }
    for (int j = 0; j < 4; ++j) m.design.push_back(le::design_column(5 + j, one, 5 + j));
    m.distrib_instance = le::make_row_distrib_instance(k5_mixture{});
    m.param_value = {9, 10, 11, 12, 13, 5, 6, 7, 8};
    centre = {0.1, 0.55, 0.95, 1.35, 1.7, 0.2, -0.1, 0.3, -0.25};
  }
  centre.resize(static_cast<std::size_t>(m.n_global + n_groups), 0.0);
  return m;
}

Kokkos::View<double*, mem> make_diag_hi(const le::row_model& m) {
  const std::size_t info_size = m.information_row.size();
  Kokkos::View<double*, mem> hi("Hi", info_size);
  auto h = Kokkos::create_mirror_view(hi);
  for (std::size_t q = 0; q < info_size; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    h(q) = r == c ? (0.5 + 0.1 * static_cast<double>(r % 5)) : 0.0;
  }
  Kokkos::deep_copy(hi, h);
  return hi;
}

Kokkos::View<double**, Kokkos::LayoutLeft, mem> make_directions(int N, int A) {
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, std::max(A, 1));
  auto h = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int s = 0; s < N; ++s) h(s, a) = std::cos(1.0 + static_cast<double>(s * (a + 1)));
  Kokkos::deep_copy(V, h);
  return V;
}

template <class D>
void bench_model(const char* name, int n_groups, int units_per_group, int reps, std::mt19937_64& rng) {
  const sim_data d = simulate_model(name, n_groups, units_per_group, rng);
  std::vector<double> centre;
  const le::row_model_spec spec = make_spec(name, d, n_groups, centre);
  le::row_model m;
  try {
    m = le::build_row_model(spec, D::n_params);
  } catch (const std::exception& e) {
    std::printf("%s,refused,%s\n", name, e.what());
    return;
  }
  const int N = m.n_coordinates();
  Kokkos::View<double*, mem> xd("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = centre[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);

  const auto Hi = make_diag_hi(m);
  const auto V1 = make_directions(N, 1);
  const auto V2 = make_directions(N, 2);
  const auto V4 = make_directions(N, 4);

  le::row_assembly a;
  std::vector<double> out;
  const auto report = [&](const char* qty, const timing& t) {
    std::printf("%s,%s,%.6f,%.6f\n", name, qty, t.best_ms, t.median_ms);
  };
  report("value", measure(reps, [&]() { le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::value, a); }));
  report("gradient", measure(reps, [&]() { le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::gradient, a); }));
  report("observed_information",
         measure(reps, [&]() { le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::observed_information, a); }));
  report("outer_3", measure(reps, [&]() { le::assemble_outer_row_model<latent_list<D>>(m, 3, xd, Hi, V1, 0, out); }));
  report("outer_4_2", measure(reps, [&]() { le::assemble_outer_row_model<latent_list<D>>(m, 4, xd, Hi, V2, 2, out); }));
  report("outer_4_4", measure(reps, [&]() { le::assemble_outer_row_model<latent_list<D>>(m, 4, xd, Hi, V4, 4, out); }));
}

template <class D>
void dump_values(const char* name, std::mt19937_64& data_rng, std::mt19937_64& pt_rng) {
  constexpr int n_groups = 5, units_per_group = 6;
  const sim_data d = simulate_model(name, n_groups, units_per_group, data_rng);
  std::vector<double> centre;
  const le::row_model_spec spec = make_spec(name, d, n_groups, centre);
  const le::row_model m = le::build_row_model(spec, D::n_params);
  const int N = m.n_coordinates();
  const auto Hi = make_diag_hi(m);
  const auto V1 = make_directions(N, 1);
  const auto V2 = make_directions(N, 2);
  const auto V4 = make_directions(N, 4);
  std::normal_distribution<double> z01(0.0, 1.0);

  Kokkos::View<double*, mem> xd("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(xd);
  le::row_assembly a;
  std::vector<double> out;

  for (int pt = 0; pt < 20; ++pt) {
    for (int j = 0; j < N; ++j) hx(j) = centre[static_cast<std::size_t>(j)] + 0.3 * z01(pt_rng);
    Kokkos::deep_copy(xd, hx);

    le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::value, a);
    std::printf("%s,%d,value,0,%a\n", name, pt, a.value);

    le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::gradient, a);
    for (std::size_t j = 0; j < a.gradient.size(); ++j)
      std::printf("%s,%d,gradient,%zu,%a\n", name, pt, j, a.gradient[j]);

    le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::observed_information, a);
    for (std::size_t j = 0; j < a.information.size(); ++j)
      std::printf("%s,%d,observed_information,%zu,%a\n", name, pt, j, a.information[j]);

    le::assemble_row_model<latent_list<D>>(m, xd, le::row_quantity::complete_data_information, a);
    for (std::size_t j = 0; j < a.information.size(); ++j)
      std::printf("%s,%d,complete_data_information,%zu,%a\n", name, pt, j, a.information[j]);

    le::assemble_outer_row_model<latent_list<D>>(m, 3, xd, Hi, V1, 0, out);
    for (std::size_t j = 0; j < out.size(); ++j) std::printf("%s,%d,outer0,%zu,%a\n", name, pt, j, out[j]);

    le::assemble_outer_row_model<latent_list<D>>(m, 4, xd, Hi, V1, 1, out);
    for (std::size_t j = 0; j < out.size(); ++j) std::printf("%s,%d,outer1,%zu,%a\n", name, pt, j, out[j]);

    le::assemble_outer_row_model<latent_list<D>>(m, 4, xd, Hi, V2, 2, out);
    for (std::size_t j = 0; j < out.size(); ++j) std::printf("%s,%d,outer2,%zu,%a\n", name, pt, j, out[j]);

    le::assemble_outer_row_model<latent_list<D>>(m, 4, xd, Hi, V4, 4, out);
    for (std::size_t j = 0; j < out.size(); ++j) std::printf("%s,%d,outer4,%zu,%a\n", name, pt, j, out[j]);
  }
}

int run(int argc, char** argv) {
  int groups = 2000;
  int units = 10;
  int reps = 10;
  bool values = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--groups=", 9) == 0) groups = std::max(1, std::atoi(argv[i] + 9));
    else if (std::strncmp(argv[i], "--units=", 8) == 0) units = std::max(1, std::atoi(argv[i] + 8));
    else if (std::strncmp(argv[i], "--reps=", 7) == 0) reps = std::max(1, std::atoi(argv[i] + 7));
    else if (std::strcmp(argv[i], "--values") == 0) values = true;
  }

  std::mt19937_64 data_rng(5);
  if (values) {
    std::mt19937_64 pt_rng(7);
    std::printf("model,point,object,index,value\n");
    dump_values<p2_mixture>("p2", data_rng, pt_rng);
    dump_values<p3_mixture>("p3", data_rng, pt_rng);
    dump_values<g2_mixture>("g2", data_rng, pt_rng);
    return 0;
  }

  std::printf("model,quantity,min,median\n");
  bench_model<p2_mixture>("p2", groups, units, reps, data_rng);
  bench_model<p3_mixture>("p3", groups, units, reps, data_rng);
  bench_model<g2_mixture>("g2", groups, units, reps, data_rng);
  bench_model<g3_mixture>("g3", groups, units, reps, data_rng);
  bench_model<k5_mixture>("k5", groups, units, reps, data_rng);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_latent_class: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
