// Timing and dump benchmark of the inner and outer passes of hidden Markov chains
// (recursion_step_kind::regime) with K = 2, 3, 4 states over Poisson emissions:
//
//   engine_regime [--reps=5] [--series=5] [--units=40] [--directions=a,b,...] [--columns=0] [--dump]
//
// Calls assemble_recursive_vector_at<D, E> and vector_outer_recursive_at<D, E> directly at
// E = 2 K - 1 linear predictors. In timing mode (default), runs each pass once untimed and
// reps times timed, printing K,quantity,min_ms,median_ms. With --dump, runs on 5 series of
// 12 units and prints every entry of the accumulator in hexadecimal floating point:
// K,quantity,index,value. --columns=J adds J explanatory variables to each state's mean.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using mem = le::row_model_view::mem;

template <int K>
using mixture = ld::finite_mixture_distrib<ld::poisson_distrib, K>;

namespace {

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

le::pointwise_node link_node(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log};
  return nd;
}

template <int K>
le::row_model_spec make_spec(int n_series, int n_units, int n_columns, std::vector<double>& x_point) {
  constexpr int S = K - 1;
  constexpr double b_true[4] = {0.2, 1.2, 2.0, 2.8};
  std::mt19937_64 rng(5);
  auto unif = [&]() { return (static_cast<double>(rng() >> 11) + 0.5) * (1.0 / 9007199254740992.0); };
  auto norm = [&]() { return std::sqrt(-2.0 * std::log(unif())) * std::cos(6.283185307179586 * unif()); };
  auto draw_poisson = [&](double lam) {
    const double u = unif();
    double p = std::exp(-lam);
    double cdf = p;
    int k = 0;
    while (u > cdf && k < 100000) {
      ++k;
      p *= lam / static_cast<double>(k);
      cdf += p;
    }
    return static_cast<double>(k);
  };

  const int n = n_series * n_units;
  std::vector<int> series;
  std::vector<double> order, y;
  series.reserve(static_cast<std::size_t>(n));
  order.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));

  for (int s = 0; s < n_series; ++s) {
    const double rs = 0.2 * norm();
    int state = static_cast<int>(rng() % static_cast<std::uint64_t>(K));
    for (int t = 0; t < n_units; ++t) {
      series.push_back(s);
      order.push_back(static_cast<double>(t));
      y.push_back(draw_poisson(std::exp(b_true[state] + rs)));
      if (unif() >= 0.9) {
        const int step = 1 + static_cast<int>(rng() % static_cast<std::uint64_t>(K - 1));
        state = (state + step) % K;
      }
    }
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec m;
  m.n_predictors = K + S;
  m.y = std::move(y);
  m.n_global = K + K * S + K * n_columns;
  m.group = series;
  m.n_groups = n_series;
  m.group_width = 1;
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_column(k, one, k));
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_group_effect(m, k, one, 0));
  for (int j = 0; j < K * n_columns; ++j) {
    std::vector<double> values(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) values[static_cast<std::size_t>(i)] = std::sin(0.7 * i * (j + 1));
    m.design.push_back(le::design_column(j % K, values, K + K * S + j));
  }
  for (int k = 0; k < K; ++k) m.nodes.push_back(link_node(k));  // values K + S + k
  m.distrib_instance = le::make_row_distrib_instance(mixture<K>{});
  m.param_value.clear();
  for (int k = 0; k < K; ++k) m.param_value.push_back(K + S + k);  // the means
  for (int k = 0; k < S; ++k) m.param_value.push_back(K + k);      // the log-ratio coordinates
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = std::move(series);
  r.order = std::move(order);
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = K;
  for (int k = 0; k < S; ++k) r.filtered_predictors.push_back(K + k);
  for (int e = 0; e < K * S; ++e) r.step_slot.push_back(K + e);

  x_point.resize(static_cast<std::size_t>(m.n_global + n_series));
  for (int k = 0; k < K; ++k) x_point[static_cast<std::size_t>(k)] = b_true[k];
  const double gamma = std::log(0.9 * static_cast<double>(K - 1) / 0.1);
  for (int e = 0; e < K * S; ++e) x_point[static_cast<std::size_t>(K + e)] = gamma;
  for (int s = 0; s < n_series; ++s)
    x_point[static_cast<std::size_t>(m.n_global + s)] = 0.1 * std::cos(static_cast<double>(s));

  return m;
}

Kokkos::View<double*, mem> make_hi(int info_size) {
  Kokkos::View<double*, mem> hi("Hi", static_cast<std::size_t>(info_size));
  auto h = Kokkos::create_mirror_view(hi);
  for (int q = 0; q < info_size; ++q) h(q) = 0.01 / static_cast<double>(1 + q % 97);
  Kokkos::deep_copy(hi, h);
  return hi;
}

Kokkos::View<double**, Kokkos::LayoutLeft, mem> make_directions(int N, int A) {
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, std::max(A, 1));
  auto hV = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c)
      hV(c, a) = std::cos(1.0 + 0.3 * static_cast<double>(c) * static_cast<double>(a + 1));
  Kokkos::deep_copy(V, hV);
  return V;
}

void dump_acc(int K, const std::string& qty, const le::row_model_view::dview& acc) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  for (std::size_t idx = 0; idx < h.extent(0); ++idx)
    std::printf("%d,%s,%zu,%a\n", K, qty.c_str(), idx, h(idx));
}

template <int K>
void run_state_count(int n_series, int n_units, int n_columns, int reps, const std::vector<int>& directions,
                     bool dump) {
  constexpr int E = 2 * K - 1;
  using D = mixture<K>;
  const D instance{};

  std::vector<double> x_host;
  const le::row_model_spec spec = make_spec<K>(n_series, n_units, n_columns, x_host);
  const le::row_model m = le::build_row_model(spec, D::n_params);
  const int N = m.n_coordinates();
  const int info_size = m.view.information_size;

  Kokkos::View<double*, mem> x("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = x_host[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(x, hx);

  const auto Hi = make_hi(info_size);

  struct inner_case {
    const char* name;
    le::row_quantity q;
    int size;
  };
  const inner_case inner_cases[3] = {
      {"value", le::row_quantity::value, 1},
      {"gradient", le::row_quantity::gradient, 1 + N},
      {"information", le::row_quantity::observed_information, 1 + N + info_size},
  };

  for (const auto& ic : inner_cases) {
    le::row_model_view::dview acc("acc_inner", static_cast<std::size_t>(ic.size));
    if (dump) {
      Kokkos::deep_copy(acc, 0.0);
      le::detail_recursion::assemble_recursive_vector_at<D, E>(m, instance, x, ic.q, acc);
      Kokkos::fence();
      dump_acc(K, ic.name, acc);
    } else {
      const timing t = measure(reps, [&]() {
        Kokkos::deep_copy(acc, 0.0);
        le::detail_recursion::assemble_recursive_vector_at<D, E>(m, instance, x, ic.q, acc);
      });
      std::printf("%d,%s,%.6f,%.6f\n", K, ic.name, t.best_ms, t.median_ms);
      std::fflush(stdout);
    }
  }

  for (int A : directions) {
    const std::string qty = "outer" + std::to_string(A);
    const auto V = make_directions(N, A);
    const le::outer_pass_layout lo{N, A, info_size};
    const int total = lo.size(A > 0 ? 4 : 3);
    le::row_model_view::dview acc("acc_outer", static_cast<std::size_t>(total));
    if (dump) {
      Kokkos::deep_copy(acc, 0.0);
      le::detail_recursion::vector_outer_recursive_at<D, E>(m, instance, x, Hi, V, A, acc);
      Kokkos::fence();
      dump_acc(K, qty, acc);
    } else {
      const timing t = measure(reps, [&]() {
        Kokkos::deep_copy(acc, 0.0);
        le::detail_recursion::vector_outer_recursive_at<D, E>(m, instance, x, Hi, V, A, acc);
      });
      std::printf("%d,%s,%.6f,%.6f\n", K, qty.c_str(), t.best_ms, t.median_ms);
      std::fflush(stdout);
    }
  }
}

int parse_int(const std::string& val, const std::string& opt, int min_val) {
  if (val.empty()) throw std::invalid_argument("missing integer value for " + opt);
  char* end = nullptr;
  const long v = std::strtol(val.c_str(), &end, 10);
  if (end == val.c_str() || *end != '\0' || v < min_val)
    throw std::invalid_argument("invalid value for " + opt + ": " + val);
  return static_cast<int>(v);
}

int run(int argc, char** argv) {
  int reps = 5;
  int n_series = 5;
  int n_units = 40;
  int n_columns = 0;
  bool set_units = false;
  bool dump = false;
  std::vector<int> directions = {0, 1, 2, 3, 4};

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--dump") {
      dump = true;
    } else if (arg.rfind("--reps=", 0) == 0) {
      reps = parse_int(arg.substr(7), "--reps", 1);
    } else if (arg.rfind("--series=", 0) == 0) {
      n_series = parse_int(arg.substr(9), "--series", 1);
    } else if (arg.rfind("--units=", 0) == 0) {
      n_units = parse_int(arg.substr(8), "--units", 1);
      set_units = true;
    } else if (arg.rfind("--columns=", 0) == 0) {
      n_columns = parse_int(arg.substr(10), "--columns", 0);
    } else if (arg.rfind("--directions=", 0) == 0) {
      const std::string list = arg.substr(13);
      if (list.empty()) throw std::invalid_argument("missing value for --directions");
      directions.clear();
      std::size_t pos = 0;
      while (pos <= list.size()) {
        const std::size_t comma = list.find(',', pos);
        const std::string item =
            comma == std::string::npos ? list.substr(pos) : list.substr(pos, comma - pos);
        directions.push_back(parse_int(item, "--directions", 0));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else {
      throw std::invalid_argument("unknown option: " + arg);
    }
  }

  if (dump) {
    if (!set_units) n_units = 12;
    std::printf("K,quantity,index,value\n");
  } else {
    std::printf("K,quantity,min_ms,median_ms\n");
  }

  run_state_count<2>(n_series, n_units, n_columns, reps, directions, dump);
  run_state_count<3>(n_series, n_units, n_columns, reps, directions, dump);
  run_state_count<4>(n_series, n_units, n_columns, reps, directions, dump);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_regime: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
