// The vector-unit passes keep the derivatives of the matrix from one unit to the next while its
// parameters do not change: each pass on n units against the sum of n models of one unit, where
// nothing can be kept, with a correlation shared by all units, by runs of units and by none.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>

#include "copula_instances.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
using copula_test_inst::copula_law;
using copula_test_inst::corr;
using copula_test_inst::scaled_gaussian;
using mem = le::row_model_view::mem;

constexpr int d = 3, P = 9, n = 60;

scaled_gaussian make_scaled() { return scaled_gaussian(laplace::pdmat::unit_diagonal_scaled_pdmat<corr>(corr(d))); }

// Units first .. first + count - 1; z multiplies the last coordinate in the last parameter of the matrix.
le::row_model make_model(const std::vector<double>& y, const std::vector<double>& x, const std::vector<double>& z,
                         bool links, int first, int count) {
  const auto part = [&](const std::vector<double>& v, int width) {
    return std::vector<double>(v.begin() + first * width, v.begin() + (first + count) * width);
  };
  const std::vector<double> one(static_cast<std::size_t>(count), 1.0);
  le::row_model_spec s;
  s.n_predictors = P;
  s.response_dimension = d;
  s.y = part(y, d);
  s.n_global = P + 2;
  for (int k = 0; k < P; ++k) {
    s.design.push_back(le::design_column(k, one, k));
    s.param_value.push_back(k);
  }
  s.design.push_back(le::design_column(0, part(x, 1), P));
  s.design.push_back(le::design_column(P - 1, part(z, 1), P + 1));
  if (links) {
    for (int k = 1; k <= 5; ++k) {
      le::pointwise_node nd;
      nd.kind = le::pointwise_node_kind::link;
      nd.input[0] = k;
      nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
      s.nodes.push_back(nd);
      s.param_value[static_cast<std::size_t>(k)] = P + k - 1;
    }
  }
  return le::build_row_model(s, P);
}

template <class Run>
std::vector<double> run_pass(std::size_t size, Run&& run) {
  le::row_model_view::dview acc("acc", size);
  run(acc);
  Kokkos::fence();
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  return std::vector<double>(h.data(), h.data() + size);
}

template <class Law>
void check_passes(const char* name, const Law& law, const std::vector<double>& y, bool links) {
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> ud(-0.3, 0.3);
  std::vector<double> x(n), shared(n, 1.0), runs(n), each(n);
  for (int i = 0; i < n; ++i) {
    x[i] = ud(rng);
    runs[i] = 0.5 * (i / 7 % 3);
    each[i] = ud(rng);
  }
  const int N = P + 2;
  for (const auto& [label, z] : {std::pair{"shared", shared}, std::pair{"by runs", runs}, std::pair{"by unit", each}}) {
    const le::row_model whole = make_model(y, x, z, links, 0, n);
    const int I = whole.view.information_size;
    std::vector<le::row_model> single;
    for (int i = 0; i < n; ++i) single.push_back(make_model(y, x, z, links, i, 1));
    REQUIRE(single[0].view.information_size == I);
    Kokkos::View<double*, mem> Hi("Hi", I), point("x", N);
    Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 2);
    const auto fill = [&](const auto& v) {
      auto h = Kokkos::create_mirror_view(v);
      for (std::size_t j = 0; j < h.span(); ++j) h.data()[j] = ud(rng);
      Kokkos::deep_copy(v, h);
    };
    double worst = 0.0;
    // the slots of the buffer serve passes of different order at different points, in turn
    for (int round = 0; round < 2; ++round) {
      fill(Hi);
      fill(point);
      fill(V);
      const auto compare = [&](std::size_t size, auto&& pass) {
        const std::vector<double> a = run_pass(size, [&](const auto& acc) { pass(whole.view, acc); });
        const std::vector<double> b = run_pass(size, [&](const auto& acc) {
          for (const le::row_model& m : single) pass(m.view, acc);
        });
        double diff = 0.0, scale = 0.0;
        for (std::size_t j = 0; j < size; ++j) {
          REQUIRE(std::isfinite(b[j]));
          diff = std::max(diff, std::abs(a[j] - b[j]));
          scale = std::max(scale, std::abs(b[j]));
        }
        worst = std::max(worst, diff / scale);
      };
      using le::row_quantity;
      compare(1, [&](const auto& M, const auto& a) { le::assemble_vector_rows<Law, row_quantity::value>(M, law, point, a); });
      compare(1 + N, [&](const auto& M, const auto& a) {
        le::assemble_vector_rows<Law, row_quantity::gradient>(M, law, point, a);
      });
      compare(1 + N + I, [&](const auto& M, const auto& a) {
        le::assemble_vector_rows<Law, row_quantity::observed_information>(M, law, point, a);
      });
      if constexpr (laplace::distrib::mv_unit_has_expected_info<Law>) {
        compare(1 + N + I, [&](const auto& M, const auto& a) {
          le::assemble_vector_rows<Law, row_quantity::expected_information>(M, law, point, a);
        });
      }
      compare(le::outer_pass_layout{N, 0, I}.size(3), [&](const auto& M, const auto& a) {
        le::assemble_vector_outer_rows<Law, 3>(M, law, point, Hi, V, 0, a);
      });
      compare(le::outer_pass_layout{N, 2, I}.size(4), [&](const auto& M, const auto& a) {
        le::assemble_vector_outer_rows<Law, 4>(M, law, point, Hi, V, 2, a);
      });
    }
    MESSAGE(std::string(name), ", correlation ", std::string(label), ": ", worst);
    CHECK(worst <= 3e-15);
  }
}

}  // namespace

TEST_CASE("engine vector table reuse: every pass equals the sum over models of one unit") {
  std::mt19937_64 rng(3);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> y(static_cast<std::size_t>(n) * d);
  for (double& v : y) v = nd(rng);
  check_passes("Gaussian D R D", make_scaled(), y, false);
  for (int i = 0; i < n; ++i)
    for (int k = 1; k < d; ++k) y[static_cast<std::size_t>(i * d + k)] = std::exp(0.5 * y[static_cast<std::size_t>(i * d + k)]);
  check_passes("copula", copula_law(corr(d), {0, 1, 2}), y, true);
}

TEST_CASE("engine vector table reuse: a pass that does not fit in memory names the size of the response") {
  std::vector<double> y(static_cast<std::size_t>(n) * d, 0.1), x(n, 0.1);
  le::row_model m = make_model(y, x, x, false, 0, n);
  m.view.scratch_memory_limit = 1000;
  const scaled_gaussian law = make_scaled();
  Kokkos::View<double*, mem> point("x", P + 2);
  std::string what;
  try {
    le::row_model_view::dview acc("acc", 1 + P + 2);
    le::assemble_vector_rows<scaled_gaussian, le::row_quantity::gradient>(m.view, law, point, acc);
  } catch (const std::invalid_argument& e) {
    what = e.what();
  }
  CHECK(what.find("response of dimension 3, 9 parameters") != std::string::npos);
}
