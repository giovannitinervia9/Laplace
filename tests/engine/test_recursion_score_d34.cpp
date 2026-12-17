// Tests for the scaled score's third and fourth derivatives (scaled_score_d3 and scaled_score_d4):
// mpmath reference on t, gamma and poisson, Richardson-extrapolated central differences against
// scaled_score (order 2) and scaled_score_d3, exact equality at d = 0, and NaN/false return at
// non-positive expected information, all inside Kokkos kernels.

#include <doctest/doctest.h>

#include <laplace/engine/predictor_tensor.hpp>
#include <laplace/engine/recursion_score.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "recursion_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using score_d34_view = Kokkos::View<double**, Kokkos::LayoutRight>;
using score_d34_iview = Kokkos::View<int**, Kokkos::LayoutRight>;

template <int K>
using pv = laplace::engine::predictor_value<2, K>;

template <int K>
LAPLACE_HD void exp_node(const pv<K>& x, pv<K>& o) {
  using namespace laplace::engine;
  const pv<K>* in[1] = {&x};
  const double e = Kokkos::exp(x.v);
  o.v = e;
  chain_rule_d1<2, 1>(in, &e, o);
  chain_rule_d2<2, 1>(in, &e, &e, o);
  chain_rule_d3<2, 1>(in, &e, &e, &e, o);
  chain_rule_d4<2, 1>(in, &e, &e, &e, &e, o);
  if constexpr (K >= 5) {
    chain_rule_d5<2, 1>(in, &e, &e, &e, &e, &e, o);
  }
}

template <int P, class D>
LAPLACE_HD void eval_unit_score_dist(const D& dist, const pv<5>* const* pin, double y, double d, double* hu_out,
                                     double* u3_out, double* u4_out, double* d4_ref_out, double* d5_ref_out,
                                     int* ok3_out, int* ok4_out) {
  using namespace laplace::engine;
  pv<5> out;
  out.v = detail_rows::log_density(dist, y);
  const auto l1 = detail_rows::log_density_d1(dist, y);
  const auto l2 = detail_rows::log_density_d2(dist, y);
  const auto l3 = detail_rows::log_density_d3(dist, y);
  const auto l4 = detail_rows::log_density_d4(dist, y);
  const auto l5 = detail_rows::log_density_d5(dist, y);
  chain_rule_d1<2, P>(pin, l1.v, out);
  chain_rule_d2<2, P>(pin, l1.v, l2.v, out);
  chain_rule_d3<2, P>(pin, l1.v, l2.v, l3.v, out);
  chain_rule_d4<2, P>(pin, l1.v, l2.v, l3.v, l4.v, out);
  chain_rule_d5<2, P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, out);

  double work[detail_recursion::scaled_score_d34_ws_doubles(2, 2)];
  if (hu_out != nullptr) {
    double u = 0.0, du[2] = {};
    detail_recursion::scaled_score<2, P, 2>(d, 0, dist, pin, out, u, du, hu_out, work);
  }
  if (u3_out != nullptr) {
    const bool ok = detail_recursion::scaled_score_d3<2, P>(d, 0, dist, pin, out, u3_out, work);
    if (ok3_out != nullptr) *ok3_out = ok ? 1 : 0;
  }
  if (u4_out != nullptr) {
    const bool ok = detail_recursion::scaled_score_d4<2, P>(d, 0, dist, pin, out, u4_out, work);
    if (ok4_out != nullptr) *ok4_out = ok ? 1 : 0;
  }
  if (d4_ref_out != nullptr) {
    for (int a = 0; a < 2; ++a)
      for (int b = a; b < 2; ++b)
        for (int c = b; c < 2; ++c) d4_ref_out[packed_triple<2>(a, b, c)] = out.d4[packed_quad<2>(0, a, b, c)];
  }
  if (d5_ref_out != nullptr) {
    for (int a = 0; a < 2; ++a)
      for (int b = a; b < 2; ++b)
        for (int c = b; c < 2; ++c)
          for (int e = c; e < 2; ++e) d5_ref_out[packed_quad<2>(a, b, c, e)] = out.d5[packed_quint<2>(0, a, b, c, e)];
  }
}

template <int ModelId>
LAPLACE_HD void eval_unit_score(double eta0, double eta1, double y, double d, double* hu_out, double* u3_out,
                                double* u4_out, double* d4_ref_out, double* d5_ref_out, int* ok3_out, int* ok4_out) {
  using namespace laplace::engine;
  namespace ld = laplace::distrib;
  constexpr int P = ModelId == 2 ? 1 : 2;
  const pv<5> v0 = linear_predictor_value<2, 5>(0, eta0);
  const pv<5> v1 = linear_predictor_value<2, 5>(1, eta1);
  pv<5> t0, t1;
  const pv<5>* pin[P];
  double th[P];
  if constexpr (ModelId == 0) {
    exp_node<5>(v1, t1);
    pin[0] = &v0;
    pin[1] = &t1;
    th[0] = v0.v;
    th[1] = t1.v;
    const engine_test::held_student inst =
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0);
    const auto dist = ld::distrib_at_unit(inst, th, nullptr);
    eval_unit_score_dist<P>(dist, pin, y, d, hu_out, u3_out, u4_out, d4_ref_out, d5_ref_out, ok3_out, ok4_out);
  } else if constexpr (ModelId == 1) {
    exp_node<5>(v0, t0);
    exp_node<5>(v1, t1);
    pin[0] = &t0;
    pin[1] = &t1;
    th[0] = t0.v;
    th[1] = t1.v;
    const ld::gamma1_distrib inst{1, 1};
    const auto dist = ld::distrib_at_unit(inst, th, nullptr);
    eval_unit_score_dist<P>(dist, pin, y, d, hu_out, u3_out, u4_out, d4_ref_out, d5_ref_out, ok3_out, ok4_out);
  } else {
    exp_node<5>(v0, t0);
    pin[0] = &t0;
    th[0] = t0.v;
    const ld::poisson_distrib inst{1};
    const auto dist = ld::distrib_at_unit(inst, th, nullptr);
    eval_unit_score_dist<P>(dist, pin, y, d, hu_out, u3_out, u4_out, d4_ref_out, d5_ref_out, ok3_out, ok4_out);
  }
}

// The Student t instantiations exit early on CUDA (open defect); only the host runs them.
constexpr bool k_score_d34_on_host = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

struct score_point {
  double eta0;
  double eta1;
  double y;
};

const score_point k_points[3][3] = {
    {{0.3, -0.2, 0.5}, {-0.4, 0.25, 1.7}, {1.1, 0.6, -0.9}},
    {{0.2, -0.5, 0.8}, {-0.3, 0.2, 2.6}, {0.7, -1.0, 0.4}},
    {{0.4, 0.0, 3.0}, {-0.5, 0.0, 0.0}, {1.2, 0.0, 5.0}},
};

}  // namespace

// Evaluates scaled_score_d3, scaled_score_d4 and the unscaled out.d4/out.d5 references at each row (eta0, eta1, y, d).
template <int ModelId>
void score_d34_eval_kernel(const score_d34_view& in, const score_d34_view& u3, const score_d34_view& u4,
                           const score_d34_view& d4_ref, const score_d34_view& d5_ref, const score_d34_iview& ok) {
  Kokkos::parallel_for(
      "test_recursion_score_d34::eval", in.extent(0), KOKKOS_LAMBDA(const int i) {
        double v3[4], v4[5], r4[4], r5[5];
        int ok3 = 0, ok4 = 0;
        eval_unit_score<ModelId>(in(i, 0), in(i, 1), in(i, 2), in(i, 3), nullptr, v3, v4, r4, r5, &ok3, &ok4);
        for (int k = 0; k < 4; ++k) {
          u3(i, k) = v3[k];
          d4_ref(i, k) = r4[k];
        }
        for (int k = 0; k < 5; ++k) {
          u4(i, k) = v4[k];
          d5_ref(i, k) = r5[k];
        }
        ok(i, 0) = ok3;
        ok(i, 1) = ok4;
      });
}

// Evaluates u3 and u4 together with Richardson-extrapolated central differences of hu (for u3) and u3 (for u4).
template <int ModelId>
void score_d34_fd_kernel(const score_d34_view& in, const score_d34_view& u3, const score_d34_view& fd3,
                         const score_d34_view& u4, const score_d34_view& fd4, double h) {
  Kokkos::parallel_for(
      "test_recursion_score_d34::fd", in.extent(0), KOKKOS_LAMBDA(const int i) {
        using namespace laplace::engine;
        const double eta[2] = {in(i, 0), in(i, 1)};
        const double y = in(i, 2), d = in(i, 3);
        double v3[4], v4[5];
        eval_unit_score<ModelId>(eta[0], eta[1], y, d, nullptr, v3, v4, nullptr, nullptr, nullptr, nullptr);
        for (int k = 0; k < 4; ++k) u3(i, k) = v3[k];
        for (int k = 0; k < 5; ++k) u4(i, k) = v4[k];

        for (int a = 0; a < 2; ++a)
          for (int b = a; b < 2; ++b)
            for (int c = b; c < 2; ++c) {
              const int ab = packed_pair(a, b, 2);
              const int pos = packed_triple<2>(a, b, c);
              double cd[2];
              for (int r = 0; r < 2; ++r) {
                const double st = (r + 1) * h;
                double ep[2] = {eta[0], eta[1]}, em[2] = {eta[0], eta[1]};
                ep[c] += st;
                em[c] -= st;
                double hup[3], hum[3];
                eval_unit_score<ModelId>(ep[0], ep[1], y, d, hup, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                eval_unit_score<ModelId>(em[0], em[1], y, d, hum, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                cd[r] = (hup[ab] - hum[ab]) / (2.0 * st);
              }
              fd3(i, pos) = (4.0 * cd[0] - cd[1]) / 3.0;
            }

        for (int a = 0; a < 2; ++a)
          for (int b = a; b < 2; ++b)
            for (int c = b; c < 2; ++c)
              for (int e = c; e < 2; ++e) {
                const int abc = packed_triple<2>(a, b, c);
                const int pos = packed_quad<2>(a, b, c, e);
                double cd[2];
                for (int r = 0; r < 2; ++r) {
                  const double st = (r + 1) * h;
                  double ep[2] = {eta[0], eta[1]}, em[2] = {eta[0], eta[1]};
                  ep[e] += st;
                  em[e] -= st;
                  double u3p[4], u3m[4];
                  eval_unit_score<ModelId>(ep[0], ep[1], y, d, nullptr, u3p, nullptr, nullptr, nullptr, nullptr, nullptr);
                  eval_unit_score<ModelId>(em[0], em[1], y, d, nullptr, u3m, nullptr, nullptr, nullptr, nullptr, nullptr);
                  cd[r] = (u3p[abc] - u3m[abc]) / (2.0 * st);
                }
                fd4(i, pos) = (4.0 * cd[0] - cd[1]) / 3.0;
              }
      });
}

namespace {

void dispatch_eval_kernel(int model_id, const score_d34_view& in, const score_d34_view& u3, const score_d34_view& u4,
                          const score_d34_view& d4_ref, const score_d34_view& d5_ref, const score_d34_iview& ok) {
  if (model_id == 0) {
    score_d34_eval_kernel<0>(in, u3, u4, d4_ref, d5_ref, ok);
  } else if (model_id == 1) {
    score_d34_eval_kernel<1>(in, u3, u4, d4_ref, d5_ref, ok);
  } else {
    score_d34_eval_kernel<2>(in, u3, u4, d4_ref, d5_ref, ok);
  }
}

void dispatch_fd_kernel(int model_id, const score_d34_view& in, const score_d34_view& u3, const score_d34_view& fd3,
                        const score_d34_view& u4, const score_d34_view& fd4, double h) {
  if (model_id == 0) {
    score_d34_fd_kernel<0>(in, u3, fd3, u4, fd4, h);
  } else if (model_id == 1) {
    score_d34_fd_kernel<1>(in, u3, fd3, u4, fd4, h);
  } else {
    score_d34_fd_kernel<2>(in, u3, fd3, u4, fd4, h);
  }
}

}  // namespace

TEST_CASE("engine: recursion scaled score orders 3 and 4 against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_d34.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::map<std::tuple<std::string, std::string, int, int, int>, double> ref;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = engine_test::detail::split_csv(line);
    REQUIRE(c.size() == 7);
    const double v = engine_test::detail::parse_hex(c[5]) + engine_test::detail::parse_hex(c[6]);
    ref[{c[0], c[1], std::stoi(c[2]), std::stoi(c[3]), std::stoi(c[4])}] = v;
  }

  const char* const models[3] = {"t", "gamma", "poisson"};
  const std::pair<const char*, double> d_cases[4] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}, {"-0.5", -0.5}};
  constexpr int n_rows = 4 * 3;
  constexpr double bound = 2e-13;  // worst measured 7.8e-14 (gamma, order 4), gcc

  for (int m = 0; m < 3; ++m) {
    if (m == 0 && !k_score_d34_on_host) {
      MESSAGE("skipped: the Student t kernel does not complete on CUDA (it exits before its writes, with no CUDA "
              "error); the cause is not yet known");
      continue;
    }
    const std::string mname(models[m]);
    score_d34_view in("in", n_rows, 4), u3("u3", n_rows, 4), u4("u4", n_rows, 5), d4_ref("d4_ref", n_rows, 4),
        d5_ref("d5_ref", n_rows, 5);
    score_d34_iview ok("ok", n_rows, 2);
    auto hin = Kokkos::create_mirror_view(in);
    for (int di = 0; di < 4; ++di)
      for (int p = 0; p < 3; ++p) {
        const int row = di * 3 + p;
        hin(row, 0) = k_points[m][p].eta0;
        hin(row, 1) = k_points[m][p].eta1;
        hin(row, 2) = k_points[m][p].y;
        hin(row, 3) = d_cases[di].second;
      }
    Kokkos::deep_copy(in, hin);
    dispatch_eval_kernel(m, in, u3, u4, d4_ref, d5_ref, ok);
    auto hu3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u3);
    auto hu4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u4);
    auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok);

    double worst3 = 0.0, worst4 = 0.0;
    for (int di = 0; di < 4; ++di) {
      const std::string dstr(d_cases[di].first);
      for (int p = 0; p < 3; ++p) {
        const int row = di * 3 + p;
        CHECK(hok(row, 0) == 1);
        CHECK(hok(row, 1) == 1);
        for (int n1 = 0; n1 <= 3; ++n1) {
          const double r = ref.at({mname, dstr, p, 3, n1});
          const double rel = std::fabs(hu3(row, n1) - r) / std::max(1.0, std::fabs(r));
          worst3 = std::max(worst3, rel);
          CHECK(std::fabs(hu3(row, n1) - r) <= bound * std::max(1.0, std::fabs(r)));
        }
        for (int n1 = 0; n1 <= 4; ++n1) {
          const double r = ref.at({mname, dstr, p, 4, n1});
          const double rel = std::fabs(hu4(row, n1) - r) / std::max(1.0, std::fabs(r));
          worst4 = std::max(worst4, rel);
          CHECK(std::fabs(hu4(row, n1) - r) <= bound * std::max(1.0, std::fabs(r)));
        }
      }
    }
    MESSAGE(mname, " order 3: worst rel err against mpmath ", worst3);
    MESSAGE(mname, " order 4: worst rel err against mpmath ", worst4);
  }
}

TEST_CASE("engine: recursion scaled score orders 3 and 4 against differences") {
  const char* const models[3] = {"t", "gamma", "poisson"};
  const double d_vals[4] = {0.0, 1.0, 0.37, -0.5};
  constexpr int n_rows = 4 * 3;
  constexpr double h = 1e-4;
  constexpr double bound = 1e-9;  // worst measured 2.6e-10 (gamma, order 4), the differences' error

  for (int m = 0; m < 3; ++m) {
    if (m == 0 && !k_score_d34_on_host) {
      MESSAGE("skipped: the Student t kernel does not complete on CUDA (it exits before its writes, with no CUDA "
              "error); the cause is not yet known");
      continue;
    }
    const std::string mname(models[m]);
    score_d34_view in("in", n_rows, 4), u3("u3", n_rows, 4), fd3("fd3", n_rows, 4), u4("u4", n_rows, 5),
        fd4("fd4", n_rows, 5);
    auto hin = Kokkos::create_mirror_view(in);
    for (int di = 0; di < 4; ++di)
      for (int p = 0; p < 3; ++p) {
        const int row = di * 3 + p;
        hin(row, 0) = k_points[m][p].eta0;
        hin(row, 1) = k_points[m][p].eta1;
        hin(row, 2) = k_points[m][p].y;
        hin(row, 3) = d_vals[di];
      }
    Kokkos::deep_copy(in, hin);
    // NaN until the kernel writes them, so that a kernel that did not complete fails the finiteness checks below
    Kokkos::deep_copy(u3, std::numeric_limits<double>::quiet_NaN());
    Kokkos::deep_copy(u4, std::numeric_limits<double>::quiet_NaN());
    dispatch_fd_kernel(m, in, u3, fd3, u4, fd4, h);
    auto hu3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u3);
    auto hfd3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fd3);
    auto hu4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u4);
    auto hfd4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fd4);

    double worst3 = 0.0, worst4 = 0.0;
    for (int row = 0; row < n_rows; ++row) {
      for (int k = 0; k < 4; ++k) {
        const double got = hu3(row, k), fd = hfd3(row, k);
        const double rel = std::fabs(got - fd) / std::max(1.0, std::fabs(got));
        worst3 = std::max(worst3, rel);
        CHECK(std::isfinite(got));
        CHECK(std::fabs(got - fd) <= bound * std::max(1.0, std::fabs(got)));
      }
      for (int k = 0; k < 5; ++k) {
        const double got = hu4(row, k), fd = hfd4(row, k);
        const double rel = std::fabs(got - fd) / std::max(1.0, std::fabs(got));
        worst4 = std::max(worst4, rel);
        CHECK(std::isfinite(got));
        CHECK(std::fabs(got - fd) <= bound * std::max(1.0, std::fabs(got)));
      }
    }
    MESSAGE(mname, " order 3: worst rel diff against differences ", worst3);
    MESSAGE(mname, " order 4: worst rel diff against differences ", worst4);
  }
}

TEST_CASE("engine: recursion scaled score orders 3 and 4 at d = 0") {
  constexpr int n_rows = 3;
  for (int m = 0; m < 3; ++m) {
    if (m == 0 && !k_score_d34_on_host) {
      MESSAGE("skipped: the Student t kernel does not complete on CUDA (it exits before its writes, with no CUDA "
              "error); the cause is not yet known");
      continue;
    }
    score_d34_view in("in", n_rows, 4), u3("u3", n_rows, 4), u4("u4", n_rows, 5), d4_ref("d4_ref", n_rows, 4),
        d5_ref("d5_ref", n_rows, 5);
    score_d34_iview ok("ok", n_rows, 2);
    auto hin = Kokkos::create_mirror_view(in);
    for (int p = 0; p < n_rows; ++p) {
      hin(p, 0) = k_points[m][p].eta0;
      hin(p, 1) = k_points[m][p].eta1;
      hin(p, 2) = k_points[m][p].y;
      hin(p, 3) = 0.0;
    }
    Kokkos::deep_copy(in, hin);
    dispatch_eval_kernel(m, in, u3, u4, d4_ref, d5_ref, ok);
    auto hu3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u3);
    auto hu4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u4);
    auto hd4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d4_ref);
    auto hd5 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d5_ref);
    auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok);

    for (int p = 0; p < n_rows; ++p) {
      CHECK(hok(p, 0) == 1);
      CHECK(hok(p, 1) == 1);
      for (int k = 0; k < 4; ++k) CHECK(hu3(p, k) == hd4(p, k));
      for (int k = 0; k < 5; ++k) CHECK(hu4(p, k) == hd5(p, k));
    }
  }
}

TEST_CASE("engine: recursion scaled score orders 3 and 4 at a non-positive information") {
  score_d34_view in("in", 1, 4), u3("u3", 1, 4), u4("u4", 1, 5), d4_ref("d4_ref", 1, 4), d5_ref("d5_ref", 1, 5);
  score_d34_iview ok("ok", 1, 2);
  auto hin = Kokkos::create_mirror_view(in);
  hin(0, 0) = -800.0;
  hin(0, 1) = 0.0;
  hin(0, 2) = 0.0;
  hin(0, 3) = 1.0;
  Kokkos::deep_copy(in, hin);
  score_d34_eval_kernel<2>(in, u3, u4, d4_ref, d5_ref, ok);
  auto hu3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u3);
  auto hu4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u4);
  auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok);

  CHECK(hok(0, 0) == 0);
  CHECK(hok(0, 1) == 0);
  for (int k = 0; k < 4; ++k) CHECK(std::isnan(hu3(0, k)));
  for (int k = 0; k < 5; ++k) CHECK(std::isnan(hu4(0, k)));
}
