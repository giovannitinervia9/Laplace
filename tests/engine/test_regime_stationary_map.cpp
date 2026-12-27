// The map from the transition coordinates of a chain of K states (K = 2, 3, 4) to the log-ratios of its stationary law,
// which the step `regime` computes at the unit added before a series (detail_regime::regimek_is_start()), against mpmath
// from pi = pi Gamma (tools/reference/engine_regime_stationary_law.py), on the host and inside a Kokkos kernel. The
// error of the value is relative to max(1, |value|), those of the derivatives are absolute: their size is at most a few
// units. Points: probabilities of leaving a state near 0.3, 1e-2 and 1e-6, and mixed ones.
#include <laplace/engine/recursion_step.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace regime_stationary_map_test {
namespace le = laplace::engine;
namespace ldr = laplace::engine::detail_regime;

constexpr int max_w = 16;

struct map_row {
  int K = 0, point = 0, k = 0, order = 0;
  int idx[5] = {0, 0, 0, 0, 0};
  double ref = 0.0;
};

LAPLACE_HD double component(int K, const double* w, int k, int order, const int* moves) {
  if (order == 0) {
    double phi[3];
    le::regime_step_type::value(K, w, phi);
    return phi[k];
  }
  int idx[5];
  for (int j = 0; j < order; ++j) idx[j] = K - 1 + moves[j];
  return ldr::regimek_entry(ldr::regimek_prepare(K, w, order), k, idx, order);
}

std::vector<double> on_device(const std::vector<map_row>& rows, const std::vector<double>& points) {
  const int n = static_cast<int>(rows.size());
  Kokkos::View<double**, Kokkos::LayoutRight> w("w", n, max_w);
  Kokkos::View<double*> out("out", n);
  Kokkos::View<int**, Kokkos::LayoutRight> meta("meta", n, 8);
  auto hw = Kokkos::create_mirror_view(w);
  auto hm = Kokkos::create_mirror_view(meta);
  for (int i = 0; i < n; ++i) {
    const auto& r = rows[static_cast<std::size_t>(i)];
    for (int j = 0; j < max_w; ++j) hw(i, j) = points[static_cast<std::size_t>(max_w * i + j)];
    hm(i, 0) = r.K, hm(i, 1) = r.k, hm(i, 2) = r.order;
    for (int j = 0; j < 5; ++j) hm(i, 3 + j) = r.idx[j];
  }
  Kokkos::deep_copy(w, hw);
  Kokkos::deep_copy(meta, hm);
  Kokkos::parallel_for(
      "regime_stationary_map_test", n, KOKKOS_LAMBDA(const int i) {
        int idx[5];
        for (int j = 0; j < 5; ++j) idx[j] = meta(i, 3 + j);
        out(i) = component(meta(i, 0), &w(i, 0), meta(i, 1), meta(i, 2), idx);
      });
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return std::vector<double>(h.data(), h.data() + n);
}

void check_map(const double* bound) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_regime_stationary_law_map.csv");
  REQUIRE(in.good());
  std::map<std::pair<int, int>, std::vector<double>> points;  // the step's inputs, with the marks of the start map
  std::vector<map_row> rows;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::vector<std::string> c;
    for (std::string f; std::getline(ss, f, ',');) c.push_back(f);
    REQUIRE(c.size() == 11);
    map_row r;
    r.K = std::stoi(c[0]), r.point = std::stoi(c[1]), r.k = std::stoi(c[2]), r.order = std::stoi(c[3]);
    for (int j = 0; j < 5; ++j) r.idx[j] = std::stoi(c[static_cast<std::size_t>(4 + j)]);
    r.ref = std::strtod(c[9].c_str(), nullptr) + std::strtod(c[10].c_str(), nullptr);
    if (r.k >= 0) {
      rows.push_back(r);
      continue;
    }
    auto& w = points[{r.K, r.point}];
    if (w.empty()) w.assign(max_w, 0.0), ldr::regimek_mark_start(r.K, w.data());
    w[static_cast<std::size_t>(r.K + r.idx[0])] = r.ref;
  }
  REQUIRE(points.size() == 12);
  std::vector<double> w;
  for (const auto& r : rows) {
    const auto& p = points.at({r.K, r.point});
    w.insert(w.end(), p.begin(), p.end());
  }
  const std::vector<double> dev = on_device(rows, w);
  double worst[6] = {}, apart = 0.0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const double v = component(r.K, &w[max_w * i], r.k, r.order, r.idx);
    const double scale = r.order == 0 ? std::max(1.0, std::abs(r.ref)) : 1.0;
    const double e = std::abs(v - r.ref) / scale;
    CHECK(e <= bound[r.order]);
    worst[r.order] = std::max(worst[r.order], e);
    apart = std::max(apart, std::abs(dev[i] - v) / scale);
  }
  MESSAGE("MEASURE stationary map, orders 0 to 5: " << worst[0] << " " << worst[1] << " " << worst[2] << " " << worst[3]
                                                    << " " << worst[4] << " " << worst[5] << "; device against host "
                                                    << apart);
  CHECK(apart <= 2e-14);
}
}  // namespace regime_stationary_map_test

TEST_CASE("regime stationary law: the map of 2, 3 and 4 states to order 5 against mpmath") {
  const double bound[6] = {2e-14, 4e-15, 2e-15, 1e-15, 1e-15, 1e-15};
  regime_stationary_map_test::check_map(bound);
}

TEST_CASE("regime stationary law: the map does not depend on the log terms") {
  double w[9] = {0.0};
  laplace::engine::detail_regime::regimek_mark_start(3, w);
  for (int e = 0; e < 6; ++e) w[3 + e] = 1.0 + 0.3 * e;
  double d1[2 * 8];
  laplace::engine::regime_step_type::d1(3, w, d1);
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < 2; ++j) CHECK(d1[k * 8 + j] == 0.0);
}
