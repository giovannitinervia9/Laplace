// The regime2 recursion step against mpmath from its definition (tools/reference/engine_regime_step.py), on the
// host and inside a Kokkos kernel. The error of a component is relative to the largest reference component of its
// order at its point.

#include <laplace/engine/recursion_step.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace regime_step_test {

struct step_row {
  double w[4];
  int order = 0;
  int idx[5];
  double ref = 0.0;
};

std::vector<step_row> read_step_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_regime_step.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<step_row> rows;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f;
    std::vector<std::string> c;
    while (std::getline(ss, f, ',')) c.push_back(f);
    REQUIRE(c.size() == 12);
    step_row r;
    for (int j = 0; j < 4; ++j) r.w[j] = std::strtod(c[j].c_str(), nullptr);
    r.order = std::stoi(c[4]);
    for (int j = 0; j < 5; ++j) r.idx[j] = std::stoi(c[5 + j]);
    r.ref = std::strtod(c[10].c_str(), nullptr) + std::strtod(c[11].c_str(), nullptr);
    rows.push_back(r);
  }
  return rows;
}

// position of a sorted tuple over 4 inputs in the packed lexicographic order
int packed_index(const int* idx, int m) {
  int t[5] = {0, 0, 0, 0, 0}, k = 0;
  for (;;) {
    bool same = true;
    for (int j = 0; j < m; ++j) same = same && t[j] == idx[j];
    if (same) return k;
    ++k;
    int j = m - 1;
    while (j >= 0 && t[j] == 3) --j;
    if (j < 0) return -1;
    ++t[j];
    for (int l = j + 1; l < m; ++l) t[l] = t[j];
  }
}

// value and orders 1 to 5 at one point: 1 + 4 + 10 + 20 + 35 + 56 = 126 doubles
LAPLACE_HD void step_all(const double* w, double* out) {
  out[0] = le::regime2_step_type::value(w);
  le::regime2_step_type::d1(w, out + 1);
  le::regime2_step_type::d2(w, out + 5);
  le::regime2_step_type::d3(w, out + 15);
  le::regime2_step_type::d4(w, out + 35);
  le::regime2_step_type::d5(w, out + 70);
}
constexpr int order_offset[6] = {0, 1, 5, 15, 35, 70};

// every point's 126 numbers computed inside a kernel
std::vector<double> step_on_device(const std::vector<double>& points) {
  const int n = static_cast<int>(points.size()) / 4;
  Kokkos::View<double**, Kokkos::LayoutRight> w("w", n, 4), out("out", n, 126);
  auto hw = Kokkos::create_mirror_view(w);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < 4; ++j) hw(i, j) = points[4 * i + j];
  Kokkos::deep_copy(w, hw);
  Kokkos::parallel_for(
      "regime_step_test", n, KOKKOS_LAMBDA(const int i) { step_all(&w(i, 0), &out(i, 0)); });
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> r(static_cast<std::size_t>(n) * 126);
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 126; ++k) r[126 * i + k] = ho(i, k);
  return r;
}

void check_step(const double* bound) {
  const std::vector<step_row> rows = read_step_reference();
  std::map<std::vector<double>, int> point_of;
  std::vector<double> points;
  for (const auto& r : rows) {
    std::vector<double> key(r.w, r.w + 4);
    if (point_of.emplace(key, static_cast<int>(points.size()) / 4).second) points.insert(points.end(), r.w, r.w + 4);
  }
  const std::vector<double> dev = step_on_device(points);
  // scale: the largest reference component per (point, order)
  std::map<std::pair<int, int>, double> scale;
  for (const auto& r : rows) {
    auto& s = scale[{point_of[std::vector<double>(r.w, r.w + 4)], r.order}];
    s = std::max(s, std::abs(r.ref));
  }
  for (auto& [key, s] : scale)
    s = std::max(s, 1.0);  // an order may be near 0 where a state is almost certain: absolute below 1, the size of the first derivatives
  double worst[6] = {0, 0, 0, 0, 0, 0}, worst_dev = 0.0;
  std::vector<std::array<double, 6>> worst_pt(points.size() / 4, {0, 0, 0, 0, 0, 0});
  for (const auto& r : rows) {
    const int p = point_of[std::vector<double>(r.w, r.w + 4)];
    double host[126];
    step_all(r.w, host);
    const int k = order_offset[r.order] + (r.order == 0 ? 0 : packed_index(r.idx, r.order));
    const double s_ref = scale[{p, r.order}];
    const double sc = s_ref > 0.0 ? s_ref : 1.0;
    const double e = std::abs(host[k] - r.ref) / sc;
    worst[r.order] = std::max(worst[r.order], e);
    worst_pt[static_cast<std::size_t>(p)][static_cast<std::size_t>(r.order)] =
        std::max(worst_pt[static_cast<std::size_t>(p)][static_cast<std::size_t>(r.order)], e);
    worst_dev = std::max(worst_dev, std::abs(dev[126 * p + k] - host[k]) / sc);
    CHECK(e <= bound[r.order]);
  }
  MESSAGE("MEASURE regime2 step worst per order 0..5: " << worst[0] << " " << worst[1] << " " << worst[2] << " "
                                                        << worst[3] << " " << worst[4] << " " << worst[5]
                                                        << "; device against host " << worst_dev);
  for (std::size_t p = 0; p < worst_pt.size(); ++p) {
    MESSAGE("MEASURE regime2 step point " << p << " worst 0..5: " << worst_pt[p][0] << " " << worst_pt[p][1] << " "
                                          << worst_pt[p][2] << " " << worst_pt[p][3] << " " << worst_pt[p][4] << " "
                                          << worst_pt[p][5]);
  }
  CHECK(worst_dev <= 1e-13);
}

}  // namespace regime_step_test

TEST_CASE("regime2 step: value and derivatives to order 5 against mpmath") {
  // gcc: 2.0e-16, 3.4e-16, 1.1e-16, 7.1e-16, 2.1e-15, 7.7e-15 for orders 0 to 5
  const double bound[6] = {2e-15, 2e-15, 2e-15, 4e-15, 1.5e-14, 5e-14};
  regime_step_test::check_step(bound);
}
