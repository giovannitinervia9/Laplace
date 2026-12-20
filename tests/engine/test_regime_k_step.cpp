// The regime recursion step of a K-state chain (K = 3, 4) against mpmath from its definition
// (tools/reference/engine_regime_k_step.py), on the host and inside a Kokkos kernel, and at K = 2 against the regime2
// step. The error of a component is relative to the largest reference component of its (K, point, output, order).
// Points 2 and 3 of each K have a column of the transition matrix whose largest over smallest entry is about 1e6
// (at point 3 with the state of the small entry's row nearly certain, where the bound is reached): their errors are
// reported apart, as the loss the transition alone causes.

#include <laplace/engine/recursion_step.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace le = laplace::engine;
namespace ldr = laplace::engine::detail_regime;

namespace regime_k_step_test {

std::vector<std::vector<std::string>> read_csv(const std::string& name) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/" + name);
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

struct value_row {
  int K = 0, point = 0, k = 0, order = 0;
  int idx[5];
  double ref = 0.0;
};

// position of a sorted tuple over n inputs in the packed lexicographic order
int packed_index(const int* idx, int m, int n) {
  int t[5] = {0, 0, 0, 0, 0}, k = 0;
  for (;;) {
    bool same = true;
    for (int j = 0; j < m; ++j) same = same && t[j] == idx[j];
    if (same) return k;
    ++k;
    int j = m - 1;
    while (j >= 0 && t[j] == n - 1) --j;
    if (j < 0) return -1;
    ++t[j];
    for (int l = j + 1; l < m; ++l) t[l] = t[j];
  }
}

// one reference component: the value (order 0) or the entry of the given order
LAPLACE_HD double component(int K, const double* w, int k, int order, const int* idx) {
  if (order == 0) {
    double phi[3];
    le::regime_step_type::value(K, w, phi);
    return phi[k];
  }
  const ldr::regimek_parts r = ldr::regimek_prepare(K, w, order);
  return ldr::regimek_entry(r, k, idx, order);
}

// every reference component computed inside a kernel; w holds each row's point (18 doubles)
std::vector<double> components_on_device(const std::vector<value_row>& rows, const std::vector<double>& w_of_row) {
  const int n = static_cast<int>(rows.size());
  Kokkos::View<double**, Kokkos::LayoutRight> w("w", n, 18), out("out", n, 1);
  Kokkos::View<int**, Kokkos::LayoutRight> meta("meta", n, 8);
  auto hw = Kokkos::create_mirror_view(w);
  auto hm = Kokkos::create_mirror_view(meta);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < 18; ++j) hw(i, j) = w_of_row[18 * static_cast<std::size_t>(i) + j];
    hm(i, 0) = rows[i].K, hm(i, 1) = rows[i].k, hm(i, 2) = rows[i].order;
    for (int j = 0; j < 5; ++j) hm(i, 3 + j) = rows[i].idx[j];
  }
  Kokkos::deep_copy(w, hw);
  Kokkos::deep_copy(meta, hm);
  Kokkos::parallel_for(
      "regime_k_step_test", n, KOKKOS_LAMBDA(const int i) {
        int idx[5];
        for (int j = 0; j < 5; ++j) idx[j] = meta(i, 3 + j);
        out(i, 0) = component(meta(i, 0), &w(i, 0), meta(i, 1), meta(i, 2), idx);
      });
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> r(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) r[i] = ho(i, 0);
  return r;
}

void check_step(const double* bound, const double* bound_ratio) {
  std::map<std::pair<int, int>, std::vector<double>> points;  // (K, point) -> w (18, padded)
  for (const auto& c : read_csv("engine_regime_k_step_points.csv")) {
    REQUIRE(c.size() == 4);
    auto& w = points[{std::stoi(c[0]), std::stoi(c[1])}];
    w.resize(18, 0.0);
    w[std::stoi(c[2])] = std::strtod(c[3].c_str(), nullptr);
  }
  std::vector<value_row> rows;
  for (const auto& c : read_csv("engine_regime_k_step.csv")) {
    REQUIRE(c.size() == 11);
    value_row r;
    r.K = std::stoi(c[0]), r.point = std::stoi(c[1]), r.k = std::stoi(c[2]), r.order = std::stoi(c[3]);
    for (int j = 0; j < 5; ++j) r.idx[j] = std::stoi(c[4 + j]);
    r.ref = std::strtod(c[9].c_str(), nullptr) + std::strtod(c[10].c_str(), nullptr);
    rows.push_back(r);
  }
  std::map<std::tuple<int, int, int, int>, double> scale;
  for (const auto& r : rows) {
    auto& s = scale[{r.K, r.point, r.k, r.order}];
    s = std::max(s, std::abs(r.ref));
  }
  for (auto& [key, s] : scale)
    if (std::get<3>(key) == 0) s = std::max(s, 1.0);  // the value may be near 0: absolute below 1
  std::vector<double> w_of_row;
  for (const auto& r : rows) {
    const auto& w = points.at({r.K, r.point});
    w_of_row.insert(w_of_row.end(), w.begin(), w.end());
  }
  const std::vector<double> dev = components_on_device(rows, w_of_row);
  double worst[2][6] = {}, worst_ratio[2][6] = {}, worst_dev = 0.0;  // [K - 3][order]; point 2 apart
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const double* w = points.at({r.K, r.point}).data();
    const double host = component(r.K, w, r.k, r.order, r.idx);
    const double sc = std::max(scale[{r.K, r.point, r.k, r.order}], 1e-300);
    const double e = std::abs(host - r.ref) / sc;
    if (r.point >= 2) {
      worst_ratio[r.K - 3][r.order] = std::max(worst_ratio[r.K - 3][r.order], e);
      CHECK(e <= bound_ratio[r.order]);
    } else {
      worst[r.K - 3][r.order] = std::max(worst[r.K - 3][r.order], e);
      CHECK(e <= bound[r.order]);
    }
    worst_dev = std::max(worst_dev, std::abs(dev[i] - host) / sc);
  }
  for (int K = 3; K <= 4; ++K) {
    MESSAGE("MEASURE regime step K = " << K << " worst per order 0..5: " << worst[K - 3][0] << " " << worst[K - 3][1]
                                       << " " << worst[K - 3][2] << " " << worst[K - 3][3] << " " << worst[K - 3][4]
                                       << " " << worst[K - 3][5]);
    MESSAGE("MEASURE regime step K = " << K << " column ratio 1e6, worst per order 0..5: " << worst_ratio[K - 3][0]
                                       << " " << worst_ratio[K - 3][1] << " " << worst_ratio[K - 3][2] << " "
                                       << worst_ratio[K - 3][3] << " " << worst_ratio[K - 3][4] << " "
                                       << worst_ratio[K - 3][5]);
  }
  MESSAGE("MEASURE regime step device against host " << worst_dev);
  CHECK(worst_dev <= 1e-13);

  // the packed layout of d1 .. d5 (regime_step_type::dm) holds the entries at their lexicographic positions
  for (int K = 3; K <= 4; ++K) {
    const double* w = points.at({K, 0}).data();
    const int n = le::regime_step_type::n_step_inputs(K);
    for (int m = 1; m <= (K == 3 ? 4 : 3); ++m) {
      const int nt = le::regime_step_type::n_tuples(K, m);
      std::vector<double> f(static_cast<std::size_t>((K - 1) * nt));
      if (m == 1) le::regime_step_type::d1(K, w, f.data());
      else if (m == 2) le::regime_step_type::d2(K, w, f.data());
      else if (m == 3) le::regime_step_type::d3(K, w, f.data());
      else le::regime_step_type::d4(K, w, f.data());
      int checked = 0;
      for (const auto& r : rows) {
        if (r.K != K || r.point != 0 || r.order != m) continue;
        const double sc = scale[{r.K, r.point, r.k, r.order}];
        CHECK(std::abs(f[static_cast<std::size_t>(r.k * nt + packed_index(r.idx, m, n))] - r.ref) <=
              bound[m] * sc);
        ++checked;
      }
      CHECK(checked > 0);
    }
  }
}

// At K = 2 the step is regime2's: (z, s, gamma_01, gamma_10) = (z, s, gamma_0, gamma_1)
void check_two_states(double bound) {
  const double pts[4][4] = {{0.3, 0.2, 2.0, 1.5}, {-4.0, -0.01, 1.0, 2.0}, {1.0, 0.1, 4.0, 4.0}, {-0.5, 0.05, 0.1, -0.05}};
  double worst = 0.0;
  for (const auto& w : pts) {
    double phi[1];
    le::regime_step_type::value(2, w, phi);
    const double v2 = le::regime2_step_type::value(w);
    worst = std::max(worst, std::abs(phi[0] - v2) / std::max(1.0, std::abs(v2)));
    const int sizes[6] = {1, 4, 10, 20, 35, 56};
    for (int m = 1; m <= 5; ++m) {
      std::vector<double> a(static_cast<std::size_t>(sizes[m])), b(static_cast<std::size_t>(sizes[m]));
      REQUIRE(le::regime_step_type::n_tuples(2, m) == sizes[m]);
      if (m == 1) le::regime_step_type::d1(2, w, a.data()), le::regime2_step_type::d1(w, b.data());
      if (m == 2) le::regime_step_type::d2(2, w, a.data()), le::regime2_step_type::d2(w, b.data());
      if (m == 3) le::regime_step_type::d3(2, w, a.data()), le::regime2_step_type::d3(w, b.data());
      if (m == 4) le::regime_step_type::d4(2, w, a.data()), le::regime2_step_type::d4(w, b.data());
      if (m == 5) le::regime_step_type::d5(2, w, a.data()), le::regime2_step_type::d5(w, b.data());
      double sc = 0.0;
      for (double v : b) sc = std::max(sc, std::abs(v));
      for (int t = 0; t < sizes[m]; ++t) worst = std::max(worst, std::abs(a[t] - b[t]) / sc);
    }
  }
  MESSAGE("MEASURE regime step K = 2 against regime2, worst relative: " << worst);
  CHECK(worst <= bound);
}

}  // namespace regime_k_step_test

TEST_CASE("regime step: K = 3, 4, value and derivatives to order 5 against mpmath") {
  // measured on gcc, worst of K = 3, 4 per order 0..5: 2.2e-16 2.9e-16 6.9e-16 5.6e-16 5.8e-16 7.8e-16; at the column
  // ratio 1e6 (K = 4 worst): 7.6e-13 9.7e-12 1.9e-11 2.9e-11 3.9e-11 4.8e-11, within 1e6 eps = 2.2e-10
  const double bound[6] = {1e-15, 2e-15, 5e-15, 5e-15, 5e-15, 5e-15};
  const double bound_ratio[6] = {2e-10, 2e-10, 2e-10, 2e-10, 2e-10, 2e-10};
  regime_k_step_test::check_step(bound, bound_ratio);
}

TEST_CASE("regime step: K = 2 equals the regime2 step") { regime_k_step_test::check_two_states(5e-15); }  // measured on gcc: 8.6e-16
