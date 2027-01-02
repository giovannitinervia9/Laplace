// Second derivatives of the sum over given nodes of the positions along directions, against mpmath
// (tools/reference/engine_break_point_positions_second.py).

#include "break_point_positions_cases.hpp"

#include <laplace/engine/break_point_positions_second.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_positions_second_test {

using namespace break_point_positions_test;

// Largest errors measured on gcc, relative to the largest second derivative.
#if defined(KOKKOS_ENABLE_CUDA)
constexpr double bound_value = 5e-9;  // 2.1e-9 on a card, with variances of 1e-6
#else
constexpr double bound_value = 2e-10;
#endif
constexpr double bound = 1e-10;  // 1.4e-11 with variances of the rows of 1e-6, 1e-13 elsewhere

struct answer {
  double value = 0.0, order = 0.0, difference = 0.0;  // of the gradient, from the gradient alone
  numbers second, order_second;
};

answer evaluate(const subject& s, const fields& along) {
  const int n = static_cast<int>(s.z.size()), K = s.K, p0 = static_cast<int>(s.mean.size()), packed = p0 * (p0 + 1) / 2;
  const int m = static_cast<int>(along.at("along_mean").size()) / p0, pairs = m * (m + 1) / 2;
  numbers in;
  std::vector<int> interval;
  Kokkos::Array<int, 13> o{};
  std::size_t count = 0;
  const auto add = [&](const numbers& v) {
    o[count++] = static_cast<int>(in.size());
    in.insert(in.end(), v.begin(), v.end());
  };
  for (const auto* v : {&s.z, &s.y, &s.variance, &s.mean, &s.covariance, &along.at("along_mean"), &along.at("along_covariance"),
                        &along.at("along_y"), &along.at("along_variance")})
    add(*v);
  int sizes[2] = {0, 0};
  for (int k = 0; k < K; ++k) {
    const node_set& set = s.nodes[static_cast<std::size_t>(k)];
    add(set.x);
    add(set.log_weight);
    sizes[k] = static_cast<int>(set.x.size());
    interval.insert(interval.end(), set.interval.begin(), set.interval.end());
  }
  in.push_back(0.0);
  interval.push_back(0);
  Kokkos::View<double*, Kokkos::LayoutRight> data("data", in.size());
  Kokkos::View<int*, Kokkos::LayoutRight> below("below", interval.size());
  Kokkos::deep_copy(data, Kokkos::View<const double*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(in.data(), in.size()));
  Kokkos::deep_copy(below, Kokkos::View<const int*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(interval.data(), interval.size()));
  const int slots = p0 + packed + 2 * n;
  Kokkos::View<double*, Kokkos::LayoutRight> out("out", static_cast<std::size_t>(4 + 2 * pairs + 2 * slots));
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", le::break_point_positions_second_work_size(n, m));
  const int kind = s.kind, per_panel = s.per_panel, n0 = sizes[0], n1 = sizes[1];
  const double z0 = s.z0;
  Kokkos::parallel_for(
      "break_point_positions_second", 1, KOKKOS_LAMBDA(const int) {
        const double* d = data.data();
        le::break_point_subject u;
        u.kind = static_cast<le::break_point_kind>(kind);
        u.n_break_points = K;
        u.n_rows = n;
        u.z0 = z0;
        u.z = d + o[0];
        u.y = d + o[1];
        u.variance = d + o[2];
        u.mean = d + o[3];
        u.covariance = d + o[4];
        const le::break_point_directions a{m, d + o[5], d + o[6], d + o[7], d + o[8]};
        const le::break_point_nodes nodes[2] = {{n0, d + o[9], d + o[10], below.data()}, {n1, d + o[11], d + o[12], below.data() + n0}};
        double* r = out.data();
        double* g = r + 4 + 2 * pairs;
        double* h = g + slots;
        const le::break_point_gradient alone{g, g + p0, g + p0 + packed, g + p0 + packed + n}, with{h, h + p0, h + p0 + packed, h + p0 + packed + n};
        (void)le::break_point_positions_log_density_gradient(u, nodes, per_panel, work.data(), alone);
        r[0] = le::break_point_positions_log_density_second(u, nodes, per_panel, a, work.data(), with, r + 4);
        double difference = 0.0;
        for (int i = 0; i < slots; ++i) difference = Kokkos::fmax(difference, Kokkos::fabs(g[i] - h[i]));
        r[2] = difference;
        r[1] = le::break_point_positions_log_order_probability_second(u, nodes, per_panel, a, work.data(), with, r + 4 + pairs);
      });
  const auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  answer a;
  a.value = r(0);
  a.order = r(1);
  a.difference = r(2);
  for (int i = 0; i < pairs; ++i) {
    a.second.push_back(r(static_cast<std::size_t>(4 + i)));
    a.order_second.push_back(r(static_cast<std::size_t>(4 + pairs + i)));
  }
  return a;
}

}  // namespace break_point_positions_second_test

using namespace break_point_positions_second_test;

TEST_CASE("break_point_positions: second derivatives along directions against mpmath") {
  const auto first = read_cases("engine_break_point_positions.csv"), second = read_cases("engine_break_point_positions_second.csv");
  REQUIRE(first.size() == second.size());
  for (std::size_t i = 0; i < first.size(); ++i) {
    const auto& [name, f] = first[i];
    REQUIRE(second[i].first == name);
    CAPTURE(name);
    const fields& g = second[i].second;
    const answer a = evaluate(subject_of(name, f), g);
    CHECK(std::abs(a.value - f.at("value")[0]) < bound_value);
    CHECK(a.difference == 0.0);
    const double error = worst(a.second, g.at("second"));
    MESSAGE("MEASURE " << name << " second " << error << " of " << *std::max_element(g.at("second").begin(), g.at("second").end()));
    CHECK(error < bound);
    if (!g.contains("order_second")) continue;
    CHECK(std::abs(a.order - f.at("order")[0]) < 2e-10);
    const double order = worst(a.order_second, g.at("order_second"));
    MESSAGE("MEASURE " << name << " order " << order);
    CHECK(order < bound);
  }
}

TEST_CASE("break_point_positions: second derivatives of a density that is zero or not a number") {
  const auto cases = read_cases("engine_break_point_positions.csv"), along = read_cases("engine_break_point_positions_second.csv");
  for (std::size_t i = 0; i < cases.size(); ++i) {
    if (cases[i].first != "slope2") continue;
    subject s = subject_of("slope2", cases[i].second);
    s.variance[3] = 0.0;
    const answer refused = evaluate(s, along[i].second);
    CHECK(std::isnan(refused.value));
    for (const double v : refused.second) CHECK(std::isnan(v));
    s = subject_of("slope2", cases[i].second);
    std::swap(s.nodes[0], s.nodes[1]);
    for (double& v : s.nodes[0].x) v += 100.0;  // every node of the first position above those of the second
    std::fill(s.nodes[0].interval.begin(), s.nodes[0].interval.end(), static_cast<int>(s.z.size()));
    const answer never = evaluate(s, along[i].second);
    CHECK(never.value == -INFINITY);
    for (const double v : never.second) CHECK(v == 0.0);
  }
}
