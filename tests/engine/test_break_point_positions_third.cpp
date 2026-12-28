// Third derivatives of the sum over given nodes of the positions, twice along the same directions, against mpmath
// (tools/reference/engine_break_point_positions_third.py).

#include "break_point_positions_cases.hpp"

#include <laplace/engine/break_point_positions_third.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_positions_third_test {

using namespace break_point_positions_test;

// Relative to the largest third derivative.
constexpr double bound = 1e-8;  // 1.9e-9 with variances of the rows of 1e-6, 7.0e-13 elsewhere

struct answer {
  numbers third, order_third;  // along each direction
};

answer evaluate(const subject& s, const fields& along) {
  const int n = static_cast<int>(s.z.size()), K = s.K, p0 = static_cast<int>(s.mean.size()), packed = p0 * (p0 + 1) / 2;
  const int c = static_cast<int>(along.at("along_mean").size()) / p0;
  constexpr int m = 2;
  numbers in;
  std::vector<int> interval;
  Kokkos::Array<int, 16> o{};
  std::size_t count = 0;
  const auto add = [&](const numbers& v) {
    o[count++] = static_cast<int>(in.size());
    in.insert(in.end(), v.begin(), v.end());
  };
  const numbers none(static_cast<std::size_t>(m * std::max(packed, n)), 0.0);
  for (const auto* v : {&s.z, &s.y, &s.variance, &s.mean, &s.covariance, &along.at("along_mean"), &along.at("along_covariance"),
                        &along.at("along_y"), &along.at("along_variance"), &along.at("twice_mean"), &along.at("twice_y"), &none})
    add(*v);
  int sizes[2] = {0, 0};
  for (int k = 0; k < K; ++k) {
    const node_set& set = s.nodes[static_cast<std::size_t>(k)];
    add(set.x);
    add(set.log_weight);
    sizes[k] = static_cast<int>(set.x.size());
    interval.insert(interval.end(), set.interval.begin(), set.interval.end());
  }
  interval.push_back(0);
  Kokkos::View<double*, Kokkos::LayoutRight> data("data", in.size());
  Kokkos::View<int*, Kokkos::LayoutRight> below("below", interval.size());
  Kokkos::deep_copy(data, Kokkos::View<const double*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(in.data(), in.size()));
  Kokkos::deep_copy(below, Kokkos::View<const int*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(interval.data(), interval.size()));
  const int slots = p0 + packed + 2 * n;
  Kokkos::View<double*, Kokkos::LayoutRight> out("out", static_cast<std::size_t>(2 * c + 2 * slots));
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", std::max(le::break_point_positions_second_work_size(n, m), le::break_point_positions_third_work_size(n, m)));
  const int kind = s.kind, per_panel = s.per_panel, n0 = sizes[0], n1 = sizes[1];
  const double z0 = s.z0;
  Kokkos::parallel_for(
      "break_point_positions_third", 1, KOKKOS_LAMBDA(const int) {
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
        const le::break_point_directions r{m, d + o[9], d + o[11], d + o[10], d + o[11]};
        const le::break_point_nodes nodes[2] = {{n0, d + o[12], d + o[13], below.data()}, {n1, d + o[14], d + o[15], below.data() + n0}};
        double* g = out.data() + 2 * c;
        double* h = g + slots;
        const le::break_point_gradient gradient{g, g + p0, g + p0 + packed, g + p0 + packed + n};
        const le::break_point_gradient third{h, h + p0, h + p0 + packed, h + p0 + packed + n};
        for (const bool rows : {true, false}) {
          double pairs[3], first[2] = {0.0, 0.0};
          const double value = rows ? le::break_point_positions_log_density_second(u, nodes, per_panel, r, work.data(), gradient, pairs)
                                    : le::break_point_positions_log_order_probability_second(u, nodes, per_panel, r, work.data(), gradient, pairs);
          for (int k = 0; k < m; ++k) {
            for (int i = 0; i < p0; ++i) first[k] += gradient.mean[i] * r.mean[k * p0 + i];
            for (int i = 0; rows && i < n; ++i) first[k] += gradient.y[i] * r.y[k * n + i];
          }
          const double second[2] = {pairs[0], pairs[2]};
          if (rows)
            le::break_point_positions_log_density_third(u, nodes, per_panel, r, value, first, second, work.data(), third);
          else
            le::break_point_positions_log_order_probability_third(u, nodes, per_panel, r, value, first, second, work.data(), third);
          for (int a = 0; a < c; ++a) {
            double t = 0.0;
            for (int i = 0; i < p0; ++i) t += third.mean[i] * d[o[5] + a * p0 + i];
            for (int i = 0; i < packed; ++i) t += third.covariance[i] * d[o[6] + a * packed + i];
            for (int i = 0; rows && i < n; ++i) t += third.y[i] * d[o[7] + a * n + i] + third.variance[i] * d[o[8] + a * n + i];
            out(static_cast<std::size_t>((rows ? 0 : c) + a)) = t;
          }
        }
      });
  const auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  answer a;
  for (int i = 0; i < c; ++i) {
    a.third.push_back(r(static_cast<std::size_t>(i)));
    a.order_third.push_back(r(static_cast<std::size_t>(c + i)));
  }
  return a;
}

}  // namespace break_point_positions_third_test

using namespace break_point_positions_third_test;

TEST_CASE("break_point_positions: third derivatives twice along directions against mpmath") {
  const auto first = read_cases("engine_break_point_positions.csv"), third = read_cases("engine_break_point_positions_third.csv");
  REQUIRE(first.size() == third.size());
  for (std::size_t i = 0; i < first.size(); ++i) {
    const auto& [name, f] = first[i];
    REQUIRE(third[i].first == name);
    CAPTURE(name);
    const fields& g = third[i].second;
    const answer a = evaluate(subject_of(name, f), g);
    const double error = worst(a.third, g.at("third"));
    MESSAGE("MEASURE " << name << " third " << error);
    CHECK(error < bound);
    if (!g.contains("order_third")) continue;
    const double order = worst(a.order_third, g.at("order_third"));
    MESSAGE("MEASURE " << name << " order " << order);
    CHECK(order < bound);
  }
}

TEST_CASE("break_point_positions: third derivatives of a density that is not a number") {
  const auto cases = read_cases("engine_break_point_positions.csv"), along = read_cases("engine_break_point_positions_third.csv");
  for (std::size_t i = 0; i < cases.size(); ++i) {
    if (cases[i].first != "slope2") continue;
    subject s = subject_of("slope2", cases[i].second);
    s.variance[3] = 0.0;
    const answer refused = evaluate(s, along[i].second);
    for (const double v : refused.third) CHECK(std::isnan(v));
  }
}
