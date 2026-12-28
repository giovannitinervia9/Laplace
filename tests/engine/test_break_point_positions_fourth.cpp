// Third and fourth derivatives of the sum over given nodes of the positions, at least one of them along a repeated
// direction, against mpmath (tools/reference/engine_break_point_positions_fourth.py).

#include "break_point_positions_cases.hpp"

#include <laplace/engine/break_point_positions_fourth.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_positions_fourth_test {

using namespace break_point_positions_test;

// Relative to the largest derivative of its kind.
constexpr double bound = 1e-9;  // 1.1e-10 with variances of the rows of 1e-6, 2.2e-13 elsewhere
// By the gradient: 2.4e-7 with those variances, from the residuals less the fitted lines, and 6.1e-13 elsewhere.
constexpr double gradient_bound = 1e-6;

constexpr int m = 2, c = 3, all = c + m, n_third = c * 3, n_pair = c * (c + 1) / 2, n_out = n_third + 2 * n_pair + 2 * c;

struct answer {
  numbers third, star, fourth;
  numbers sums, gradient;  // along each free direction, l[r_1, r_1] + l[r_2, r_2] + l[s] by the two routes
};

// The derivatives of the log-density, then those of the order probability.
std::vector<answer> evaluate(const subject& s, const fields& along) {
  const int n = static_cast<int>(s.z.size()), K = s.K, p0 = static_cast<int>(s.mean.size()), packed = p0 * (p0 + 1) / 2;
  numbers in;
  std::vector<int> interval;
  Kokkos::Array<int, 16> o{};
  std::size_t count = 0;
  const auto add = [&](const numbers& v) {
    o[count++] = static_cast<int>(in.size());
    in.insert(in.end(), v.begin(), v.end());
  };
  // The free directions, then the repeated ones.
  const auto joined = [&](const numbers& a, const numbers& b) {
    numbers v = a;
    v.insert(v.end(), b.begin(), b.end());
    return v;
  };
  const auto none = [](int size) { return numbers(static_cast<std::size_t>(m * size), 0.0); };
  for (const auto& v : {s.z, s.y, s.variance, s.mean, s.covariance, joined(along.at("along_mean"), along.at("twice_mean")),
                        joined(along.at("along_covariance"), none(packed)), joined(along.at("along_y"), along.at("twice_y")),
                        joined(along.at("along_variance"), none(n))})
    add(v);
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
  Kokkos::View<double*, Kokkos::LayoutRight> out("out", static_cast<std::size_t>(2 * n_out + slots));
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", std::max(le::break_point_positions_second_work_size(n, all), le::break_point_positions_fourth_work_size(n, c, m)));
  const int kind = s.kind, per_panel = s.per_panel, n0 = sizes[0], n1 = sizes[1];
  const double z0 = s.z0;
  Kokkos::parallel_for(
      "break_point_positions_fourth", 1, KOKKOS_LAMBDA(const int) {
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
        const le::break_point_directions both{all, d + o[5], d + o[6], d + o[7], d + o[8]};
        const le::break_point_nodes nodes[2] = {{n0, d + o[9], d + o[10], below.data()}, {n1, d + o[11], d + o[12], below.data() + n0}};
        double* g = out.data() + 2 * n_out;
        const le::break_point_gradient gradient{g, g + p0, g + p0 + packed, g + p0 + packed + n};
        for (const bool rows : {true, false}) {
          double pairs[all * (all + 1) / 2], first[all] = {}, second_free[c * m], second[3];
          le::break_point_fourth_input a;
          a.value = rows ? le::break_point_positions_log_density_second(u, nodes, per_panel, both, work.data(), gradient, pairs)
                         : le::break_point_positions_log_order_probability_second(u, nodes, per_panel, both, work.data(), gradient, pairs);
          for (int k = 0; k < all; ++k) {
            for (int i = 0; i < p0; ++i) first[k] += gradient.mean[i] * both.mean[k * p0 + i];
            for (int i = 0; i < packed; ++i) first[k] += gradient.covariance[i] * both.covariance[k * packed + i];
            for (int i = 0; rows && i < n; ++i) first[k] += gradient.y[i] * both.y[k * n + i] + gradient.variance[i] * both.variance[k * n + i];
          }
          const auto pair = [&](int i, int j) { return pairs[i * (i + 1) / 2 + j]; };
          for (int k = 0; k < m; ++k) {
            for (int i = 0; i < c; ++i) second_free[i * m + k] = pair(c + k, i);
            for (int l = 0; l <= k; ++l) second[k * (k + 1) / 2 + l] = pair(c + k, c + l);
          }
          const double star[m] = {0.7, -1.3};
          a.free = {c, both.mean, both.covariance, both.y, both.variance};
          a.repeated = {m, both.mean + c * p0, nullptr, both.y + c * n, nullptr};
          a.first_free = first;
          a.first = first + c;
          a.second_free = second_free;
          a.second = second;
          a.star = star;
          double* h = out.data() + (rows ? 0 : n_out);
          const le::break_point_fourth_output to{h, h + n_third, h + n_third + n_pair};
          if (rows)
            le::break_point_positions_log_density_fourth(u, nodes, per_panel, a, work.data(), to);
          else
            le::break_point_positions_log_order_probability_fourth(u, nodes, per_panel, a, work.data(), to);
          double* sums = h + n_third + 2 * n_pair;
          for (int i = 0; i < c; ++i)
            sums[i] = h[3 * i] + h[3 * i + 2] + star[0] * second_free[i * m] + star[1] * second_free[i * m + 1];
          const double twice[m] = {second[0], second[2]};
          if (rows)
            le::break_point_positions_log_density_third(u, nodes, per_panel, a.repeated, a.value, a.first, twice, work.data(), gradient, star);
          else
            le::break_point_positions_log_order_probability_third(u, nodes, per_panel, a.repeated, a.value, a.first, twice, work.data(), gradient, star);
          for (int k = 0; k < c; ++k) {
            double v = 0.0;
            for (int i = 0; i < p0; ++i) v += gradient.mean[i] * both.mean[k * p0 + i];
            for (int i = 0; i < packed; ++i) v += gradient.covariance[i] * both.covariance[k * packed + i];
            for (int i = 0; rows && i < n; ++i) v += gradient.y[i] * both.y[k * n + i] + gradient.variance[i] * both.variance[k * n + i];
            sums[c + k] = v;
          }
        }
      });
  const auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<answer> a(2);
  for (int i = 0; i < 2 * n_out; ++i) {
    const int j = i % n_out;
    answer& to = a[static_cast<std::size_t>(i / n_out)];
    const int last = j - n_third - 2 * n_pair;
    (j < n_third ? to.third : j < n_third + n_pair ? to.star : last < 0 ? to.fourth : last < c ? to.sums : to.gradient)
        .push_back(r(static_cast<std::size_t>(i)));
  }
  return a;
}

}  // namespace break_point_positions_fourth_test

using namespace break_point_positions_fourth_test;

TEST_CASE("break_point_positions: third and fourth derivatives along repeated directions against mpmath") {
  const auto first = read_cases("engine_break_point_positions.csv"), fourth = read_cases("engine_break_point_positions_fourth.csv");
  REQUIRE(first.size() == fourth.size());
  for (std::size_t i = 0; i < first.size(); ++i) {
    const auto& [name, f] = first[i];
    REQUIRE(fourth[i].first == name);
    const fields& g = fourth[i].second;
    const auto a = evaluate(subject_of(name, f), g);
    for (const std::string prefix : {"", "order_"}) {
      if (!g.contains(prefix + "third")) continue;
      const answer& b = a[prefix.empty() ? 0 : 1];
      const double e[4] = {worst(b.third, g.at(prefix + "third")), worst(b.star, g.at(prefix + "star")), worst(b.fourth, g.at(prefix + "fourth")),
                           worst(b.gradient, b.sums)};
      MESSAGE("MEASURE " << name << " " << prefix << " third " << e[0] << " star " << e[1] << " fourth " << e[2] << " gradient " << e[3]);
      for (int k = 0; k < 4; ++k) CHECK(e[k] < (k < 3 ? bound : gradient_bound));
    }
  }
}

TEST_CASE("break_point_positions: third and fourth derivatives of a density that is not a number") {
  const auto cases = read_cases("engine_break_point_positions.csv"), along = read_cases("engine_break_point_positions_fourth.csv");
  for (std::size_t i = 0; i < cases.size(); ++i) {
    if (cases[i].first != "slope2") continue;
    subject s = subject_of("slope2", cases[i].second);
    s.variance[3] = 0.0;
    const answer refused = evaluate(s, along[i].second)[0];
    for (const auto* v : {&refused.third, &refused.star, &refused.fourth})
      for (const double x : *v) CHECK(std::isnan(x));
  }
}
