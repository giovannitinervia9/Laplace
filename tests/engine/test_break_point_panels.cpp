// Bounds, pair selection, device parity and narrow-panel limits for break-point position quadrature panels.

#include "break_point_panels_cases.hpp"

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace break_point_panels_kernel_test {

using namespace break_point_panels_test;

constexpr double skip_bound = 1e-10;  // measured 1.9e-11

struct kernel_choice {
  bool narrow = false;
  std::vector<unsigned char> kept;
};

// Runs break_point_choose_panels<true> in a single-iteration kernel in the default memory space.
kernel_choice choose_on_device(const panel_case& c, const panels& pan) {
  const int n = static_cast<int>(c.z.size());
  const int K = c.K;
  const int kind = c.kind;
  const int per_panel = pan.per_panel;
  const double z0 = c.z0;
  const int n0 = static_cast<int>(pan.set[0].x.size());
  const int n1 = K == 2 ? static_cast<int>(pan.set[1].x.size()) : 0;
  const int na = n0 / per_panel;
  const int nb = K == 2 ? n1 / per_panel : 1;
  const std::size_t pairs = static_cast<std::size_t>(na) * static_cast<std::size_t>(nb);

  numbers in;
  Kokkos::Array<int, 10> o{};
  std::size_t count = 0;
  const auto add = [&](const numbers& v) {
    o[count++] = static_cast<int>(in.size());
    in.insert(in.end(), v.begin(), v.end());
  };
  add(c.z);
  add(c.y);
  add(c.variance);
  add(c.mean);
  add(c.covariance);
  add(pan.set[0].x);
  add(pan.set[0].log_weight);
  std::vector<int> iv(pan.set[0].interval.begin(), pan.set[0].interval.end());
  if (K == 2) {
    add(pan.set[1].x);
    add(pan.set[1].log_weight);
    iv.insert(iv.end(), pan.set[1].interval.begin(), pan.set[1].interval.end());
  }
  iv.push_back(0);

  Kokkos::View<double*, Kokkos::LayoutRight> data("data", in.size());
  Kokkos::View<int*, Kokkos::LayoutRight> below("below", iv.size());
  Kokkos::deep_copy(
      data, Kokkos::View<const double*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(in.data(), in.size()));
  Kokkos::deep_copy(
      below, Kokkos::View<const int*, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(iv.data(), iv.size()));
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", le::break_point_positions_work_size(n));
  Kokkos::View<double*, Kokkos::LayoutRight> bound("bound", pairs);
  Kokkos::View<unsigned char*, Kokkos::LayoutRight> kept("kept", pairs);
  Kokkos::View<int*, Kokkos::LayoutRight> result("result", 1);

  const double limit = dt::fine_panels.held_factor * dt::fine_panels.limit;
  const double within = 30.0;
  const double cut = le::detail::break_point_negligible;

  Kokkos::parallel_for(
      "break_point_choose_panels", 1, KOKKOS_LAMBDA(const int) {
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
        le::break_point_nodes nodes[2];
        nodes[0] = {n0, d + o[5], d + o[6], below.data(), nullptr};
        if (K == 2) {
          nodes[1] = {n1, d + o[7], d + o[8], below.data() + n0, nullptr};
        }
        const bool ok = le::detail::break_point_choose_panels<true>(u, nodes, per_panel, limit, within, cut, work.data(),
                                                                    bound.data(), kept.data(), nullptr);
        result(0) = ok ? 1 : 0;
      });
  Kokkos::fence();

  const auto r_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
  const auto k_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), kept);
  kernel_choice out;
  out.narrow = r_host(0) != 0;
  out.kept.assign(k_host.data(), k_host.data() + pairs);
  return out;
}

}  // namespace break_point_panels_kernel_test

using namespace break_point_panels_test;
using namespace break_point_panels_kernel_test;

TEST_CASE("break_point_panels: no term of a pair is above its bound" * doctest::test_suite("slow")) {
  constexpr double grid[7] = {-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
  const double neg_inf = -std::numeric_limits<double>::infinity();
  double gap_div_rows = std::numeric_limits<double>::infinity();
  double gap_div_order = std::numeric_limits<double>::infinity();
  double gap_coarse_rows = std::numeric_limits<double>::infinity();
  double gap_coarse_order = std::numeric_limits<double>::infinity();

  const auto check_panels = [&](const panel_case& c, const panels& pan, double& gap_rows, double& gap_order) {
    const le::break_point_subject u = view(c);
    le::detail::break_point_positions_prior p;
    le::detail::break_point_row_sums s{};
    numbers work(le::break_point_positions_work_size(u.n_rows), 0.0);
    REQUIRE(le::detail::break_point_positions_set(u, p));
    REQUIRE(le::detail::break_point_row_sums_set(u, work.data(), s));
    const int m = pan.per_panel;
    le::break_point_nodes nodes[2];
    for (int k = 0; k < c.K; ++k) {
      const auto& set = pan.set[static_cast<std::size_t>(k)];
      nodes[k] = {static_cast<int>(set.x.size()), set.x.data(), set.log_weight.data(), set.interval.data(), nullptr};
    }
    const int na = nodes[0].n_nodes / m;
    const int nb = c.K == 2 ? nodes[1].n_nodes / m : 1;
    le::detail::break_point_panel_pair q;
    for (int a = 0; a < na; ++a) {
      for (int b = 0; b < nb; ++b) {
        le::detail::break_point_panel_set(nodes[0], a * m, m, 0, q);
        if (c.K == 2) {
          le::detail::break_point_panel_set(nodes[1], b * m, m, 1, q);
        }
        if (le::detail::break_point_panels_crossed(p, q)) {
          continue;
        }
        for (const bool with_rows : {true, false}) {
          const auto look = with_rows ? le::detail::break_point_look_at_panels<true>(u, p, s, q, neg_inf)
                                      : le::detail::break_point_look_at_panels<false>(u, p, s, q, neg_inf);
          if (!std::isfinite(look.bound)) {
            CHECK(look.bound > 0.0);
            continue;
          }
          double largest = neg_inf;
          const int n_j = c.K == 2 ? 7 : 1;
          for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < n_j; ++j) {
              const double x[2] = {q.x[0] + q.half[0] * grid[i], c.K == 2 ? q.x[1] + q.half[1] * grid[j] : 0.0};
              double t[2] = {};
              double term = le::detail::break_point_positions_density(p, x, t);
              if (with_rows) {
                le::detail::break_point_rows_term w;
                term += le::detail::break_point_rows_given_positions(u, p, s, x, q.from, t, w);
              }
              largest = std::max(largest, term);
            }
          }
          const double gap = look.bound - largest;
          if (with_rows) {
            gap_rows = std::min(gap_rows, gap);
          } else {
            gap_order = std::min(gap_order, gap);
          }
          CHECK(largest <= look.bound + 1e-9 * (1.0 + std::abs(look.bound)));
        }
      }
    }
  };

  for (const int kind : {0, 1, 2}) {
    for (const int K : {1, 2}) {
      for (const double ratio : {0.2, 0.01, 0.001}) {
        for (const bool random : {false, true}) {
          const panel_case c = simulated(kind, K, random, 12, ratio, 0, false);
          check_panels(c, divided(c, 6, 1.0), gap_div_rows, gap_div_order);
          check_panels(c, divided(c, 1, 1e300), gap_coarse_rows, gap_coarse_order);
        }
      }
    }
  }
  MESSAGE("MEASURE bound gap divided rows " << gap_div_rows << " order " << gap_div_order << " coarse rows " << gap_coarse_rows
                                            << " order " << gap_coarse_order);
}

TEST_CASE("break_point_panels: the pairs left out change nothing") {
  double e_val = 0.0;
  double e_grad = 0.0;
  double e_sec = 0.0;
  double e_third = 0.0;
  double e_star = 0.0;
  double e_fourth = 0.0;

  for (const int kind : {0, 1, 2}) {
    for (const int K : {1, 2}) {
      for (const double ratio : {0.2, 0.04, 0.01}) {
        for (const bool random : {false, true}) {
          const panel_case c = simulated(kind, K, random, 12, ratio, 0, false);
          const panels pan = divided(c, 6, dt::fine_panels.limit);
          choice kept_ch;
          choice all_ch;
          choose(c, pan, true, kept_ch);
          choose(c, pan, false, all_ch);
          if (K == 2) {
            const int na = kept_ch.nodes[0].n_nodes / pan.per_panel;
            const int nb = kept_ch.nodes[1].n_nodes / pan.per_panel;
            const int total = na * nb;
            int left_out = 0;
            for (int i = 0; i < total; ++i) {
              if (kept_ch.nodes[0].kept[i] == 0) {
                ++left_out;
              }
            }
            CHECK(left_out > 0);
          }
          const auto got = evaluate(c, kept_ch.nodes, pan.per_panel, 0);
          const auto ref = evaluate(c, all_ch.nodes, pan.per_panel, 0);
          REQUIRE(got.size() == ref.size());
          for (std::size_t e = 0; e < ref.size(); ++e) {
            const double dv = std::abs(got[e].value - ref[e].value);
            const double dg = worst(got[e].gradient, ref[e].gradient);
            const double ds = worst(got[e].second, ref[e].second);
            const double dt3 = worst(got[e].third, ref[e].third);
            const double dstar = worst(got[e].star, ref[e].star);
            const double d4 = worst(got[e].fourth, ref[e].fourth);
            e_val = std::max(e_val, dv);
            e_grad = std::max(e_grad, dg);
            e_sec = std::max(e_sec, ds);
            e_third = std::max(e_third, dt3);
            e_star = std::max(e_star, dstar);
            e_fourth = std::max(e_fourth, d4);
            CHECK(dv < skip_bound);
            CHECK(dg < skip_bound);
            CHECK(ds < skip_bound);
            CHECK(dt3 < skip_bound);
            CHECK(dstar < skip_bound);
            CHECK(d4 < skip_bound);
          }
        }
      }
    }
  }
  MESSAGE("MEASURE skip value " << e_val << " gradient " << e_grad << " second " << e_sec << " third " << e_third << " star "
                                << e_star << " fourth " << e_fourth);
}

TEST_CASE("break_point_panels: the same choice in a kernel") {
  for (const int kind : {0, 2}) {
    const panel_case c = simulated(kind, 2, true, 12, 0.04, 0, false);
    const panels pan = divided(c, 6, dt::fine_panels.limit);
    const le::break_point_subject u = view(c);
    le::break_point_nodes nodes[2];
    for (int k = 0; k < 2; ++k) {
      const auto& set = pan.set[static_cast<std::size_t>(k)];
      nodes[k] = {static_cast<int>(set.x.size()), set.x.data(), set.log_weight.data(), set.interval.data(), nullptr};
    }
    const std::size_t pairs =
        static_cast<std::size_t>(nodes[0].n_nodes / pan.per_panel) * static_cast<std::size_t>(nodes[1].n_nodes / pan.per_panel);
    numbers work(le::break_point_positions_work_size(u.n_rows), 0.0);
    numbers bound(pairs, 0.0);
    std::vector<unsigned char> host_kept(pairs, 0);
    const bool host_narrow = le::detail::break_point_choose_panels<true>(
        u, nodes, pan.per_panel, dt::fine_panels.held_factor * dt::fine_panels.limit, 30.0, le::detail::break_point_negligible, work.data(),
        bound.data(), host_kept.data(), nullptr);
    const kernel_choice dev = choose_on_device(c, pan);
    MESSAGE("MEASURE kernel kind " << kind << " narrow " << dev.narrow << " pairs " << pairs);
    CHECK(dev.narrow == host_narrow);
    CHECK(dev.kept == host_kept);
  }
}

TEST_CASE("break_point_panels: panels that cannot be made narrow enough") {
  const panel_case c = simulated(0, 2, false, 12, 0.2, 0, false);
  const panels tight = divided(c, 6, 1e-6);
  CHECK_FALSE(tight.narrow);
  for (int k = 0; k < 2; ++k) {
    const auto& set = tight.set[static_cast<std::size_t>(k)];
    REQUIRE(!set.x.empty());
    for (std::size_t i = 0; i < set.x.size(); ++i) {
      CHECK(std::isfinite(set.x[i]));
      CHECK(std::isfinite(set.log_weight[i]));
      if (i > 0) {
        CHECK(set.x[i] > set.x[i - 1]);
      }
    }
  }
  const panels ok = divided(c, 6, 1.0);
  CHECK(ok.narrow);
  MESSAGE("MEASURE narrow tight " << tight.set[0].x.size() << " " << tight.set[1].x.size() << " ok " << ok.set[0].x.size() << " "
                                  << ok.set[1].x.size());
}
