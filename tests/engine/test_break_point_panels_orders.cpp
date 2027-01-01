// Orders 0 to 4 with the library panels against finer panels of 14 nodes each.

#include "break_point_panels_cases.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

using namespace break_point_panels_test;

// Errors relative to the largest entry, but that of the value. With units a thousandth of the change of slope the higher
// derivatives are sums of terms that nearly cancel, so they have bounds of their own.
struct order_bounds {
  double value, gradient, second, third, star, fourth;
};
constexpr order_bounds usual{4e-9, 3e-8, 7e-7, 4e-7, 3e-6, 6e-6};     // measured 1.1e-9, 1.0e-8, 2.3e-7, 1.2e-7, 9.5e-7, 1.8e-6
constexpr order_bounds precise{8e-9, 3e-7, 8e-6, 4e-6, 6e-5, 8e-5};  // measured 2.6e-9, 9.2e-8, 2.7e-6, 1.1e-6, 2.0e-5, 2.7e-5

void check_orders(int K, const std::vector<double>& ratios, const std::vector<int>& seeds, const std::vector<bool>& closes) {
  for (const int kind : {0, 1, 2}) {
    for (const double ratio : ratios) {
      double e_val = 0.0;
      double e_grad = 0.0;
      double e_sec = 0.0;
      double e_third = 0.0;
      double e_star = 0.0;
      double e_fourth = 0.0;
      for (const bool random : {false, true}) {
        for (const int seed : seeds) {
          for (const bool close : closes) {
            const panel_case c = simulated(kind, K, random, 12, ratio, seed, close);
            const panels ref_pan = divided(c, 14, 1.0);
            REQUIRE(ref_pan.narrow);
            choice ref_ch;
            choose(c, ref_pan, false, ref_ch);
            const auto ref = evaluate(c, ref_ch.nodes, ref_pan.per_panel, seed);

            const panels pan = divided(c, 6, dt::fine_panels.limit);
            REQUIRE(pan.narrow);
            choice ch;
            choose(c, pan, true, ch);
            const auto got = evaluate(c, ch.nodes, pan.per_panel, seed);

            REQUIRE(got.size() == ref.size());
            for (std::size_t e = 0; e < ref.size(); ++e) {
              e_val = std::max(e_val, std::abs(got[e].value - ref[e].value));
              e_grad = std::max(e_grad, worst(got[e].gradient, ref[e].gradient));
              e_sec = std::max(e_sec, worst(got[e].second, ref[e].second));
              e_third = std::max(e_third, worst(got[e].third, ref[e].third));
              e_star = std::max(e_star, worst(got[e].star, ref[e].star));
              e_fourth = std::max(e_fourth, worst(got[e].fourth, ref[e].fourth));
            }
          }
        }
      }
      MESSAGE("MEASURE K " << K << " kind " << kind << " ratio " << ratio << " value " << e_val << " gradient " << e_grad
                           << " second " << e_sec << " third " << e_third << " star " << e_star << " fourth " << e_fourth);
      const order_bounds& limit = ratio < 0.005 ? precise : usual;
      CHECK(e_val < limit.value);
      CHECK(e_grad < limit.gradient);
      CHECK(e_sec < limit.second);
      CHECK(e_third < limit.third);
      CHECK(e_star < limit.star);
      CHECK(e_fourth < limit.fourth);
    }
  }
}

}  // namespace

TEST_CASE("break_point_panels: orders 0 to 4 against finer panels (K = 1)") {
  check_orders(1, {0.2, 0.04, 0.01, 0.001}, {0, 1}, {false});
}

TEST_CASE("break_point_panels: orders 0 to 4 against finer panels (K = 2)" * doctest::test_suite("slow")) {
  check_orders(2, {0.2, 0.04, 0.01}, {0}, {false, true});
}

// The panels are as wide as they may be when the rows say little, and the places of their ends decide the error: the means
// of the positions move in small steps to meet the worst.
TEST_CASE("break_point_panels: two positions that the law moves in opposite directions") {
  constexpr double opposite_value = 1e-8;     // measured 2.4e-9
  constexpr double opposite_gradient = 3e-7;  // measured 8.1e-8
  double e_val = 0.0;
  double e_grad = 0.0;
  for (const double correlation : {-0.9, -0.5, 0.0, 0.5}) {
    for (int step = 0; step < 8; ++step) {
      panel_case c = simulated(1, 2, false, 4, 0.2, 0, true);
      c.mean[3] += 0.03 * step;
      c.mean[5] += 0.05 * step;
      c.covariance[3 * 4 / 2 + 3] = 0.09;
      c.covariance[5 * 6 / 2 + 5] = 0.09;
      c.covariance[5 * 6 / 2 + 3] = 0.09 * correlation;
      choice fine;
      choice used;
      const panels fine_panels = divided(c, 14, 0.7);
      const panels used_panels = divided(c, 6, dt::fine_panels.limit);
      choose(c, fine_panels, false, fine);
      choose(c, used_panels, true, used);
      const auto ref = evaluate(c, fine.nodes, 14, 0);
      const auto got = evaluate(c, used.nodes, 6, 0);
      for (std::size_t e = 0; e < ref.size(); ++e) {
        e_val = std::max(e_val, std::abs(got[e].value - ref[e].value));
        e_grad = std::max(e_grad, worst(got[e].gradient, ref[e].gradient));
      }
    }
  }
  MESSAGE("MEASURE opposite value " << e_val << " gradient " << e_grad);
  CHECK(e_val < opposite_value);
  CHECK(e_grad < opposite_gradient);
}
