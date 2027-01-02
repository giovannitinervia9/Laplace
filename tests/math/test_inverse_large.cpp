// The inverse incomplete beta functions at shapes up to 1e307, where the quantile comes from its expansion, against the
// references of tools/reference/ibeta_inv_large.py, in a Kokkos kernel on the default execution space.
#include <doctest/doctest.h>

#include "measure.hpp"

#include <laplace/math/incomplete_inverse.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <string>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace inverse_large_test {

namespace own = laplace::math::own;

// route 0: ibeta_inv(a, b, p); 1: ibetac_inv(b, a, p), whose pair is the same one exchanged;
// 2 and 3: the same two from log p
struct Pair {
  int route;
  bool second;  // 1 - x in place of x
  KOKKOS_INLINE_FUNCTION double operator()(double a, double b, double p) const {
    own::beta_inv_result s;
    if (route == 0) s = own::ibeta_inv(a, b, p);
    else if (route == 1) s = own::ibetac_inv(b, a, p);
    else if (route == 2) s = own::ibeta_inv_logp(a, b, laplace::math::log(p));
    else s = own::ibetac_inv_logq(b, a, laplace::math::log(p));
    return second != (route == 1 || route == 3) ? s.y : s.x;
  }
};

// largest error in units of 2^-53 relative, over the rows whose smaller shape is at least `smallest`
double worst_error(int route, double smallest, std::string& where) {
  // columns a, b, p, x, 1 - x: read_ref() takes the last two as hi and lo
  const auto r = bench::read_ref(std::string(LAPLACE_REFERENCE_DIR) + "/ibeta_inv_large.csv");
  double worst = 0.0;
  for (const bool second : {false, true}) {
    const auto got = bench::eval_kernel(r.x, Pair{route, second});
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (!(std::fmin(r.x[i][0], r.x[i][1]) >= smallest)) continue;
      const double ref = second ? r.lo[i] : r.hi[i];
      const double d = std::fabs(got[i] - ref);
      // a subnormal has an absolute error of half its spacing
      const double e = got[i] == got[i] ? std::fmax(0.0, d - 0x1p-1074) / ref / 0x1p-53 : INFINITY;
      if (!(d <= 0x1p-1074) && !(e <= worst)) {
        worst = e;
        where = "a " + std::to_string(r.x[i][0]) + ", b " + std::to_string(r.x[i][1]) + ", p " + std::to_string(r.x[i][2]);
      }
    }
  }
  return worst;
}

}  // namespace inverse_large_test

TEST_CASE("inverse incomplete beta at shapes from 1e10 to 1e307 against mpmath") {
  // one unit in the last place of p moves the quantile of a shape c < 1 by 1 / c of them, and one of log p by |log p| / c:
  // the rows with a shape of 0.01 have a bound of their own, and those from log p start at the shape 3
  for (int route = 0; route < 4; ++route)
    for (const double smallest : {0.0, 0.5, 3.0}) {
      if (route >= 2 && smallest < 3.0) continue;
      std::string where;
      const double worst = inverse_large_test::worst_error(route, smallest, where);
      INFO("route ", route, ", shapes from ", smallest, ": largest error ", worst, " at ", where);
      // measured, gcc: 181, 12.9 and 6.3
      CHECK(worst <= (smallest == 0.0 ? 280.0 : smallest == 0.5 ? 20.0 : 10.0));
    }
}

TEST_CASE("inverse incomplete beta: infinite shapes give NaN") {
  const double inf = INFINITY;
  for (const auto& s : {inverse_large_test::own::ibeta_inv(inf, 2.0, 0.3), inverse_large_test::own::ibeta_inv(2.0, inf, 0.3),
                        inverse_large_test::own::ibeta_inv(inf, inf, 0.3)}) {
    CHECK(std::isnan(s.x));
    CHECK(std::isnan(s.y));
  }
}
