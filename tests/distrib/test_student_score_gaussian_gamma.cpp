// Student score z = T_nu^-1(F(y; theta)): gaussian1 and gamma1 against mpmath, the limit of large
// nu, and the special values.
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>

#include "student_score_reference.hpp"

namespace ld = laplace::distrib;

TEST_CASE("student score: gaussian1 against mpmath") {
  const double bound[5] = {20, 38, 49, 54, 62};
  student_score_reference_case<ld::gaussian1_distrib>("gaussian1", bound);
}

TEST_CASE("student score: gamma1 against mpmath") {
  const double bound[5] = {5, 6, 9, 36, 163};
  student_score_reference_case<ld::gamma1_distrib>("gamma1", bound);
}

TEST_CASE("student score: gamma1 of dispersion 1e-4, an ill-conditioned F") {
  const double bound[5] = {158, 95, 93, 90, 91};
  student_score_reference_case<ld::gamma1_distrib>("gamma1_ill", bound);
}

// For large nu, with x the normal score, z = x + (x^3 + x) / (4 nu) + O(nu^-2).
void student_score_large_nu(const Kokkos::View<double*>& err) {
  Kokkos::parallel_for(
      "distrib_student_score_large_nu", err.extent(0), KOKKOS_LAMBDA(const int i) {
        const ld::gamma1_distrib d{2.0, 0.5};
        const double y = 0.05 * (i + 1), nu = 1e6;
        const double x = ld::distrib_normal_score(d, y), z = ld::distrib_student_score(d, y, nu);
        const auto x1 = ld::distrib_normal_score_d1(d, y, x);
        const auto z1 = ld::distrib_student_score_d1(d, y, nu, z);
        const double c = 0.25 / nu, slope = 1.0 + c * (3.0 * x * x + 1.0), x2 = 1.0 + x * x;
        double e = Kokkos::fabs(z - x - c * x * x2);
        for (int a = 0; a < 2; ++a) e = Kokkos::fmax(e, Kokkos::fabs(z1[a] - slope * x1[a]));
        e = Kokkos::fmax(e, nu * Kokkos::fabs(z1[2] + c / nu * x * x2));
        err(i) = e / (x2 * x2 * x2);
      });
}

TEST_CASE("student score: large nu against the normal score") {
  Kokkos::View<double*> err("err", 200);
  student_score_large_nu(err);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), err);
  double worst = 0.0;
  for (int i = 0; i < 200; ++i)
    if (!(h(i) <= worst)) worst = h(i);
  MESSAGE("remainder ", worst, ", of order nu^-2 = 1e-12");
  CHECK(worst <= 1e-12);
}

void student_score_special_values(const Kokkos::View<double*>& v) {
  Kokkos::parallel_for(
      "distrib_student_score_special", 1, KOKKOS_LAMBDA(const int) {
        const ld::gamma1_distrib g{2.0, 0.5};
        const ld::gaussian1_distrib d{0.3, 1.7};
        const double nan = laplace::math::detail::quiet_nan(), inf = ld::distrib_infinity;
        v(0) = ld::distrib_student_score(g, 0.0, 4.0);
        v(1) = ld::distrib_student_score(g, inf, 4.0);
        v(2) = ld::distrib_student_score(d, 0.3 - 1.7 * 37.2, 0.3);  // |z| above the double range
        v(3) = ld::distrib_student_score(d, 0.3 + 1.7 * 37.2, 0.3);
        v(4) = ld::distrib_student_score(d, nan, 4.0);
        v(5) = ld::distrib_student_score(d, 1.0, 0.0);
        v(6) = ld::distrib_student_score(d, 1.0, -1.0);
        v(7) = ld::distrib_student_score(d, 1.0, inf);
        v(8) = ld::distrib_student_score(d, 1.0, nan);
      });
}

TEST_CASE("student score: special values") {
  Kokkos::View<double*> v("v", 9);
  student_score_special_values(v);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  CHECK(h(0) == -ld::distrib_infinity);
  CHECK(h(1) == ld::distrib_infinity);
  CHECK(h(2) == -ld::distrib_infinity);
  CHECK(h(3) == ld::distrib_infinity);
  for (int i = 4; i < 9; ++i) CHECK(std::isnan(h(i)));
}
