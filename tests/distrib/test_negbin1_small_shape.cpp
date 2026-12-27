// The derivatives of negbin1_distrib at small shapes mu / theta, orders 1 to 6, computed inside a Kokkos kernel,
// against tests/data/reference/distrib_negbin1_small_shape.csv (mpmath from the definition). Every derivative is
// multiplied by the powers of the parameters matching its indices, and an error is measured in units of 2^-52 of the
// largest one of its order at the point. Set LAPLACE_PRINT_ERRORS=1 to print the largest errors.
#include <doctest/doctest.h>

#include <laplace/distrib/negbin1.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

namespace negbin1_small_shape {

using view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

template <int K>
LAPLACE_HD void scaled_order(const laplace::distrib::negbin1_distrib& d, double y, double* out) {
  const auto t = d.logpmf_dk<K>(y);
  for (int b = 0; b <= K; ++b) {
    double v = t[b];
    for (int i = 0; i < K - b; ++i) v *= d.mu;
    for (int i = 0; i < b; ++i) v *= d.theta;
    out[b] = v;
  }
}

// A named function with external linkage launches the kernel (not a lambda in a TEST_CASE). out(r, .) holds the
// orders one after another, K (K + 1) / 2 - 1 the place of the first component of order K.
void kernel(view2 par, view2 out) {
  Kokkos::parallel_for("negbin1_small_shape", par.extent(0), KOKKOS_LAMBDA(const int r) {
    const laplace::distrib::negbin1_distrib d{par(r, 1), par(r, 2)};
    const double y = par(r, 0);
    double v[27];
    scaled_order<1>(d, y, v);
    scaled_order<2>(d, y, v + 2);
    scaled_order<3>(d, y, v + 5);
    scaled_order<4>(d, y, v + 9);
    scaled_order<5>(d, y, v + 14);
    scaled_order<6>(d, y, v + 20);
    for (int i = 0; i < 27; ++i) out(r, i) = v[i];
  });
}

}  // namespace negbin1_small_shape

TEST_CASE("distrib negbin1: derivatives at small shapes against reference") {
  using namespace negbin1_small_shape;
  const double bound[7] = {0, 6, 5, 9, 36, 23, 66};
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_negbin1_small_shape.csv", "r");
  REQUIRE(f != nullptr);
  struct ref_value { int K, b; double hi, lo; };
  std::map<std::tuple<double, double, double>, std::vector<ref_value>> points;
  char line[512];
  std::fgets(line, sizeof line, f);
  int n_values = 0;
  while (std::fgets(line, sizeof line, f)) {
    double y;
    int K, b;
    char mu[64], th[64], hi[64], lo[64];
    REQUIRE(std::sscanf(line, "%lf,%63[^,],%63[^,],%d,%d,%63[^,],%63s", &y, mu, th, &K, &b, hi, lo) == 7);
    points[{y, std::strtod(mu, nullptr), std::strtod(th, nullptr)}].push_back(
        {K, b, std::strtod(hi, nullptr), std::strtod(lo, nullptr)});
    ++n_values;
  }
  std::fclose(f);
  REQUIRE(points.size() == 144);
  REQUIRE(n_values == 3137);
  const int n = int(points.size());
  view2 par("par", n, 3), out("out", n, 27);
  auto hp = Kokkos::create_mirror_view(par);
  int r = 0;
  for (const auto& p : points) {
    hp(r, 0) = std::get<0>(p.first);
    hp(r, 1) = std::get<1>(p.first);
    hp(r++, 2) = std::get<2>(p.first);
  }
  Kokkos::deep_copy(par, hp);
  kernel(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  double worst[7] = {};
  r = 0;
  for (const auto& p : points) {
    double scale[7] = {};
    for (const auto& v : p.second) scale[v.K] = std::fmax(scale[v.K], std::fabs(v.hi));
    for (const auto& v : p.second) {
      // a derivative of order K in mu alone overflows where the mean is below about 1e-308^(1/K)
      if (v.b == 0 && -v.K * std::log10(hp(r, 1)) > 305.0) continue;
      const double x = ho(r, v.K * (v.K + 1) / 2 - 1 + v.b);
      const double err = std::isfinite(x) ? std::fabs((x - v.hi) - v.lo) / (0x1p-52 * scale[v.K]) : INFINITY;
      worst[v.K] = std::fmax(worst[v.K], err);
      INFO("y " << hp(r, 0) << " mu " << hp(r, 1) << " theta " << hp(r, 2) << " K " << v.K << " b " << v.b << " value "
                << x << " reference " << v.hi << " error " << err);
      CHECK(err <= bound[v.K]);
    }
    ++r;
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    for (int K = 1; K <= 6; ++K) std::printf("negbin1 small shape order %d worst %.3g eps\n", K, worst[K]);
}
