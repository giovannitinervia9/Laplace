// The quantile of a count where neighbouring doubles are more than 1 apart (above 2^53): the search ends, and gives the
// quantile of the normal limit with its first correction, in a Kokkos kernel on the default execution space.
#include <doctest/doctest.h>

#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/poisson.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <vector>

namespace quantile_large_counts_test {

namespace ld = laplace::distrib;

template <class D>
std::vector<double> quantiles(const D& d, const std::vector<double>& p) {
  Kokkos::View<double*> in("p", p.size()), out("q", p.size());
  auto h = Kokkos::create_mirror_view(in);
  for (std::size_t i = 0; i < p.size(); ++i) h(i) = p[i];
  Kokkos::deep_copy(in, h);
  Kokkos::parallel_for(
      "quantile_large_counts", Kokkos::RangePolicy<>(0, p.size()),
      KOKKOS_LAMBDA(const int i) { out(i) = ld::distrib_quantile(d, in(i)); });
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return std::vector<double>(ho.data(), ho.data() + p.size());
}

// standard normal quantiles of these probabilities, from mpmath
inline const std::vector<double> probabilities = {1e-10, 0.025, 0.5, 0.8413447460685429, 0.999};
inline const std::vector<double> z = {-6.3613408896974226, -1.959963984540054, 0.0, 1.0, 3.0902323061678136};

// largest |quantile - normal limit| in units of the standard deviation, beyond one count and the spacing of the doubles
template <class D>
double worst_distance(const D& d, double mean, double sd, double skewness) {
  const auto q = quantiles(d, probabilities);
  const double spacing = std::nextafter(mean, INFINITY) - mean;
  double worst = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    const double limit = mean + sd * (z[i] + skewness * (z[i] * z[i] - 1.0) / 6.0);
    const double e = std::fmax(0.0, std::fabs(q[i] - limit) - std::fmax(1.0, 2.0 * spacing)) / sd;
    worst = q[i] == q[i] ? std::fmax(worst, e) : INFINITY;
  }
  return worst;
}

}  // namespace quantile_large_counts_test

TEST_CASE("quantile of a count above 2^53: poisson") {
  using namespace quantile_large_counts_test;
  for (const double mean : {1e14, 1e16, 1e18, 1e20, 1e24, 1e28, 1e40, 1e100, 1e300}) {
    const double worst = worst_distance(ld::poisson_distrib{mean}, mean, std::sqrt(mean), 1.0 / std::sqrt(mean));
    INFO("mean ", mean, ": ", worst);
    CHECK(worst <= 0.0);
  }
}

TEST_CASE("quantile of a count above 2^53: binomial") {
  using namespace quantile_large_counts_test;
  for (const double n : {1e16, 1e18, 1e22}) {
    const double v = n * 0.3 * 0.7;
    const double worst = worst_distance(ld::binomial_distrib{0.3, n}, n * 0.3, std::sqrt(v), 0.4 / std::sqrt(v));
    INFO("size ", n, ": ", worst);
    CHECK(worst <= 0.0);
  }
}
