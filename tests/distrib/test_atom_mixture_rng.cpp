// Tests for atom_mixture_distrib::rng() and distrib_rng(): inflated and adjusted count draws,
// exact single-inversion draws off removed points, extreme mass on the removed points, and
// draws over a continuous parent.

#include <doctest/doctest.h>

#include <laplace/core/config.hpp>
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace atom_mixture_rng_test {

namespace ld = laplace::distrib;

template <class D>
std::vector<double> draws(const D& d, int n, std::uint64_t seed) {
  Kokkos::View<double*> out("atom_mixture_rng_out", n);
  Kokkos::parallel_for(
      "atom_mixture_rng", Kokkos::RangePolicy<>(0, n),
      LAPLACE_KERNEL_LAMBDA(const int i) { out(i) = d.rng(seed, static_cast<std::uint64_t>(i)); });
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> result(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) result[static_cast<std::size_t>(i)] = h(i);
  return result;
}

template <class D>
void check_counts(const D& d, int last) {
  constexpr int n = 200000;
  constexpr std::uint64_t seed = 11;
  const std::vector<double> y = draws(d, n, seed);
  std::vector<int> cnt(static_cast<std::size_t>(last + 1), 0);
  int above = 0;
  int bad = 0;
  for (double v : y) {
    if (!std::isfinite(v) || v < 0.0 || std::floor(v) != v) {
      ++bad;
    } else if (v <= static_cast<double>(last)) {
      ++cnt[static_cast<std::size_t>(v)];
    } else {
      ++above;
    }
  }
  CHECK(bad == 0);
  for (int v = 0; v <= last; ++v) {
    const double P = std::exp(d.logpmf(static_cast<double>(v)));
    const double f = static_cast<double>(cnt[static_cast<std::size_t>(v)]) / static_cast<double>(n);
    const double tol = 5.0 * std::sqrt(P * (1.0 - P) / static_cast<double>(n)) + 1.0 / static_cast<double>(n);
    INFO("v = " << v << ", f = " << f << ", P = " << P);
    CHECK(std::fabs(f - P) <= tol);
  }
  {
    const double P = std::exp(ld::distrib_log_ccdf(d, static_cast<double>(last)));
    const double f = static_cast<double>(above) / static_cast<double>(n);
    const double tol = 5.0 * std::sqrt(P * (1.0 - P) / static_cast<double>(n)) + 1.0 / static_cast<double>(n);
    INFO("above = " << last << ", f = " << f << ", P = " << P);
    CHECK(std::fabs(f - P) <= tol);
  }
  int mismatches = 0;
  for (int i = n - 1; i >= 0; --i) {
    if (!(y[static_cast<std::size_t>(i)] == d.rng(seed, static_cast<std::uint64_t>(i)))) ++mismatches;
  }
  CHECK(mismatches == 0);
}

template <class D>
void check_inverse(const D& d) {
  constexpr int n = 20000;
  constexpr std::uint64_t seed = 5;
  const std::vector<double> ys = draws(d, n, seed);
  int bad_val = 0;
  int bad_atom = 0;
  int bad_bounds = 0;
  for (int i = 0; i < n; ++i) {
    ld::counter_uniform_source src{seed, static_cast<std::uint64_t>(i)};
    (void)ld::open_unit_uniform(src);
    const double u = ld::open_unit_uniform(src);
    const double y = ys[static_cast<std::size_t>(i)];
    if (!std::isfinite(y) || y < 0.0 || std::floor(y) != y) {
      ++bad_val;
      continue;
    }
    if (d.atom_at(y) >= 0) ++bad_atom;
    double a = 0.0;
    const int yi = static_cast<int>(y);
    for (int v = 0; v < yi; ++v) a += std::exp(d.logpmf(static_cast<double>(v)));
    const double b = a + std::exp(d.logpmf(y));
    if (!(u >= a - 1e-11 && u <= b + 1e-11)) ++bad_bounds;
  }
  CHECK(bad_val == 0);
  CHECK(bad_atom == 0);
  CHECK(bad_bounds == 0);
}

}  // namespace atom_mixture_rng_test

TEST_CASE("atom mixture rng: inflated counts") {
  namespace ld = laplace::distrib;
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated> d{
        .parent = ld::poisson_distrib{3.0}, .atom_alr = {-0.5}, .point = {0.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
  {
    const ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated> d{
        .parent = ld::negbin2_distrib{4.0, 0.7}, .atom_alr = {-0.5}, .point = {0.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated> d{
        .parent = ld::poisson_distrib{3.0}, .atom_alr = {-0.5, -0.5}, .point = {0.0, 2.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
}

TEST_CASE("atom mixture rng: adjusted counts") {
  namespace ld = laplace::distrib;
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{3.0}, .atom_alr = {-0.5}, .point = {0.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
  {
    const ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::negbin2_distrib{4.0, 0.7}, .atom_alr = {-0.5}, .point = {0.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{1.5}, .atom_alr = {-0.5, -0.5}, .point = {0.0, 2.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::inflated> d{
        .parent = ld::poisson_distrib{3.0}, .atom_alr = {-0.5, -0.5}, .point = {0.0, 1.0}};
    atom_mixture_rng_test::check_counts(d, 12);
  }
}

TEST_CASE("atom mixture rng: the parent off its points, by one inversion") {
  namespace ld = laplace::distrib;
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{3.0}, .atom_alr = {-800.0}, .point = {0.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{0.5}, .atom_alr = {-800.0, -800.0}, .point = {0.0, 2.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
  {
    const ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::negbin2_distrib{4.0, 0.7}, .atom_alr = {-800.0}, .point = {0.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
  {
    const ld::atom_mixture_distrib<ld::binomial_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::binomial_distrib{0.6, 5.0}, .atom_alr = {-800.0}, .point = {5.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
  {
    const ld::atom_mixture_distrib<ld::binomial_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted> d{
        .parent = ld::binomial_distrib{0.6, 5.0}, .atom_alr = {-800.0, -800.0}, .point = {0.0, 5.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted,
                                   ld::atom_mode::adjusted>
        d{.parent = ld::poisson_distrib{40.0}, .atom_alr = {-800.0, -800.0, -800.0}, .point = {38.0, 40.0, 41.0}};
    atom_mixture_rng_test::check_inverse(d);
  }
}

TEST_CASE("atom mixture rng: points that hold nearly all the mass") {
  namespace ld = laplace::distrib;
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{1e-9}, .atom_alr = {-800.0}, .point = {0.0}};
    const std::vector<double> y = atom_mixture_rng_test::draws(d, 1000, 7);
    int bad_finite = 0, bad_ge1 = 0, bad_eq1 = 0;
    for (double v : y) {
      if (!std::isfinite(v)) ++bad_finite;
      if (!(v >= 1.0)) ++bad_ge1;
      if (!(v == 1.0)) ++bad_eq1;
    }
    CHECK(bad_finite == 0);
    CHECK(bad_ge1 == 0);
    CHECK(bad_eq1 == 0);
  }
  {
    const ld::atom_mixture_distrib<ld::binomial_distrib, ld::atom_mode::adjusted> d{
        .parent = ld::binomial_distrib{1.0 - 1e-9, 5.0}, .atom_alr = {-800.0}, .point = {5.0}};
    const std::vector<double> y = atom_mixture_rng_test::draws(d, 1000, 7);
    int bad_eq4 = 0;
    for (double v : y)
      if (!(v == 4.0)) ++bad_eq4;
    CHECK(bad_eq4 == 0);
  }
  {
    const ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted> d{
        .parent = ld::poisson_distrib{1e-6}, .atom_alr = {-800.0, -800.0}, .point = {0.0, 1.0}};
    const std::vector<double> y = atom_mixture_rng_test::draws(d, 1000, 7);
    int bad_eq2 = 0;
    for (double v : y)
      if (!(v == 2.0)) ++bad_eq2;
    CHECK(bad_eq2 == 0);
  }
}

TEST_CASE("atom mixture rng: a continuous parent") {
  namespace ld = laplace::distrib;
  constexpr int n = 200000;
  const ld::atom_mixture_distrib<ld::gamma1_distrib, ld::atom_mode::adjusted> d{
      .parent = ld::gamma1_distrib{2.0, 0.5}, .atom_alr = {-0.5}, .point = {0.0}};
  const std::vector<double> y = atom_mixture_rng_test::draws(d, n, 11);
  int zeros = 0;
  int bad = 0;
  double sum = 0.0;
  for (double v : y) {
    if (!std::isfinite(v) || v < 0.0) {
      ++bad;
    } else if (v == 0.0) {
      ++zeros;
    } else {
      sum += v;
    }
  }
  CHECK(bad == 0);
  const double pi = std::exp(-0.5) / (1.0 + std::exp(-0.5));
  const double f0 = static_cast<double>(zeros) / static_cast<double>(n);
  const double se0 = std::sqrt(pi * (1.0 - pi) / static_cast<double>(n));
  CHECK(std::fabs(f0 - pi) <= 5.0 * se0);

  const int n_pos = n - zeros - bad;
  REQUIRE(n_pos > 1);
  const double mean = sum / static_cast<double>(n_pos);
  double sq = 0.0;
  for (double v : y) {
    if (std::isfinite(v) && v > 0.0) {
      const double diff = v - mean;
      sq += diff * diff;
    }
  }
  const double var = sq / static_cast<double>(n_pos - 1);
  const double se_mean = std::sqrt(var / static_cast<double>(n_pos));
  CHECK(std::fabs(mean - 2.0) <= 5.0 * se_mean);
}
