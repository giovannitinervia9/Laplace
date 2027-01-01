// Random draws of pig_distrib and betabinom_distrib, executed inside Kokkos kernels on the default
// execution space: goodness of fit against the mass (Pearson's chi-squared), sample mean and
// variance against mean_and_variance(), reproducibility across threads and backends, and behaviour
// at the ends of the parameters.
#include <doctest/doctest.h>

#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace count_draws_test {

namespace ld = laplace::distrib;

inline constexpr int n_draws = 20000;
inline constexpr std::uint64_t test_seed = 20270101u;

template <class D>
std::vector<double> draws(const D& d, int n, std::uint64_t seed) {
  Kokkos::View<double*> out("count_draws", n);
  Kokkos::parallel_for(
      "count_draws", Kokkos::RangePolicy<>(0, n),
      KOKKOS_LAMBDA(const int i) { out(i) = d.rng(seed, static_cast<std::uint64_t>(i)); });
  Kokkos::fence();
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(i)] = h(i);
  return y;
}

// Pearson's statistic of the draws against the mass of `law`, in standard deviations of its
// chi-squared: (X2 - k) / sqrt(2 k), k = cells - 1.
template <class D>
double chi_squared_excess(const std::vector<double>& y, const D& law) {
  const double n = static_cast<double>(y.size());
  const double upper = law.support_upper();
  std::vector<double> cell_hi;
  std::vector<double> cell_exp;
  double total_p = 0.0;
  double cur_p = 0.0;
  for (double j = 0.0; j <= upper; j += 1.0) {
    const double p = std::exp(law.logpmf(j));
    cur_p += p;
    total_p += p;
    if (n * cur_p >= 50.0) {
      cell_hi.push_back(j);
      cell_exp.push_back(n * cur_p);
      cur_p = 0.0;
    }
    const double rem_p = total_p < 1.0 ? 1.0 - total_p : 0.0;
    if (j == upper || n * rem_p < 50.0) {
      const double tail_p = cur_p + (j == upper ? 0.0 : rem_p);
      if (tail_p > 0.0) {
        if (cell_exp.empty()) {
          cell_hi.push_back(upper);
          cell_exp.push_back(n * tail_p);
        } else {
          cell_hi.back() = upper;
          cell_exp.back() += n * tail_p;
        }
      } else if (!cell_hi.empty()) {
        cell_hi.back() = upper;
      }
      break;
    }
  }
  const int cells = static_cast<int>(cell_exp.size());
  if (cells < 2) return 0.0;

  std::vector<double> obs(static_cast<std::size_t>(cells), 0.0);
  for (double v : y) {
    const auto it = std::lower_bound(cell_hi.begin(), cell_hi.end(), v);
    const std::size_t idx = (it == cell_hi.end()) ? static_cast<std::size_t>(cells - 1)
                                                  : static_cast<std::size_t>(it - cell_hi.begin());
    obs[idx] += 1.0;
  }

  double x2 = 0.0;
  for (int i = 0; i < cells; ++i) {
    const double diff = obs[static_cast<std::size_t>(i)] - cell_exp[static_cast<std::size_t>(i)];
    x2 += diff * diff / cell_exp[static_cast<std::size_t>(i)];
  }
  const double k = static_cast<double>(cells - 1);
  return (x2 - k) / std::sqrt(2.0 * k);
}

struct sample_moments {
  double mean;
  double variance;
  double m4;
};

sample_moments compute_moments(const std::vector<double>& y) {
  const double n = static_cast<double>(y.size());
  double s1 = 0.0;
  for (double v : y) s1 += v;
  const double mean = s1 / n;
  double s2 = 0.0;
  double s4 = 0.0;
  for (double v : y) {
    const double d = v - mean;
    const double d2 = d * d;
    s2 += d2;
    s4 += d2 * d2;
  }
  return {mean, s2 / (n - 1.0), s4 / n};
}

}  // namespace count_draws_test

TEST_CASE("pig: the draws follow the mass") {
  using namespace count_draws_test;
  const double cases[][2] = {
      {0.3, 0.2}, {1.0, 1.0}, {1.0, 10.0}, {30.0, 3.0}, {30.0, 300.0}, {300.0, 300.0}};
  for (const auto& c : cases) {
    const ld::pig_distrib d{c[0], c[1]};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (!(v >= 0.0 && std::isfinite(v) && v == std::floor(v))) ++bad;
    }
    {
      INFO("mu=" << d.mu << " alpha=" << d.alpha << " bad=" << bad);
      CHECK(bad == 0);
    }
    const double z = chi_squared_excess(y, d);
    {
      INFO("mu=" << d.mu << " alpha=" << d.alpha << " z=" << z);
      CHECK(z < 5.0);
    }
  }
}

TEST_CASE("betabinom: the draws follow the mass") {
  using namespace count_draws_test;
  const double cases[][3] = {
      {0.4, 0.1, 1.0}, {0.4, 0.1, 30.0}, {0.02, 3.0, 30.0}, {0.9, 0.5, 300.0}, {0.4, 0.001, 300.0}};
  for (const auto& c : cases) {
    const ld::betabinom_distrib d{c[0], c[1], c[2]};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (!(v >= 0.0 && v <= d.size && std::isfinite(v) && v == std::floor(v))) ++bad;
    }
    {
      INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " bad=" << bad);
      CHECK(bad == 0);
    }
    const double z = chi_squared_excess(y, d);
    {
      INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " z=" << z);
      CHECK(z < 5.0);
    }
  }
}

TEST_CASE("count draws: mean and variance") {
  using namespace count_draws_test;
  const double pig_cases[][2] = {{3000.0, 300.0}, {3000.0, 30000.0}, {1e6, 1e7}};
  for (const auto& c : pig_cases) {
    const ld::pig_distrib d{c[0], c[1]};
    const auto y = draws(d, n_draws, test_seed);
    const auto mv = d.mean_and_variance();
    const auto sm = compute_moments(y);
    const double se_mean = std::sqrt(mv.variance / static_cast<double>(n_draws));
    const double se_var =
        std::sqrt(std::max(0.0, sm.m4 - sm.variance * sm.variance) / static_cast<double>(n_draws));
    {
      INFO("pig mu=" << d.mu << " alpha=" << d.alpha << " sample_mean=" << sm.mean
                     << " mean=" << mv.mean << " se=" << se_mean);
      CHECK(std::fabs(sm.mean - mv.mean) <= 5.0 * se_mean);
    }
    {
      INFO("pig mu=" << d.mu << " alpha=" << d.alpha << " sample_var=" << sm.variance
                     << " var=" << mv.variance << " se=" << se_var);
      CHECK(std::fabs(sm.variance - mv.variance) <= 5.0 * se_var);
    }
  }

  const double bb_cases[][3] = {{0.4, 0.1, 3000.0}, {0.98, 0.01, 3000.0}, {0.3, 0.02, 1e6}};
  for (const auto& c : bb_cases) {
    const ld::betabinom_distrib d{c[0], c[1], c[2]};
    const auto y = draws(d, n_draws, test_seed);
    const auto mv = d.mean_and_variance();
    const auto sm = compute_moments(y);
    const double se_mean = std::sqrt(mv.variance / static_cast<double>(n_draws));
    const double se_var =
        std::sqrt(std::max(0.0, sm.m4 - sm.variance * sm.variance) / static_cast<double>(n_draws));
    {
      INFO("betabinom mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size
                           << " sample_mean=" << sm.mean << " mean=" << mv.mean
                           << " se=" << se_mean);
      CHECK(std::fabs(sm.mean - mv.mean) <= 5.0 * se_mean);
    }
    {
      INFO("betabinom mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size
                           << " sample_var=" << sm.variance << " var=" << mv.variance
                           << " se=" << se_var);
      CHECK(std::fabs(sm.variance - mv.variance) <= 5.0 * se_var);
    }
  }
}

TEST_CASE("count draws: the same on every thread") {
  using namespace count_draws_test;
  constexpr int n_check = 2000;
  constexpr bool host_acc =
      Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 Kokkos::DefaultExecutionSpace::memory_space>::accessible;
  const int max_diffs = host_acc ? 0 : 2;

  const auto check_law = [&](const std::string& name, const auto& d) {
    const auto y = draws(d, n_check, test_seed);
    int diffs = 0;
    for (int i = 0; i < n_check; ++i) {
      if (y[static_cast<std::size_t>(i)] != d.rng(test_seed, static_cast<std::uint64_t>(i))) ++diffs;
    }
    {
      INFO("law=" << name << " diffs=" << diffs << " max_diffs=" << max_diffs);
      CHECK(diffs <= max_diffs);
    }
    ld::counter_uniform_source src{test_seed, 7};
    const double a = d.rng(test_seed, 7);
    const double b = d.rng(src);
    {
      INFO("law=" << name << " index=7 a=" << a << " b=" << b);
      CHECK(a == b);
    }
  };

  check_law("pig(30, 3)", ld::pig_distrib{30.0, 3.0});
  check_law("betabinom(0.4, 0.1, 300)", ld::betabinom_distrib{0.4, 0.1, 300.0});
}

TEST_CASE("pig: the ends of the parameters") {
  using namespace count_draws_test;
  {
    const ld::pig_distrib d{4.0, 1e200};
    const auto y = draws(d, n_draws, test_seed);
    const double z = chi_squared_excess(y, ld::poisson_distrib{4.0});
    INFO("mu=" << d.mu << " alpha=" << d.alpha << " z=" << z);
    CHECK(z < 5.0);
  }
  {
    const ld::pig_distrib d{1.0, 1e-200};
    const auto y = draws(d, n_draws, test_seed);
    int nonzero = 0;
    for (double v : y) {
      if (v != 0.0) ++nonzero;
    }
    INFO("mu=" << d.mu << " alpha=" << d.alpha << " nonzero=" << nonzero);
    CHECK(nonzero == 0);
  }
  {
    const ld::pig_distrib d{1e-300, 1.0};
    const auto y = draws(d, n_draws, test_seed);
    int nonzero = 0;
    for (double v : y) {
      if (v != 0.0) ++nonzero;
    }
    INFO("mu=" << d.mu << " alpha=" << d.alpha << " nonzero=" << nonzero);
    CHECK(nonzero == 0);
  }
  {
    const ld::pig_distrib d{1e20, 1e20};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (!(std::isfinite(v) && v > 0.0 && v == std::floor(v))) ++bad;
    }
    {
      INFO("mu=" << d.mu << " alpha=" << d.alpha << " bad=" << bad);
      CHECK(bad == 0);
    }
    const auto mv = d.mean_and_variance();
    const auto sm = compute_moments(y);
    const double se = std::sqrt(mv.variance / static_cast<double>(n_draws));
    {
      INFO("mu=" << d.mu << " alpha=" << d.alpha << " sample_mean=" << sm.mean
                 << " mean=" << mv.mean << " se=" << se);
      CHECK(std::fabs(sm.mean - mv.mean) <= 5.0 * se);
    }
  }
  {
    const ld::pig_distrib d{std::numeric_limits<double>::quiet_NaN(), 1.0};
    const auto y = draws(d, 1, test_seed);
    INFO("mu=NaN alpha=1 draw=" << y[0]);
    CHECK(std::isnan(y[0]));
  }
}

TEST_CASE("betabinom: the ends of the parameters") {
  using namespace count_draws_test;
  {
    const ld::betabinom_distrib d{0.3, 1e-300, 30.0};
    const auto y = draws(d, n_draws, test_seed);
    const double z = chi_squared_excess(y, ld::binomial_distrib{0.3, 30.0});
    INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " z=" << z);
    CHECK(z < 5.0);
  }
  {
    const ld::betabinom_distrib d{0.3, 1e10, 30.0};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    int count_hi = 0;
    for (double v : y) {
      if (v == 30.0) {
        ++count_hi;
      } else if (v != 0.0) {
        ++bad;
      }
    }
    {
      INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " bad=" << bad);
      CHECK(bad == 0);
    }
    const double share = static_cast<double>(count_hi) / static_cast<double>(n_draws);
    const double tol = 5.0 * std::sqrt(0.3 * 0.7 / static_cast<double>(n_draws));
    {
      INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " share=" << share
                 << " tol=" << tol);
      CHECK(std::fabs(share - 0.3) <= tol);
    }
  }
  {
    const ld::betabinom_distrib d{0.0, 0.1, 30.0};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (v != 0.0) ++bad;
    }
    INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " bad=" << bad);
    CHECK(bad == 0);
  }
  {
    const ld::betabinom_distrib d{1.0, 0.1, 30.0};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (v != d.size) ++bad;
    }
    INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " bad=" << bad);
    CHECK(bad == 0);
  }
  {
    const ld::betabinom_distrib d{0.3, 0.1, 0.0};
    const auto y = draws(d, n_draws, test_seed);
    int bad = 0;
    for (double v : y) {
      if (v != 0.0) ++bad;
    }
    INFO("mu=" << d.mu << " sigma=" << d.sigma << " size=" << d.size << " bad=" << bad);
    CHECK(bad == 0);
  }
}
