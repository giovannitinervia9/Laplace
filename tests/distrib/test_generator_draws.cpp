// Random draws of pseudohuber_distrib, of vonmises_distrib and of pig_distrib given that it is positive, in Kokkos
// kernels on the default execution space: Pearson's chi-squared against the distribution function or the mass, which
// take no part in the generators, moments, the ends of the parameters, and the same draws as a loop on the host.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/vonmises.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace generator_draws_test {

namespace ld = laplace::distrib;

inline constexpr int n_draws = 20000;
inline constexpr std::uint64_t test_seed = 20270102u;

template <class D>
std::vector<double> draws(const D& d, int n = n_draws) {
  Kokkos::View<double*> out("generator_draws", n);
  Kokkos::parallel_for(
      "generator_draws", Kokkos::RangePolicy<>(0, n),
      KOKKOS_LAMBDA(const int i) { out(i) = d.rng(test_seed, static_cast<std::uint64_t>(i)); });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return std::vector<double>(h.data(), h.data() + n);
}

// (X2 - k) / sqrt(2 k) over the k + 1 cells cut at `edges`, F the distribution function
template <class Cdf>
double chi_squared_excess(std::vector<double> y, const std::vector<double>& edges, Cdf F) {
  std::sort(y.begin(), y.end());
  const double n = static_cast<double>(y.size());
  double x2 = 0.0, before = 0.0, counted = 0.0;
  int cells = 0;
  for (std::size_t i = 0; i <= edges.size(); ++i) {
    const bool last = i == edges.size();
    const double p = last ? 1.0 : F(edges[i]);
    const double c = last ? n : static_cast<double>(std::upper_bound(y.begin(), y.end(), edges[i]) - y.begin());
    const double expected = n * (p - before);
    if (expected < 20.0 && !last) continue;  // joined to the next cell
    if (expected > 0.0) {
      x2 += (c - counted - expected) * (c - counted - expected) / expected;
      ++cells;
    }
    before = p;
    counted = c;
  }
  return cells > 1 ? (x2 - (cells - 1)) / std::sqrt(2.0 * (cells - 1)) : INFINITY;
}

// 31 edges from lo to hi
inline std::vector<double> grid(double lo, double hi) {
  std::vector<double> e;
  for (int i = 0; i <= 30; ++i) e.push_back(lo + (hi - lo) * i / 30.0);
  return e;
}

// the draws of a law of the positive counts against the mass of `law` divided by 1 - mass(0)
inline double positive_excess(const std::vector<double>& y, const ld::pig_distrib& law) {
  const double kept = -std::expm1(law.logpmf(0.0));
  std::vector<double> edges, F;
  double acc = 0.0;
  for (double k = 1.0; k < 2000.0 && acc < 0.995; k += 1.0) {
    acc += std::exp(law.logpmf(k)) / kept;
    edges.push_back(k);
    F.push_back(acc);
  }
  return chi_squared_excess(y, edges, [&](double e) { return F[static_cast<std::size_t>(e) - 1]; });
}

template <class D>
int differing_from_host(const D& d) {
  const auto y = draws(d, 2000);
  int differ = 0;
  for (int i = 0; i < 2000; ++i) {
    const double h = d.rng(test_seed, static_cast<std::uint64_t>(i)), v = y[static_cast<std::size_t>(i)];
    if (!(std::fabs(h - v) <= 1e-9 * (1.0 + std::fabs(h)))) ++differ;
  }
  return differ;
}

}  // namespace generator_draws_test

TEST_CASE("generator draws: pseudohuber") {
  using namespace generator_draws_test;
  for (const double nu : {1e-3, 0.1, 1.0, 3.9, 10.0, 1e4}) {
    const ld::pseudohuber_distrib d{1.0, 2.0, nu};
    const auto y = draws(d);
    const double excess = chi_squared_excess(y, grid(-5.0, 7.0), [&](double e) { return ld::distrib_cdf(d, e); });
    INFO("nu ", nu, ": ", excess);
    CHECK(excess < 5.0);
  }
}

TEST_CASE("generator draws: pseudohuber at the limits in nu") {
  using namespace generator_draws_test;
  // standard deviation sigma at every nu; the Laplace law below and the normal one above
  for (const double nu : {1e-300, 1e-12, 1e12, 1e300}) {
    const ld::pseudohuber_distrib d{0.0, 1.0, nu};
    const auto y = draws(d);
    const auto cdf = [&](double e) {
      if (nu > 1.0) return 0.5 * std::erfc(-e / std::sqrt(2.0));
      const double tail = 0.5 * std::exp(-std::sqrt(2.0) * std::fabs(e));
      return e < 0.0 ? tail : 1.0 - tail;
    };
    const double excess = chi_squared_excess(y, grid(-3.0, 3.0), cdf);
    INFO("nu ", nu, ": ", excess);
    CHECK(excess < 5.0);
  }
}

TEST_CASE("generator draws: vonmises") {
  using namespace generator_draws_test;
  // kappa is 50 between s = 0.1414 and s = 0.1424; at mu = 2.5 the law crosses the cut of the circle
  for (const double s : {1e-6, 0.1, 0.1414, 0.1424, 0.5, 1.0, 3.0, 40.0})
    for (const double mu : {0.0, 2.5, 10.0}) {
      const ld::vonmises_distrib d{mu, s};
      const auto y = draws(d);
      int outside = 0;
      for (const double v : y) outside += !(std::fabs(v) <= d.support_upper());
      const double at = std::remainder(mu, 6.283185307179586), w = std::fmin(3.0 * s, 3.1);
      const double excess = chi_squared_excess(y, grid(std::fmax(at - w, -3.1), std::fmin(at + w, 3.1)),
                                               [&](double e) { return ld::distrib_cdf(d, e); });
      INFO("mu ", mu, " s ", s, ": ", excess, ", outside ", outside);
      CHECK(outside == 0);
      CHECK(excess < 5.0);
    }
}

TEST_CASE("generator draws: vonmises on the two sides of kappa = 50 is one function of the uniform number") {
  using namespace generator_draws_test;
  namespace dv = ld::detail_vonmises_distrib;
  for (const double q : {1e-15, 1e-9, 1e-3, 0.1, 0.4, 0.5}) {
    const double s = 0.1421;
    const double below = dv::centred_upper_quantile(std::nextafter(50.0, 0.0), s, q), above = dv::centred_upper_quantile(50.0, s, q);
    INFO("q ", q, ": ", below, " and ", above);
    CHECK(std::fabs(below - above) <= 1e-13 + 1e-16 / q);
  }
}

TEST_CASE("generator draws: pig given that it is positive, by the wrappers") {
  using namespace generator_draws_test;
  const double cases[][2] = {{0.01, 0.001}, {0.01, 0.1}, {1.0, 0.1}, {1.0, 1.0}, {1.0, 100.0}, {30.0, 3.0}, {30.0, 300.0}};
  for (const auto& c : cases) {
    const ld::pig_distrib p{c[0], c[1]};
    const auto t = draws(ld::truncated(p, 0.0, INFINITY, true));
    const double excess = positive_excess(t, p);
    INFO("mu ", p.mu, " alpha ", p.alpha, ": ", excess);
    CHECK(*std::min_element(t.begin(), t.end()) >= 1.0);
    CHECK(excess < 5.0);

    ld::atom_mixture_distrib<ld::pig_distrib, ld::adjusted> z{};
    z.parent = p;
    z.point[0] = 0.0;
    z.atom_alr[0] = -1.0;  // the mass of 0 is 1 / (1 + e)
    auto a = draws(z);
    const auto zeros = static_cast<double>(std::count(a.begin(), a.end(), 0.0));
    a.erase(std::remove(a.begin(), a.end(), 0.0), a.end());
    const double mass = 1.0 / (1.0 + std::exp(1.0));
    CHECK(std::fabs(zeros / n_draws - mass) <= 5.0 * std::sqrt(mass * (1.0 - mass) / n_draws));
    const double excess_adjusted = positive_excess(a, p);
    INFO("adjusted: ", excess_adjusted);
    CHECK(excess_adjusted < 5.0);
  }
}

TEST_CASE("generator draws: pig at other windows inverts the quantile, and at the ends of its parameters") {
  using namespace generator_draws_test;
  const ld::pig_distrib p{3.0, 2.0};
  const auto w = ld::truncated(p, 1.0, 6.0, true);
  const auto y = draws(w, 200);
  for (int i = 0; i < 200; ++i)
    CHECK(y[static_cast<std::size_t>(i)] == ld::rng_by_inversion(w, test_seed, static_cast<std::uint64_t>(i)));
  for (const auto& [mu, alpha] : {std::pair{1e-300, 1.0}, {1.0, 1e-200}, {1.0, 1e200}, {1e20, 1e20}}) {
    // built by hand: truncated() refuses a window whose mass is below the smallest double
    const auto e = draws(ld::truncated_distrib<ld::pig_distrib>{{}, {mu, alpha}, 0.0, INFINITY, true}, 2000);
    int bad = 0;
    double largest = 0.0;
    for (const double v : e) {
      bad += !(v >= 1.0 && v == std::floor(v));
      largest = std::fmax(largest, v);
    }
    INFO("mu ", mu, " alpha ", alpha, " largest ", largest);
    CHECK(bad == 0);
    if (mu < 1e-200) CHECK(largest == 1.0);
  }
}

TEST_CASE("generator draws: the same on any thread and backend") {
  using namespace generator_draws_test;
  CHECK(differing_from_host(ld::pseudohuber_distrib{1.0, 2.0, 0.7}) == 0);
  CHECK(differing_from_host(ld::vonmises_distrib{1.0, 0.1}) == 0);
  CHECK(differing_from_host(ld::vonmises_distrib{1.0, 1.0}) == 0);
  CHECK(differing_from_host(ld::truncated(ld::pig_distrib{3.0, 2.0}, 0.0, INFINITY, true)) == 0);
}

TEST_CASE("generator draws: parameters outside their domain give NaN") {
  using namespace generator_draws_test;
  CHECK(std::isnan(ld::pseudohuber_distrib{0.0, 1.0, NAN}.rng(1, 1)));
  CHECK(std::isnan(ld::pseudohuber_distrib{0.0, 1.0, -1.0}.rng(1, 1)));
  CHECK(std::isnan(ld::vonmises_distrib{0.0, NAN}.rng(1, 1)));
  CHECK(std::isnan(ld::vonmises_distrib{NAN, 1.0}.rng(1, 1)));
}
