// Starting values of laws that declare data fields (include/laplace/distrib/generic_start.hpp):
// distrib_start_value(prototype, y, data) over binomial and betabinom, whose units carry their own size.
// Equal sizes give the start from the summary bit for bit; unequal sizes give the common-mu MLE of the
// binomial and the solution of betabinom's weighted moment equation; the wrappers forward the member.
// Host only, as every start.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/truncated.hpp>

#include <cmath>
#include <stdexcept>
#include <random>
#include <vector>

namespace ld = laplace::distrib;

namespace {

// y_i from a beta-binomial with sizes n_i: p_i ~ beta(a, b), y_i ~ binomial(n_i, p_i)
void draw_start_sample(const std::vector<double>& n, double a, double b, unsigned seed, std::vector<double>& y) {
  std::mt19937_64 g(seed);
  y.resize(n.size());
  for (std::size_t i = 0; i < n.size(); ++i) {
    const double x = std::gamma_distribution<double>(a, 1.0)(g), z = std::gamma_distribution<double>(b, 1.0)(g);
    y[i] = double(std::binomial_distribution<long>(long(n[i]), x / (x + z))(g));
  }
}

std::vector<double> unequal_sizes(int count) {
  std::vector<double> n(count);
  for (int i = 0; i < count; ++i) n[i] = double(1 + (7 * i) % 40);
  return n;
}

}  // namespace

TEST_CASE("distrib start: laws with data fields start from the units' own data") {
  std::vector<double> y;
  SUBCASE("equal sizes: the start from the summary, bit for bit") {
    const std::vector<double> n(300, 25.0);
    draw_start_sample(n, 2.0, 5.0, 11, y);
    const auto b = ld::distrib_start_value(ld::binomial_distrib{0.5, 1.0}, y, n);
    const auto b0 = ld::distrib_start_value(ld::binomial_distrib{0.5, 25.0}, y);
    CHECK(b.mu == b0.mu);
    CHECK(b.size == 25.0);
    const auto bb = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, y, n);
    const auto bb0 = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 25.0}, y);
    CHECK(bb.mu == bb0.mu);
    CHECK(bb.sigma == bb0.sigma);
    CHECK(bb.size == 25.0);
  }
  SUBCASE("unequal sizes: the binomial's common-mu MLE, sum y / sum n") {
    const auto n = unequal_sizes(400);
    draw_start_sample(n, 2.0, 5.0, 12, y);
    double sy = 0.0, sn = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) sy += y[i], sn += n[i];
    const auto b = ld::distrib_start_value(ld::binomial_distrib{0.5, 1.0}, y, n);
    CHECK(b.mu == sy / sn);
  }
  SUBCASE("unequal sizes: betabinom solves its weighted moment equation") {
    const auto n = unequal_sizes(400);
    draw_start_sample(n, 2.0, 5.0, 13, y);
    const auto bb = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, y, n);
    double sy = 0.0, sn = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) sy += y[i], sn += n[i];
    CHECK(bb.mu == sy / sn);  // the pooled proportion, not a mean of the units' proportions
    const double m = bb.mu, rho = bb.sigma / (1.0 + bb.sigma);
    REQUIRE(rho > 1e-4);
    REQUIRE(rho < 1.0 - 1e-4);
    // sum (y_i - n_i m)^2 = sum n_i m (1 - m) (1 + (n_i - 1) rho)
    double lhs = 0.0, rhs = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      lhs += (y[i] - n[i] * m) * (y[i] - n[i] * m);
      rhs += n[i] * m * (1.0 - m) * (1.0 + (n[i] - 1.0) * rho);
    }
    CHECK(std::fabs(lhs - rhs) <= 1e-12 * lhs);
  }
  SUBCASE("units of size one: rho at its floor") {
    const std::vector<double> n(50, 1.0), n2 = [] {
      std::vector<double> v(50, 1.0);
      v[0] = 0.0;  // no unit with more than one trial, sizes still unequal
      return v;
    }();
    draw_start_sample(n2, 2.0, 5.0, 14, y);
    const auto bb = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, y, n2);
    CHECK(bb.sigma / (1.0 + bb.sigma) == doctest::Approx(1e-4).epsilon(1e-12));
    // every size one: a common size, the summary route's size-one rule
    const auto b1 = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, y, n);
    CHECK(b1.sigma / (1.0 + b1.sigma) == doctest::Approx(1e-4).epsilon(1e-12));
  }
  SUBCASE("unequal sizes: rho clamped at both ends") {
    const std::vector<double> n = {10, 20, 10, 20, 10, 20, 10, 20};
    // every unit all successes: the moment equation's rho is negative, clamped to 1e-4
    const auto lo = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, n, n);
    CHECK(lo.sigma / (1.0 + lo.sigma) == doctest::Approx(1e-4).epsilon(1e-12));
    // all or nothing in each unit, mu = 1/2: the equation gives rho = 1, clamped to 1 - 1e-4
    y = {10, 0, 0, 20, 10, 0, 0, 20};
    const auto hi = ld::distrib_start_value(ld::betabinom_distrib{0.5, 1.0, 1.0}, y, n);
    CHECK(hi.mu == 0.5);
    CHECK(hi.sigma / (1.0 + hi.sigma) == doctest::Approx(1.0 - 1e-4).epsilon(1e-12));
  }
  SUBCASE("a law without data fields: the sample route, and data must be empty") {
    const std::vector<double> g = {1.2, 2.5, 1.8, 3.1, 2.4}, none, some = {1.0};
    const auto a = ld::distrib_start_value(ld::gaussian1_distrib{}, g, none), a0 = ld::distrib_start_value(ld::gaussian1_distrib{}, g);
    CHECK(a.mu == a0.mu);
    CHECK(a.sigma == a0.sigma);
    CHECK_THROWS_AS(ld::distrib_start_value(ld::gaussian1_distrib{}, g, some), std::invalid_argument);
  }
  SUBCASE("the wrappers forward the member") {
    const auto n = unequal_sizes(300);
    draw_start_sample(n, 2.0, 5.0, 15, y);
    // truncated over binomial: the parent's own start from the whole sample
    const auto tb = ld::truncated(ld::binomial_distrib{0.5, 1.0}, -1.0, 100.0);
    CHECK(ld::distrib_start_value(tb, y, n).parent.mu == ld::distrib_start_value(tb.parent, y, n).mu);
    // fixed over betabinom, sigma held: mu from the data, sigma put back
    const auto fb = ld::fixed<ld::coord_of<ld::betabinom_distrib>("sigma")>(ld::betabinom_distrib{0.5, 0.3, 1.0}, 0.3);
    const auto fs = ld::distrib_start_value(fb, y, n);
    CHECK(fs.parent.mu == ld::distrib_start_value(fb.parent, y, n).mu);
    CHECK(fs.parent.sigma == 0.3);
    // inflated zero over betabinom: the parent starts from the units off the atom, with their sizes
    using zib = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
    const zib z{.parent = ld::betabinom_distrib{0.5, 1.0, 1.0}, .atom_alr = {0.0}, .point = {0.0}};
    std::vector<double> rest, rest_n;
    for (std::size_t i = 0; i < y.size(); ++i)
      if (y[i] != 0.0) rest.push_back(y[i]), rest_n.push_back(n[i]);
    const auto zs = ld::distrib_start_value(z, y, n);
    const auto ps = ld::distrib_start_value(z.parent, rest, rest_n);
    CHECK(zs.parent.mu == ps.mu);
    CHECK(zs.parent.sigma == ps.sigma);
    CHECK(zs.atom_alr[0] == ld::distrib_start_value(z, y).atom_alr[0]);
  }
  SUBCASE("a data vector of the wrong length is refused") {
    const std::vector<double> n(10, 5.0);
    y.assign(9, 1.0);
    CHECK_THROWS_AS(ld::distrib_start_value(ld::binomial_distrib{0.5, 1.0}, y, n), std::invalid_argument);
    // the members check it too, called directly
    CHECK_THROWS_AS((ld::binomial_distrib{0.5, 1.0}.start_value(y, n)), std::invalid_argument);
    CHECK_THROWS_AS((ld::betabinom_distrib{0.5, 1.0, 1.0}.start_value(y, n)), std::invalid_argument);
    using zib = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
    const zib z{.parent = ld::betabinom_distrib{0.5, 1.0, 1.0}, .atom_alr = {0.0}, .point = {0.0}};
    CHECK_THROWS_AS(z.start_value(y, n), std::invalid_argument);
  }
  SUBCASE("no unit to estimate from: the sample route's start, bit for bit") {
    const std::vector<double> none;
    const ld::binomial_distrib b{0.5, 7.0};
    const ld::betabinom_distrib bb{0.5, 1.0, 7.0};
    const auto b1 = ld::distrib_start_value(b, none, none), b0 = ld::distrib_start_value(b, none);
    CHECK(b1.mu == b0.mu);
    CHECK(b1.size == b0.size);
    const auto bb1 = ld::distrib_start_value(bb, none, none), bb0 = ld::distrib_start_value(bb, none);
    CHECK(bb1.mu == bb0.mu);
    CHECK(bb1.sigma == bb0.sigma);
    CHECK(std::isfinite(b1.mu));
    CHECK(std::isfinite(bb1.sigma));
    // every unit at the atom of an inflated zero: the parent starts from no unit, as without data
    using zib = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
    const zib z{.parent = bb, .atom_alr = {0.0}, .point = {0.0}};
    const std::vector<double> zeros(12, 0.0), sizes = {3, 5, 8, 3, 9, 4, 3, 5, 6, 2, 7, 3};
    const auto z1 = ld::distrib_start_value(z, zeros, sizes), z0 = ld::distrib_start_value(z, zeros);
    CHECK(z1.parent.mu == z0.parent.mu);
    CHECK(z1.parent.sigma == z0.parent.sigma);
    CHECK(z1.atom_alr[0] == z0.atom_alr[0]);
    CHECK(std::isfinite(z1.parent.mu));
    // a common size of 0 (y = 0 is in its support): nothing to estimate from, the same fallback
    const std::vector<double> zero2 = {0.0, 0.0};
    CHECK(ld::distrib_start_value(b, zero2, zero2).mu == ld::distrib_start_value(b, zero2).mu);
    const auto bz = ld::distrib_start_value(bb, zero2, zero2), bz0 = ld::distrib_start_value(bb, zero2);
    CHECK(bz.mu == bz0.mu);
    CHECK(bz.sigma == bz0.sigma);
    CHECK(std::isfinite(bz.mu));
    // unequal sizes that do not sum to a positive number (not a valid sample): the same fallback
    const std::vector<double> two = {1.0, 1.0}, bad = {2.0, -2.0};
    CHECK(b.start_value(two, bad).mu == b.start_value(ld::summarize_sample(two)).mu);
  }
}
