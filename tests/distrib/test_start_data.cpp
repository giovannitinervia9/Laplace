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
  }
}
