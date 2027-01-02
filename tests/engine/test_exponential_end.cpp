// The ends of the hyperparameters on functions whose ends and minima are known, with the rounding of a criterion added to V''.
#include <laplace/engine/exponential_end.hpp>
#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <vector>

namespace le = laplace::engine;
namespace lo = laplace::optimizers;

namespace {

// V = sum_a b_a exp(-r_a s_a u_a) + 2 (q - 1)^2 + k q exp(-r_0 s_0 u_0), q the last coordinate, s_a the side of the end a.
// An error of `rounding` * exp(2 r |u|), with a sign that changes from point to point, is added to V''.
struct with_ends {
  std::vector<double> b, r, s;
  double k = 0.0, rounding = 0.0;
  int calls = 0;
  using curvature_type = lo::dense_curvature_matrix;
  int ends() const { return static_cast<int>(b.size()); }
  double max_component_step(int a) const { return a < ends() ? 5.0 : std::numeric_limits<double>::infinity(); }
  double part(int a, const lo::optimizer_point& u) const { return std::exp(-r[a] * s[a] * u(a)); }
  double value(const lo::optimizer_point& u) const {
    const double q = u(ends());
    double v = 2.0 * (q - 1.0) * (q - 1.0) + k * q * part(0, u);
    for (int a = 0; a < ends(); ++a) v += b[a] * part(a, u);
    return v;
  }
  double value_gradient(const lo::optimizer_point& u, const lo::optimizer_vector& g) const {
    const double q = u(ends());
    for (int a = 0; a < ends(); ++a) g(a) = -r[a] * s[a] * (b[a] + (a == 0 ? k * q : 0.0)) * part(a, u);
    g(ends()) = 4.0 * (q - 1.0) + k * part(0, u);
    return value(u);
  }
  double value_gradient_curvature(const lo::optimizer_point& u, const lo::optimizer_vector& g, lo::dense_curvature_matrix& H) {
    const double f = value_gradient(u, g);
    ++calls;
    Kokkos::deep_copy(H, 0.0);
    for (int a = 0; a < ends(); ++a)
      H(a, a) = -r[a] * s[a] * g(a) + ((calls + a) % 2 ? 1.0 : -1.0) * rounding * std::exp(2.0 * r[a] * std::abs(u(a)));
    H(0, ends()) = H(ends(), 0) = -r[0] * s[0] * k * part(0, u);
    H(ends(), ends()) = 4.0;
    return f;
  }
};

// V = c x^2 - e x, x = exp(-u): beyond its minimum at u = log(2 c / e) it goes up to 0, before it V' falls as an exponential
struct far_minimum {
  double c, e;
  using curvature_type = lo::dense_curvature_matrix;
  double max_component_step(int) const { return 5.0; }
  double value(const lo::optimizer_point& u) const { const double x = std::exp(-u(0)); return (c * x - e) * x; }
  double value_gradient(const lo::optimizer_point& u, const lo::optimizer_vector& g) const {
    const double x = std::exp(-u(0));
    g(0) = (e - 2.0 * c * x) * x;
    return value(u);
  }
  double value_gradient_curvature(const lo::optimizer_point& u, const lo::optimizer_vector& g, lo::dense_curvature_matrix& H) const {
    const double x = std::exp(-u(0));
    H(0, 0) = (4.0 * c * x - e) * x;
    return value_gradient(u, g);
  }
};

lo::optimizer_vector point(const std::vector<double>& x) {
  lo::optimizer_vector u("u", x.size());
  for (std::size_t a = 0; a < x.size(); ++a) u(a) = x[a];
  return u;
}

constexpr double tolerance = 1e-6;

}  // namespace

TEST_CASE("exponential end: Newton reaches the ends where V'' is rounding, and says what is left") {
  with_ends v{.b = {7.0, 3.0, 0.5}, .r = {1.0, 2.0, 1.0}, .s = {1.0, -1.0, 1.0}, .k = 0.4, .rounding = 4e-16};
  const auto u0 = point({-1.0, 0.5, 0.0, 3.0});
  le::exponential_end_reader<with_ends> reader(v, tolerance);
  const auto r = lo::minimize(lo::newton_optimizer<>{}, reader, u0);
  CHECK(lo::optimizer_succeeded(r.status));
  CHECK(r.iterations <= 13);
  CHECK(r.value >= 0.0);
  CHECK(r.value <= 1.5 * tolerance);  // 0 is the limit: the decrement is all that is left, and half the tolerance is held
  CHECK(r.point(3) == doctest::Approx(1.0).epsilon(1e-5));
  REQUIRE(reader.ends().size() == 3);
  const double rate[] = {1.0, 2.0, 1.0};
  const int side[] = {1, -1, 1};
  for (int a = 0; a < 3; ++a) {
    const le::exponential_end& e = reader.ends()[a];
    CHECK(e.index == a);
    CHECK(e.rate == doctest::Approx(rate[a]).epsilon(0.02));
    CHECK(e.slope * side[a] < 0.0);
    CHECK(e.curvature() == doctest::Approx(e.rate * e.rate * e.left()));
  }
}

TEST_CASE("exponential end: a minimum that is far out is reached, and is not an end") {
  const double at = 10.0, curvature = 1e-3;  // V'' there, V(infinity) - V = V'' / 2
  const double c = 0.5 * curvature * std::exp(2.0 * at);
  for (const double start : {2.0, 5.0, 8.0}) {
    far_minimum v{.c = c, .e = 2.0 * c * std::exp(-at)};
    le::exponential_end_reader<far_minimum> reader(v, tolerance);
    const auto r = lo::minimize(lo::newton_optimizer<>{}, reader, point({start}));
    CAPTURE(start);
    CHECK(lo::optimizer_succeeded(r.status));
    CHECK(r.value - v.value(point({at})) <= tolerance);
    CHECK(std::abs(r.point(0) - at) < 0.05);  // a decrement of 1e-6 is 0.045 from the minimum
    CHECK(reader.ends().empty());
  }
}

TEST_CASE("exponential end: a search without ends has the bits of the search on the criterion") {
  struct quartic {
    using curvature_type = lo::dense_curvature_matrix;
    double max_component_step(int) const { return 5.0; }
    double value(const lo::optimizer_point& u) const { return std::pow(u(0) - 0.3, 4) + std::cosh(u(1) + 0.2 * u(0)); }
    double value_gradient(const lo::optimizer_point& u, const lo::optimizer_vector& g) const {
      const double s = std::sinh(u(1) + 0.2 * u(0));
      g(0) = 4.0 * std::pow(u(0) - 0.3, 3) + 0.2 * s, g(1) = s;
      return value(u);
    }
    double value_gradient_curvature(const lo::optimizer_point& u, const lo::optimizer_vector& g, lo::dense_curvature_matrix& H) const {
      const double q = std::cosh(u(1) + 0.2 * u(0));
      H(0, 0) = 12.0 * std::pow(u(0) - 0.3, 2) + 0.04 * q, H(0, 1) = H(1, 0) = 0.2 * q, H(1, 1) = q;
      return value_gradient(u, g);
    }
  } f;
  const auto u0 = point({3.0, -2.0});
  const auto plain = lo::minimize(lo::newton_optimizer<>{}, f, u0);
  le::exponential_end_reader<quartic> reader(f, tolerance);
  const auto read = lo::minimize(lo::newton_optimizer<>{}, reader, u0);
  CHECK(read.iterations == plain.iterations);
  CHECK(read.value == plain.value);
  CHECK(read.point(0) == plain.point(0));
  CHECK(read.point(1) == plain.point(1));
  CHECK(read.decrement == plain.decrement);
  CHECK(reader.ends().empty());
}
