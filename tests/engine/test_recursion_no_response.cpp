// Units without a response (row_recursion::no_response) in the score-driven recursions, whose score is taken as 0 there:
// gas against a recursion written here, and gas, gas_pq and gas_joint, with the score unscaled and scaled, against
// differences; units at the end of a series and a whole series against the model where every response is observed.
#include "recursion_outer4_common.hpp"

#include <laplace/engine/unit_values.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

using namespace engine_test;

namespace {
using le::row_quantity;

double largest(const std::vector<double>& v) {
  double m = 0.0;
  for (double e : v) m = std::max(m, std::abs(e));
  return m;
}

// the units without a response: the first of series 0, two in a row inside series 1, the last two of series 2 and the
// whole of series 3
le::row_model_spec with_gaps(le::row_model_spec s) {
  auto& r = s.reduction.recursion;
  r.no_response.assign(s.y.size(), 0);
  double last = 0.0;
  for (double t : r.order) last = std::max(last, t);
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const int g = r.series[i];
    const double t = r.order[i];
    if ((g == 0 && t == 0.0) || (g == 1 && (t == 5.0 || t == 6.0)) || (g == 2 && t >= last - 1.0) || g == 3) {
      r.no_response[i] = 1;
      s.y[i] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  return s;
}

void check_differences(const std::string& label, const le::row_model_spec& full, const std::vector<double>& x,
                       double step = 1e-5) {
  const le::row_model m = le::build_row_model(with_gaps(full), 2, 16);
  REQUIRE(static_cast<int>(x.size()) == m.n_coordinates());
  const std::size_t N = x.size();
  const auto a = run(m, x, row_quantity::observed_information);
  REQUIRE(std::isfinite(a.value));
  const std::vector<double> H = dense_information(m, a);
  const double gs = largest(a.gradient), hs = largest(H);
  double ge = 0.0, he = 0.0;
  constexpr double h = 1e-5;
  for (std::size_t j = 0; j < N; ++j) {
    std::vector<double> p = x, q = x;
    p[j] += h, q[j] -= h;
    const auto up = run(m, p, row_quantity::gradient), down = run(m, q, row_quantity::gradient);
    ge = std::max(ge, std::abs((up.value - down.value) / (2.0 * h) - a.gradient[j]) / gs);
    for (std::size_t i = 0; i < N; ++i)
      he = std::max(he, std::abs((up.gradient[i] - down.gradient[i]) / (2.0 * h) - H[j * N + i]) / hs);
  }
  MESSAGE("MEASURE ", label, ": gradient ", ge, ", Hessian ", he);
  CHECK(ge <= 2e-8);
  CHECK(he <= 3e-8);
  outer4_test::check_order4_differences<recursive_distribs>("no response, " + label, "outer", m, x, step);
}
}  // namespace

TEST_CASE("engine no response: gas against a recursion written in the test") {
  le::row_model_spec s = gas_reference_spec(true);
  const std::vector<double> x = detail::read_gas_reference_x0();
  auto& r = s.reduction.recursion;
  const std::size_t n = s.y.size();
  r.no_response.assign(n, 0);
  for (std::size_t i = 0; i < n; ++i)
    if ((r.series[i] == 0 && r.order[i] == 0.0) || (r.series[i] == 1 && (r.order[i] == 2.0 || r.order[i] == 3.0)))
      r.no_response[i] = 1;
  std::vector<std::size_t> at(n);
  for (std::size_t i = 0; i < n; ++i) at[i] = i;
  std::sort(at.begin(), at.end(), [&](std::size_t a, std::size_t b) {
    return r.series[a] != r.series[b] ? r.series[a] < r.series[b] : r.order[a] < r.order[b];
  });
  double F = 0.0, z = 0.0;
  int missing = 0;
  for (std::size_t q = 0; q < n; ++q) {
    const std::size_t i = at[q];
    if (q == 0 || r.series[i] != r.series[at[q - 1]]) z = 0.0;
    const double mu = x[0] + x[1] * s.design[1].value[i] + x[6 + static_cast<std::size_t>(r.series[i])] + z;
    const double sigma = std::exp(x[2] + x[3] * s.design[3].value[i]);
    double u = 0.0;
    if (r.no_response[i] == 0) {
      const double e = s.y[i] - mu;
      F -= std::lgamma(3.0) - std::lgamma(2.5) - 0.5 * std::log(5.0 * std::acos(-1.0)) - std::log(sigma) -
           3.0 * std::log1p(e * e / (5.0 * sigma * sigma));
      u = 6.0 * e / (5.0 * sigma * sigma + e * e);
    } else {
      ++missing;
    }
    z = x[4] * u + std::tanh(x[5]) * z;
  }
  REQUIRE(missing == 3);
  for (const bool united : {false, true}) {
    r.force_union = united;
    const double v = run(le::build_row_model(s, 2), x, row_quantity::value).value;
    MESSAGE("MEASURE gas value: ", std::abs(v - F) / std::abs(F));
    CHECK(std::abs(v - F) <= 2e-15 * std::abs(F));
  }
}

TEST_CASE("engine no response: score-driven recursions, the passes against differences") {
  std::vector<double> x;
  for (const double d : {0.0, 1.0}) {
    const auto gas = score_simulated_spec("t", 5, 20, d, 31, &x);
    check_differences("gas, score power " + std::to_string(d), gas, x);
  }
  auto pq = gaspq_simulated_spec(5, 20, 2, 2, 0, false, 17, &x);
  check_differences("gas_pq", pq, x);
  pq.reduction.recursion.score_power = 1.0;
  check_differences("gas_pq, scaled", pq, x);
  auto joint = joint_simulated_spec(5, 20, 0, 23, &x);
  // the error of the differences of the fourth order goes with the square of the step: 6.3e-8 at 1e-5
  check_differences("gas_joint", joint, x, 3e-6);
  joint.reduction.recursion.score_power = 0.5;
  check_differences("gas_joint, scaled", joint, x);
}

TEST_CASE("engine no response: the end of a series and a whole series of a score-driven recursion") {
  std::vector<double> x;
  auto s = gas_simulated_spec(4, 15, true, 5, &x);
  const auto all = le::row_model_unit_law_values<recursive_distribs>(le::build_row_model(s, 2), x);
  auto& r = s.reduction.recursion;
  r.no_response.assign(s.y.size(), 0);
  double observed = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    r.no_response[i] = r.series[i] == 3 || (r.series[i] == 1 && r.order[i] >= 9.0) ? 1 : 0;
    if (r.no_response[i] == 0) observed += all.log_density[i];
  }
  const le::row_model m = le::build_row_model(s, 2);
  const std::size_t u = static_cast<std::size_t>(s.n_global) + 3, N = x.size();  // the random effect of series 3
  for (const auto q : {row_quantity::observed_information, row_quantity::expected_information}) {
    const auto a = run(m, x, q);
    CHECK(std::abs(a.value + observed) <= 1e-13 * std::abs(observed));
    CHECK(a.gradient[u] == 0.0);
    const std::vector<double> H = dense_information(m, a);
    for (std::size_t j = 0; j < N; ++j) CHECK(H[u * N + j] == 0.0);
    CHECK(H[(u - 1) * N + u - 1] > 0.0);
  }
  const auto v = le::row_model_unit_law_values<recursive_distribs>(m, x);
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    CHECK(std::isnan(v.log_density[i]) == (r.no_response[i] == 1));
    CHECK(std::isfinite(v.recursion_level[i]));
  }
}
