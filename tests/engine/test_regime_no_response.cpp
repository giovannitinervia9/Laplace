// Units without a response (row_recursion::no_response) in a hidden Markov chain. The reference is the definition: the
// likelihood of the observed responses is the sum of the likelihood of all of them over the values that the missing ones
// can take, so the value, the gradient and the Hessian come from models without missing responses. The responses are
// counts with means below 12; the sum goes to 70.
#include "regime_k_common.hpp"

#include <laplace/engine/unit_values.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace regime_k_test;
using le::row_quantity;
using regime_test::regime_distribs;

constexpr int top = 70;  // the largest count of the sum

double largest(const std::vector<double>& v) {
  double m = 0.0;
  for (double e : v) m = std::max(m, std::abs(e));
  return m;
}

double largest_difference(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) m = std::max(m, std::abs(a[k] - b[k]));
  return m;
}

// value, gradient and Hessian of minus the log of sum_y exp(-F_y), y the response of the units `missing` (1 or 2)
template <class List>
le::row_assembly summed(le::row_model_spec s, int P, const std::vector<int>& missing, const std::vector<double>& x,
                        std::vector<double>& H) {
  s.reduction.recursion.no_response.clear();
  const std::size_t N = x.size();
  std::vector<double> F;
  std::vector<std::vector<double>> g, h;
  const int second = missing.size() == 2 ? top : 0;
  for (int a = 0; a <= top; ++a)
    for (int b = 0; b <= second; ++b) {
      s.y[static_cast<std::size_t>(missing[0])] = a;
      if (missing.size() == 2) s.y[static_cast<std::size_t>(missing[1])] = b;
      const le::row_model m = le::build_row_model(s, P);
      const auto r = run<List>(m, x, row_quantity::observed_information);
      F.push_back(r.value), g.push_back(r.gradient), h.push_back(regime_test::dense_information(m, r));
    }
  const double least = *std::min_element(F.begin(), F.end());
  double total = 0.0;
  for (double f : F) total += std::exp(least - f);
  le::row_assembly out;
  out.value = least - std::log(total);
  out.gradient.assign(N, 0.0), H.assign(N * N, 0.0);
  for (std::size_t q = 0; q < F.size(); ++q) {
    const double p = std::exp(least - F[q]) / total;
    for (std::size_t i = 0; i < N; ++i) out.gradient[i] += p * g[q][i];
  }
  for (std::size_t q = 0; q < F.size(); ++q) {
    const double p = std::exp(least - F[q]) / total;
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = 0; j < N; ++j)
        H[i * N + j] += p * (h[q][i * N + j] - (g[q][i] - out.gradient[i]) * (g[q][j] - out.gradient[j]));
  }
  return out;
}

template <class List>
void check_sum(const std::string& label, le::row_model_spec s, int P, const std::vector<int>& missing,
               const std::vector<double>& x) {
  std::vector<double> H;
  const le::row_assembly ref = summed<List>(s, P, missing, x, H);
  s.reduction.recursion.no_response.assign(s.y.size(), 0);
  for (int u : missing) {
    s.reduction.recursion.no_response[static_cast<std::size_t>(u)] = 1;
    s.y[static_cast<std::size_t>(u)] = std::numeric_limits<double>::quiet_NaN();
  }
  for (const bool united : {false, true}) {
    s.reduction.recursion.force_union = united;
    const le::row_model m = le::build_row_model(s, P);
    const auto a = run<List>(m, x, row_quantity::observed_information);
    const double fe = std::abs(a.value - ref.value) / std::abs(ref.value);
    const double ge = largest_difference(a.gradient, ref.gradient) / largest(ref.gradient);
    const double he = largest_difference(regime_test::dense_information(m, a), H) / largest(H);
    MESSAGE("MEASURE ", label, united ? std::string(" union") : std::string(" nested"), ": F ", fe, ", gradient ", ge,
            ", Hessian ", he);
    CHECK(fe <= 2e-15);
    CHECK(ge <= 2e-14);
    CHECK(he <= 4e-14);
    CHECK(run<List>(m, x, row_quantity::value).value == doctest::Approx(a.value).epsilon(1e-14));
  }
}

int first_of(const le::row_model_spec& s, int series) {
  const auto& r = s.reduction.recursion;
  int at = -1;
  for (std::size_t i = 0; i < r.series.size(); ++i)
    if (r.series[i] == series && (at < 0 || r.order[i] < r.order[static_cast<std::size_t>(at)])) at = static_cast<int>(i);
  return at;
}

le::row_model_spec three_states() { return regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv")); }

std::vector<double> three_states_x(const le::row_model_spec& s) {
  return read_inner_reference("engine_regime_k3_inner.csv", s.n_global + s.n_groups * s.group_width).x;
}

void refused(const le::row_model_spec& s, int P, const std::string& part) {
  std::string text;
  try {
    (void)le::build_row_model(s, P);
  } catch (const std::invalid_argument& e) {
    text = e.what();
  }
  CAPTURE(text);
  CHECK(text.find(part) != std::string::npos);
}

const std::vector<double> x2 = {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05};
}  // namespace

TEST_CASE("engine no response: a chain of 2 states against the sum over the missing counts") {
  const int P = regime_test::poisson_mixture::n_params;
  const auto s = regime2_vector_spec();
  check_sum<regime_distribs>("regime, first unit", s, P, {first_of(s, 0)}, x2);
  check_sum<regime_distribs>("regime, two units in a row", s, P, {first_of(s, 1) + 2, first_of(s, 1) + 3}, x2);
  const auto t = regime_test::regime_reference_spec();
  check_sum<regime_distribs>("regime2, first unit", t, P, {first_of(t, 0)}, x2);
  check_sum<regime_distribs>("regime2, two units in a row", t, P, {first_of(t, 1) + 2, first_of(t, 1) + 3}, x2);
}

TEST_CASE("engine no response: a chain of 3 states against the sum over the missing counts") {
  auto s = three_states();
  const auto x = three_states_x(s);
  const int P = poisson_mixture3::n_params;
  check_sum<regime3_distribs>("regime, 3 states", s, P, {first_of(s, 1) + 1}, x);
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  check_sum<regime3_distribs>("stationary law, first unit", s, P, {first_of(s, 1)}, x);
}

TEST_CASE("engine no response: a chain whose last units have no response, and a whole series without any") {
  auto s = three_states();
  const auto x = three_states_x(s);
  const int P = poisson_mixture3::n_params;
  const auto all = le::row_model_unit_law_values<regime3_distribs>(le::build_row_model(s, P), x);
  auto& r = s.reduction.recursion;
  r.no_response.assign(s.y.size(), 0);
  double observed = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    r.no_response[i] = r.series[i] == 0 || (r.series[i] == 1 && r.order[i] >= 2.0) ? 1 : 0;
    if (r.no_response[i] == 0) observed += all.log_density[i];
  }
  const le::row_model m = le::build_row_model(s, P);
  const auto a = run<regime3_distribs>(m, x, row_quantity::observed_information);
  CHECK(std::abs(a.value + observed) <= 1e-14 * std::abs(observed));  // a unit without a response tells nothing backwards
  const int u = s.n_global;                                          // the random effect of series 0
  CHECK(a.gradient[static_cast<std::size_t>(u)] == 0.0);
  const std::vector<double> H = regime_test::dense_information(m, a);
  for (std::size_t j = 0; j < x.size(); ++j) CHECK(H[static_cast<std::size_t>(u) * x.size() + j] == 0.0);
}

TEST_CASE("engine no response: the values by unit of a chain") {
  constexpr int K = 3;
  auto s = three_states();
  const auto x = three_states_x(s);
  const int P = poisson_mixture3::n_params;
  const std::size_t at = static_cast<std::size_t>(first_of(s, 1) + 1), n = s.y.size();
  // the law of the states of the series given the other responses, from the models with every count at the unit
  std::vector<double> smoothed(n * K, 0.0);
  std::vector<le::unit_law_values> each;
  std::vector<double> F;
  for (int y = 0; y <= top; ++y) {
    auto t = s;
    t.y[at] = y;
    each.push_back(le::row_model_unit_law_values<regime3_distribs>(le::build_row_model(t, P), x));
    double l = 0.0;
    for (double v : each.back().log_density) l += v;
    F.push_back(l);
  }
  const double most = *std::max_element(F.begin(), F.end());
  double total = 0.0;
  for (double f : F) total += std::exp(f - most);
  for (std::size_t q = 0; q < F.size(); ++q)
    for (std::size_t k = 0; k < n * K; ++k) smoothed[k] += std::exp(F[q] - most) / total * each[q].state_probability[k];

  s.reduction.recursion.no_response.assign(n, 0);
  s.reduction.recursion.no_response[at] = 1;
  const le::row_model m = le::build_row_model(s, P);
  const auto v = le::row_model_unit_law_values<regime3_distribs>(m, x);
  CHECK(std::isnan(v.log_density[at]));
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) sum += i == at ? 0.0 : v.log_density[i];
  CHECK(sum == doctest::Approx(-run<regime3_distribs>(m, x, row_quantity::value).value).epsilon(1e-14));
  for (std::size_t k = at * K; k < at * K + K; ++k) {
    CHECK(std::isnan(v.component_log_density[k]));
    CHECK(std::abs(v.component_probability[k] - v.component_weight[k]) <= 1e-15);
  }
  const double e = largest_difference(v.state_probability, smoothed);
  MESSAGE("MEASURE state probabilities against the sum: ", e);
  CHECK(e <= 5e-15);
}

TEST_CASE("engine no response: refusals") {
  auto s = regime2_vector_spec();
  auto& r = s.reduction.recursion;
  const int P = regime_test::poisson_mixture::n_params;
  r.no_response = {1};
  refused(s, P, "one entry per unit");
  r.no_response.assign(s.y.size(), 2);
  refused(s, P, "must be 0 or 1");
  r.no_response.assign(s.y.size(), 1);
  refused(s, P, "no unit has a response");
}
