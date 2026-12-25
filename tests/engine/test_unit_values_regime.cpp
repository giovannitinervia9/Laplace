// The laws of the units of hidden Markov chains of two and three states: the weights of the mixture are the predicted
// probabilities of the states, against a filter written on the host.
#include "regime_k_common.hpp"
#include "unit_values_common.hpp"

#include <map>

namespace {
using namespace unit_values_test;
constexpr double bound = 1e-14;

// The log-ratios log(pi_t(k) / pi_t(K - 1)), k < K - 1, of the predicted law of the state at every unit, with rows of
// transition probabilities gamma (K x K) and the uniform law at the first unit of a series; l the components' logs.
std::vector<host_state> host_filter(const le::row_model_spec& s, int K, const std::vector<double>& gamma,
                                    const std::vector<double>& l, int state) {
  const auto& r = s.reduction.recursion;
  const int n = static_cast<int>(s.y.size());
  std::map<std::pair<int, double>, int> units;  // by series, then time
  for (int i = 0; i < n; ++i) units[{r.series[i], r.order[i]}] = i;
  std::vector<host_state> z;
  for (int k = 0; k + 1 < K; ++k) z.push_back({state + k, std::vector<double>(n)});
  int series = -1;
  std::vector<double> pi(K);
  for (const auto& [key, i] : units) {
    if (key.first != series) pi.assign(K, 1.0 / K), series = key.first;
    for (int k = 0; k + 1 < K; ++k) z[k].value[i] = std::log(pi[k] / pi[K - 1]);
    std::vector<double> next(K, 0.0);
    double total = 0.0;
    for (int j = 0; j < K; ++j) {
      const double f = pi[j] * std::exp(l[i * K + j]);
      total += f;
      for (int k = 0; k < K; ++k) next[k] += f * gamma[j * K + k];
    }
    for (int k = 0; k < K; ++k) pi[k] = next[k] / total;
  }
  return z;
}

// a chain of K states over Poisson emissions, log mu_k the first K predictors, the log-ratios from predictor `state`
template <class List>
void check_chain(const std::string& name, const le::row_model_spec& s, int K, const std::vector<double>& x,
                 const std::vector<double>& gamma, int state) {
  const le::row_model m = le::build_row_model(s, 2 * K - 1);
  const std::vector<double> eta = host_predictors(s, x);
  const auto components = [&](int i, const double* e) {
    std::vector<double> l;
    for (int k = 0; k < K; ++k) l.push_back(log_poisson(s.y[i], std::exp(e[k])));
    return l;
  };
  std::vector<double> l;
  for (int i = 0; i < static_cast<int>(s.y.size()); ++i)
    for (double v : components(i, eta.data() + i * s.n_predictors)) l.push_back(v);
  const auto law = [&](int i, const double* e) {
    host_unit u;
    for (int k = 0; k < K; ++k) u.parameters.push_back(std::exp(e[k]));
    for (int k = 0; k + 1 < K; ++k) u.parameters.push_back(e[state + k]);
    u.components = components(i, e);
    u.log_density = log_mixture(u.components, e + state);
    return u;
  };
  const auto v = check_units<List>(name, m, s, x, law, bound, host_filter(s, K, gamma, l, state));
  CHECK(v.n_components == K);
}
}  // namespace

TEST_CASE("engine unit values: a hidden Markov chain of two states") {
  const auto d = regime_k_test::read_data("engine_regime_inner_data.csv");
  const auto s = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);
  const double stay = 1.0 / (1.0 + std::exp(-1.5));
  check_chain<regime_test::regime_distribs>("two states", s, 2, x, {stay, 1.0 - stay, 1.0 - stay, stay}, 2);
}

TEST_CASE("engine unit values: a hidden Markov chain of three states") {
  const auto s = regime_k_test::regime_k_spec(3, regime_k_test::read_data("engine_regime_k3_inner_data.csv"));
  std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 1.2, 1.8, 2.2, 1.4};
  const double* const g = x.data() + 6;
  std::vector<double> gamma(9);
  for (int j = 0, e = 0; j < 3; ++j) {
    double total = 0.0;
    for (int k = 0; k < 3; ++k) total += gamma[3 * j + k] = k == j ? 1.0 : std::exp(-g[e++]);
    for (int k = 0; k < 3; ++k) gamma[3 * j + k] /= total;
  }
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);
  check_chain<regime_k_test::regime3_distribs>("three states", s, 3, x, gamma, 3);
}
