// The scores of the units of plain models: Gaussian with groups, weights and offset (also against the closed form),
// two crossed groupings, a shared coordinate block, Student t, and the refusals.
#include "engine_instances.hpp"
#include "unit_scores_common.hpp"

#include <laplace/distrib/bernoulli.hpp>

namespace {
using namespace unit_values_test;
using namespace unit_scores_test;
using engine_test::engine_distribs;
using discrete_distribs = le::distrib_list<ld::bernoulli_distrib>;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
constexpr double closed_form_bound = 1e-15;

double logistic(double eta) { return 1.0 / (1.0 + std::exp(-eta)); }

le::row_model_spec bt_spec(int A, int n_games, int n_self, std::uint64_t seed) {
  engine_test::rng r(seed);
  const int n = n_games + n_self;
  const double alpha = 0.3;
  std::vector<double> z(A);
  for (int a = 0; a < A; ++a) z[a] = 0.8 * r.norm();

  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = 0;
  m.n_global = 1;
  m.n_groups = A;
  m.group_width = 1;
  m.group.resize(n);
  m.crossed.resize(1);
  m.crossed[0].n_groups = A;
  m.crossed[0].width = 1;
  m.crossed[0].block = 0;
  m.crossed[0].group.resize(n);
  m.y.resize(n);

  for (int g = 0; g < n_games; ++g) {
    const int w = static_cast<int>(r.next() % A);
    int l = static_cast<int>(r.next() % A);
    while (l == w) l = static_cast<int>(r.next() % A);
    m.group[g] = w;
    m.crossed[0].group[g] = l;
    const double p = logistic(alpha + z[w] - z[l]);
    m.y[g] = r.unif() < p ? 1.0 : 0.0;
  }
  for (int g = n_games; g < n; ++g) {
    const int w = static_cast<int>(r.next() % A);
    m.group[g] = w;
    m.crossed[0].group[g] = w;
    const double p = logistic(alpha);
    m.y[g] = r.unif() < p ? 1.0 : 0.0;
  }

  const std::vector<double> one(n, 1.0), minus_one(n, -1.0);
  m.design = {le::design_column(0, one, 0), le::design_group_effect(m, 0, one, 0),
              le::design_crossed_effect(m, 1, 0, minus_one, 0)};
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 0;
  nd.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::logit};
  m.nodes = {nd};
  m.param_value = {1};
  return m;
}

std::vector<double> bt_point(int A) {
  std::vector<double> x(static_cast<std::size_t>(1 + A));
  x[0] = 0.2;
  for (int a = 0; a < A; ++a) x[static_cast<std::size_t>(1 + a)] = 0.1 * ((a % 5) - 2);
  return x;
}
}  // namespace

TEST_CASE("engine unit scores: Gaussian with groups, weights and an offset") {
  auto s = engine_test::gauss2_spec(200, 12, 5u);
  for (int i = 0; i < 200; ++i) s.weight.push_back(0.5 + 0.01 * (i % 150));
  s.offset.resize(2);
  for (int i = 0; i < 200; ++i) s.offset[0].push_back(0.3 * std::cos(i));
  const le::row_model m = le::build_row_model(s, 2);
  const std::vector<double> x = padded({1.0, 0.5, -0.3, 0.8}, m);
  const auto r = check_scores<engine_distribs>("weights", m, x, difference_bound, sum_bound);
  CHECK(r.group == s.group);

  const std::vector<double> eta = host_predictors(s, x);
  const int n = static_cast<int>(s.y.size()), N = m.n_coordinates();
  std::vector<double> expected(static_cast<std::size_t>(n) * static_cast<std::size_t>(N), 0.0);
  for (const auto& d : s.design) {
    for (std::size_t e = 0; e < d.value.size(); ++e) {
      if (d.coefficient[e] < 0) continue;
      const int i = static_cast<int>(e / static_cast<std::size_t>(d.width));
      const double mu = eta[static_cast<std::size_t>(2 * i)];
      const double sigma = std::exp(eta[static_cast<std::size_t>(2 * i + 1)]);
      const double res = (s.y[static_cast<std::size_t>(i)] - mu) / sigma;
      const double dl_deta = d.predictor == 0 ? res / sigma : res * res - 1.0;
      expected[static_cast<std::size_t>(i) * static_cast<std::size_t>(N) +
               static_cast<std::size_t>(d.coefficient[e])] += dl_deta * d.value[e];
    }
  }
  check_error("weights", "closed form", error_of(dense(r), expected), closed_form_bound);
}

TEST_CASE("engine unit scores: two crossed groupings") {
  const auto s = engine_test::crossed_spec(300, 15, 9, 7u);
  const le::row_model m = le::build_row_model(s, 2);
  (void)check_scores<engine_distribs>("crossed", m, padded({1.0, 0.5, -0.3, 0.8}, m), difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: two groupings reading one block") {
  const auto s = bt_spec(8, 40, 6, 101);
  const le::row_model m = le::build_row_model(s, 1);
  (void)check_scores<discrete_distribs>("shared block", m, bt_point(8), difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: Student t") {
  const auto s = engine_test::student_spec(150, 9u);
  const le::row_model m = le::build_row_model(s, 3);
  (void)check_scores<engine_distribs>("student", m, {1.0, 0.5, -0.3, 0.8, 1.6}, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: refusals") {
  const auto s = engine_test::gauss_spec(40, 4, 3u);
  le::row_model m = le::build_row_model(s, 2);
  CHECK(refusal([&] { (void)le::row_model_unit_scores<engine_distribs>(m, {1.0, 2.0}); }) != "");
  m.distrib = 7;
  CHECK(refusal([&] { (void)le::row_model_unit_scores<engine_distribs>(m, padded({}, m)); })
            .find("the distrib index is outside the list") != std::string::npos);
  m.distrib = engine_test::STUDENT;
  CHECK(refusal([&] { (void)le::row_model_unit_scores<engine_distribs>(m, padded({}, m)); }) != "");
}
