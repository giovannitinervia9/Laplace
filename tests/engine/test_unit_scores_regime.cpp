// The scores of the units of hidden Markov chains of two and three states: nested and force_union routes,
// hidden_chain_distrib_list against recursive_distrib_list, and the start from the stationary law.
#include "regime_k_common.hpp"
#include "unit_scores_common.hpp"

namespace {
using namespace unit_scores_test;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: hidden Markov chain of two states") {
  using rec_list = le::recursive_distrib_list<regime_test::poisson_mixture>;
  const auto d = regime_k_test::read_data("engine_regime_inner_data.csv");
  auto s = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);

  const le::row_model m_nested = le::build_row_model(s, 3);
  const auto r_rec = check_scores<rec_list>("two states nested", m_nested, x, difference_bound, sum_bound);
  const auto r_chain = le::row_model_unit_scores<regime_test::regime_distribs>(m_nested, x);
  CHECK(r_chain.row_begin == r_rec.row_begin);
  CHECK(r_chain.coordinate == r_rec.coordinate);
  CHECK(r_chain.value == r_rec.value);

  s.reduction.recursion.force_union = true;
  const le::row_model m_union = le::build_row_model(s, 3);
  const auto r_union = check_scores<rec_list>("two states force_union", m_union, x, difference_bound, sum_bound);
  check_equal_dense("two states", r_rec, r_union);
}

TEST_CASE("engine unit scores: hidden Markov chain of three states") {
  auto s = regime_k_test::regime_k_spec(3, regime_k_test::read_data("engine_regime_k3_inner_data.csv"));
  std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 1.2, 1.8, 2.2, 1.4};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);

  const le::row_model m_nested = le::build_row_model(s, 5);
  const auto r_nested =
      check_scores<regime_k_test::regime3_distribs>("three states nested", m_nested, x, difference_bound, sum_bound);
  s.reduction.recursion.force_union = true;
  const le::row_model m_union = le::build_row_model(s, 5);
  const auto r_union = check_scores<regime_k_test::regime3_distribs>("three states force_union", m_union, x,
                                                                     difference_bound, sum_bound);
  check_equal_dense("three states", r_nested, r_union);
}

TEST_CASE("engine unit scores: hidden Markov chain of three states with stationary_law start") {
  auto s = regime_k_test::regime_k_spec(3, regime_k_test::read_data("engine_regime_k3_inner_data.csv"));
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 1.2, 1.8, 2.2, 1.4};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);

  const le::row_model m_nested = le::build_row_model(s, 5);
  const auto r_nested = check_scores<regime_k_test::regime3_distribs>("three states stationary nested", m_nested, x,
                                                                      difference_bound, sum_bound);
  CHECK(r_nested.n_rows == static_cast<int>(s.y.size()));

  s.reduction.recursion.force_union = true;
  const le::row_model m_union = le::build_row_model(s, 5);
  const auto r_union = check_scores<regime_k_test::regime3_distribs>("three states stationary force_union", m_union, x,
                                                                     difference_bound, sum_bound);
  CHECK(r_union.n_rows == static_cast<int>(s.y.size()));
  check_equal_dense("three states stationary", r_nested, r_union);
}
