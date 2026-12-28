// The scores of the units of GAS(1, 1) recursions: nested and crossed routes, free start and level, scaled score,
// NaN rows after a non-existent scaled score, and refusal on a non-recursive list.
#include "recursion_models.hpp"
#include "unit_scores_common.hpp"

#include <laplace/engine/recursion_model.hpp>

namespace {
using namespace unit_values_test;
using namespace unit_scores_test;
using engine_test::held_student;
using engine_test::recursive_distribs;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: gas nested and force_union") {
  std::vector<double> x;
  auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &x);
  const le::row_model m_nested = le::build_row_model(s, held_student::n_params);
  const auto r_nested = check_scores<recursive_distribs>("gas nested", m_nested, x, difference_bound, sum_bound);
  s.reduction.recursion.force_union = true;
  const le::row_model m_union = le::build_row_model(s, held_student::n_params);
  const auto r_union = check_scores<recursive_distribs>("gas force_union", m_union, x, difference_bound, sum_bound);
  check_equal_dense("gas", r_nested, r_union);
}

TEST_CASE("engine unit scores: gas crossed with firm effect") {
  std::vector<double> x;
  const auto s = engine_test::gas_crossed_spec(6, 12, 6, 12, true, 43u, &x);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  REQUIRE(m.rec.crossed);
  (void)check_scores<recursive_distribs>("gas crossed", m, x, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: gas free start and level, nested and force_union") {
  std::vector<double> x;
  auto s = engine_test::start_simulated_spec(4, 30, 1, true, 51u, &x);
  const le::row_model m_nested = le::build_row_model(s, held_student::n_params);
  const auto r_nested =
      check_scores<recursive_distribs>("start level nested", m_nested, x, difference_bound, sum_bound);
  s.reduction.recursion.force_union = true;
  const le::row_model m_union = le::build_row_model(s, held_student::n_params);
  const auto r_union =
      check_scores<recursive_distribs>("start level force_union", m_union, x, difference_bound, sum_bound);
  check_equal_dense("start level", r_nested, r_union);
}

TEST_CASE("engine unit scores: scaled score Student t") {
  const auto s = engine_test::score_reference_spec("t", 0.5);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  const std::vector<double> x = engine_test::read_score_x0("t");
  (void)check_scores<engine_test::score_distribs>("scaled score t", m, x, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: rows after a scaled score that does not exist are NaN") {
  const auto s = engine_test::score_reference_spec("poisson", 1.0);
  const le::row_model m = le::build_row_model(s, 1);
  std::vector<double> x = engine_test::read_score_x0("poisson");
  x[0] = -800.0;
  const auto r = le::row_model_unit_scores<engine_test::score_distribs>(m, x);
  const auto& rec = s.reduction.recursion;
  REQUIRE(r.n_rows == static_cast<int>(s.y.size()));
  for (int i = 0; i < r.n_rows; ++i) {
    bool first = true;
    for (int j = 0; j < r.n_rows; ++j)
      first = first && !(rec.series[static_cast<std::size_t>(j)] == rec.series[static_cast<std::size_t>(i)] &&
                         rec.order[static_cast<std::size_t>(j)] < rec.order[static_cast<std::size_t>(i)]);
    if (!first) {
      const std::size_t b = r.row_begin[static_cast<std::size_t>(i)];
      const std::size_t e = r.row_begin[static_cast<std::size_t>(i + 1)];
      CHECK(b < e);
      for (std::size_t k = b; k < e; ++k) CHECK(std::isnan(r.value[k]));
    }
  }
}

TEST_CASE("engine unit scores: a recursion needs a recursive list") {
  std::vector<double> x;
  const auto s = engine_test::gas_simulated_spec(3, 20, true, 41u, &x);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  CHECK(refusal([&] { (void)le::row_model_unit_scores<le::distrib_list<held_student>>(m, x); })
            .find("recursive_distrib_list") != std::string::npos);
}
