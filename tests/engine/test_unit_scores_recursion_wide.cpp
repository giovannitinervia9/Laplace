// The scores of the units of vector-route recursions with 5 and 6 linear predictors (Student t gas_pq and gas_joint
// with formula locations), nested and crossed.
#include "recursion_wide_models.hpp"
#include "unit_scores_common.hpp"

#include <vector>

namespace {
namespace le = laplace::engine;
namespace ld = laplace::distrib;
using recursion_wide_test::gaspq_wide_spec;
using recursion_wide_test::joint_wide_spec;
using recursion_wide_test::read_model;
using recursion_wide_test::reference_file;
using unit_scores_test::check_equal_dense;
using unit_scores_test::check_scores;

using wide_list = engine_test::only_distrib<ld::student_t1_distrib>;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: gas_pq with 6 linear predictors") {
  const std::vector<double> x = read_model(reference_file, "gaspq_d0").x0;
  le::unit_score_rows results[2];
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(gaspq_wide_spec(0, crossed), ld::student_t1_distrib::n_params, 16);
    REQUIRE(m.rec.crossed == crossed);
    results[crossed ? 1 : 0] = check_scores<wide_list>(crossed ? "gaspq_d0 crossed" : "gaspq_d0 nested", m, x,
                                                       difference_bound, sum_bound);
  }
  check_equal_dense("gaspq_d0", results[0], results[1]);
}

TEST_CASE("engine unit scores: gas_joint with 5 linear predictors") {
  const std::vector<double> x = read_model(reference_file, "joint_d0").x0;
  le::unit_score_rows results[2];
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_wide_spec(0, crossed), ld::student_t1_distrib::n_params, 16);
    REQUIRE(m.rec.crossed == crossed);
    results[crossed ? 1 : 0] = check_scores<wide_list>(crossed ? "joint_d0 crossed" : "joint_d0 nested", m, x,
                                                       difference_bound, sum_bound);
  }
  check_equal_dense("joint_d0", results[0], results[1]);
}
