// Vector-route recursions with 5 and 6 linear predictors (Student t gas_pq and gas_joint): outer passes of orders 3
// and 4 against mpmath, nested and crossed.
#include "recursion_wide_models.hpp"

using namespace recursion_wide_test;

constexpr double outer_bound = 5e-14;

TEST_CASE("engine: wide gas_pq with 6 linear predictors, outer passes against mpmath") {
  using List = engine_test::only_distrib<ld::student_t1_distrib>;
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "gaspq_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(gaspq_wide_spec(d, crossed), ld::student_t1_distrib::n_params, 16);
      REQUIRE(m.rec.crossed == crossed);
      const model_reference ref = read_model(reference_file, name);
      if (d == 1 && !le::detail_recursion::score_scaling_compiled<ld::student_t1_distrib, 5>()) {
        CHECK_THROWS_AS(outer4_test::run_list<List>(m, ref.x0, le::row_quantity::value), std::invalid_argument);
        continue;
      }
      check_outer<List>(name + (crossed ? " crossed" : " nested"), m, ref, outer_bound);
    }
}

TEST_CASE("engine: wide gas_joint with 5 linear predictors, outer passes against mpmath") {
  using List = engine_test::only_distrib<ld::student_t1_distrib>;
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "joint_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(joint_wide_spec(d, crossed), ld::student_t1_distrib::n_params, 16);
      REQUIRE(m.rec.crossed == crossed);
      const model_reference ref = read_model(reference_file, name);
      if (d == 1 && !le::detail_recursion::score_scaling_compiled<ld::student_t1_distrib, 5>()) {
        CHECK_THROWS_AS(outer4_test::run_list<List>(m, ref.x0, le::row_quantity::value), std::invalid_argument);
        continue;
      }
      check_outer<List>(name + (crossed ? " crossed" : " nested"), m, ref, outer_bound);
    }
}
