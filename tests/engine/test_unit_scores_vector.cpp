// The scores of the units with a vector response: bivariate Gaussian (complete and with missing components),
// bivariate Student t, and Dirichlet.
#include "unit_scores_common.hpp"
#include "vector_instances.hpp"
#include "vector_unit_common.hpp"

namespace {
using namespace unit_scores_test;
using vector_unit_test::dir_t;
using vector_unit_test::mvg1_t;
using vector_unit_test::mvt1_t;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;

template <class D>
vector_unit_test::vector_case<D> with_law(vector_unit_test::vector_case<D> c) {
  c.model.distrib_instance = le::make_row_distrib_instance(c.law);
  return c;
}
}  // namespace

TEST_CASE("engine unit scores: bivariate Gaussian, complete and with missing components") {
  const auto complete = vector_unit_test::make_model_mvgaussian1();
  for (const bool missing : {false, true}) {
    const auto c = with_law(missing ? vector_unit_test::with_missing(complete) : complete);
    (void)check_scores<le::distrib_list<mvg1_t>>(c.name, c.model, c.x, difference_bound, sum_bound);
  }
}

TEST_CASE("engine unit scores: bivariate Student t") {
  const auto c = with_law(vector_unit_test::make_model_mvstudent_t1());
  (void)check_scores<le::distrib_list<mvt1_t>>(c.name, c.model, c.x, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: Dirichlet") {
  const auto c = with_law(vector_unit_test::make_model_dirichlet());
  (void)check_scores<le::distrib_list<dir_t>>(c.name, c.model, c.x, difference_bound, sum_bound);
}
