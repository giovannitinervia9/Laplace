// The scores of the units with a parameter given by a formula: a logistic curve of time with a random asymptote, and two
// latent classes that read four linear predictors each.
#include "engine_instances.hpp"
#include "latent_class_common.hpp"
#include "unit_scores_common.hpp"

namespace {
constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: a parameter given by a formula") {
  using namespace unit_values_test;
  using namespace unit_scores_test;
  const auto s = engine_test::gamma_spec(160, 10, 19u);
  const le::row_model m = le::build_row_model(s, 2);
  (void)check_scores<engine_test::engine_distribs>("formula", m, padded({3.0, 5.0, 0.4, -2.0}, m), difference_bound,
                                                   sum_bound);
}

TEST_CASE("engine unit scores: latent classes with four linear predictors each") {
  using namespace unit_values_test;
  using namespace unit_scores_test;
  const auto d = latent_class_test::read_data("p2");
  const std::vector<double> one(d.y.size(), 1.0);
  le::row_model_spec s;
  s.data_column = {d.x};
  s.group = d.group, s.n_groups = 1 + *std::max_element(d.group.begin(), d.group.end()), s.group_width = 1;
  s.reduction.kind = le::row_reduction_kind::log_sum_exp;
  s.n_predictors = 9, s.n_global = 9, s.distrib = 0, s.latent_classes = 2;  // a, b, c, log sigma of each class, then the weight
  for (int r = 0; r < 9; ++r) s.design.push_back(le::design_column(r, one, r));
  for (const int r : {0, 4}) s.design.push_back(le::design_group_effect(s, r, one, 0));
  for (std::size_t i = 0; i < d.y.size(); ++i) s.y.push_back(std::log(1.0 + d.y[i]));  // counts
  for (const int r : {0, 4}) {
    s.param_value.push_back(le::add_formula_node(s, "a * exp(-b * x) + c", {{"a", r}, {"b", r + 1}, {"c", r + 2}}, {{"x", 0}}));
    s.nodes.push_back(engine_test::link_node(r + 3));
    s.param_value.push_back(s.n_predictors + static_cast<int>(s.nodes.size()) - 1);
  }
  s.param_value.push_back(8);
  using law = latent_class_test::g2_mixture;
  s.distrib_instance = le::make_row_distrib_instance(law{});
  const le::row_model m = le::build_row_model(s, law::n_params);
  REQUIRE(m.latent.n_directions == 4);
  (void)check_scores<latent_class_test::latent_list<law>>(
      "four predictors in a class", m, padded({0.8, 0.3, 0.4, -0.3, -0.5, 0.6, 1.6, -0.6, 0.2}, m), difference_bound, sum_bound);
}
