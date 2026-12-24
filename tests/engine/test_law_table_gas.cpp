// The table of operations against its list on a score-driven recursion: passes, starts, path, criterion and fit; and a
// recursion on a table built on a plain list, refused with the text of the list except in the path.
#include "law_table_common.hpp"
#include "recursion_models.hpp"

namespace {
using namespace law_table_test;
using engine_test::held_student;
using engine_test::recursive_distribs;
using plain_list = le::distrib_list<ld::student_t1_distrib>;

law_case gas_case() {
  std::vector<double> truth;
  const auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &truth);
  law_case c;
  c.name = "gas";
  c.model = le::build_row_model(s, held_student::n_params);
  le::attach_law(c.model, le::law_operations_on<recursive_distribs>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = truth;
  c.u0 = {std::log(0.4)};
  return c;
}

template <class L>
outcome path(const law_case& c) {
  return outcome_of([&] { return std::vector<entry>{{"path", le::recursion_path<L>(c.model, c.x0)}}; });
}

// the four starts of a recursion, and the inner fit that runs them
template <class L>
outcome starts(const law_case& c) {
  return outcome_of([&] {
    std::vector<entry> e;
    for (const auto& x : le::row_model_start_values<L>(c.model)) e.push_back({"start", x});
    le::row_model_objective<L, lo::sparse_curvature_matrix> o(c.model, c.penalties, natural_values(c));
    const auto r = le::fit_inner(o, lo::newton_optimizer<>{});
    e.push_back({"value", {r.optimizer.value}});
    e.push_back({"start kept", {static_cast<double>(r.start_kept)}, true});
    return e;
  });
}
}  // namespace

TEST_CASE("engine law table: gas, the table equals the list") {
  const law_case c = gas_case();
  compare_rows<recursive_distribs>(c, 3);
  const outcome list = starts<recursive_distribs>(c), list_path = path<recursive_distribs>(c);
  check_runs(list);
  check_runs(list_path);
  check_equal("starts", list, starts<le::law_table>(c));
  check_equal("path", list_path, path<le::law_table>(c));
  compare_criterion<recursive_distribs>(c);
}

TEST_CASE("engine law table: a recursion on a table of a plain list") {
  // the model with a free nu: a law whose plain kernels this program already holds
  law_case c = gas_case();
  auto s = engine_test::gas_simulated_spec(6, 40, true, 41u);
  s.distrib_instance = le::make_row_distrib_instance(ld::student_t1_distrib{0, 1, 5});
  s.param_value.push_back(1);
  s.nodes.push_back(engine_test::link_node(1));
  s.param_value.back() = s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
  c.model = le::build_row_model(s, 3);
  le::attach_law(c.model, le::law_operations_on<plain_list>());
  check_same_refusal("rows", rows<plain_list>(c, le::row_quantity::value),
                     rows<le::law_table>(c, le::row_quantity::value), "recursive_distrib_list");
  // the model has a start from the data, so both forms are refused at the first evaluation
  check_runs(start<le::law_table>(c));
  check_same_refusal("criterion", criterion<plain_list>(c, {}), criterion<le::law_table>(c, {}),
                     "recursive_distrib_list");
  const outcome p = path<le::law_table>(c);
  INFO(p.refusal);
  CHECK(p.refusal.find("compiled only for a recursive_distrib_list") != std::string::npos);
}
