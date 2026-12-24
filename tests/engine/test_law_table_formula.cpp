// The table of operations against its list on a model with formula nodes and on the starting values of a nonlinear curve.
#include "law_table_common.hpp"

#include "formula_models.hpp"
#include "nonlinear_start_cases.hpp"

namespace {
using namespace law_table_test;
using engine_test::engine_distribs;
using nonlinear_start_test::nl_distribs;

law_case formula_case() {
  const auto s = formula_node_test::formula_twin(engine_test::gamma_spec(300, 12, 12));
  law_case c;
  c.name = "formula";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<engine_distribs>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 0.5)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.outer = {3};
  c.x0 = padded({3.0, 5.0, std::log(1.5), -2.0}, c.model);
  c.u0 = {std::log(0.5), -1.8};
  return c;
}
}  // namespace

TEST_CASE("engine law table: formula nodes, the table equals the list") {
  const law_case c = formula_case();
  compare_rows<engine_distribs>(c);
  compare_inner_fit<engine_distribs>(c);
  compare_criterion<engine_distribs>(c);
  check_same_refusal("start", start<engine_distribs>(c), start<le::law_table>(c), "(a formula) has no start");
}

TEST_CASE("engine law table: the starting values of a nonlinear curve") {
  using nonlinear_start_test::nl_response_law;
  for (const auto response : {nl_response_law::gaussian_noise, nl_response_law::poisson}) {
    const auto k = nonlinear_start_test::make_case(le::nonlinear_model_kind::hill, response);
    law_case c;
    c.model = le::build_row_model(k.spec, k.n_params);
    le::attach_law(c.model, le::law_operations_on<nl_distribs>());
    const auto starts = [&]<class L>(int curve) {
      return outcome_of([&] {
        std::vector<entry> e;
        for (const auto& s : le::nonlinear_start_values<L>(c.model, k.spec, curve)) {
          e.push_back({"x", s.x}), e.push_back({"parameter", s.parameter});
          e.push_back({"log-likelihood", {s.log_likelihood}});
        }
        return e;
      });
    };
    const outcome list = starts.operator()<nl_distribs>(k.curve);
    check_runs(list);
    CHECK(!list.entries.empty());
    check_equal("hill", list, starts.operator()<le::law_table>(k.curve));
    check_same_refusal("not a curve", starts.operator()<nl_distribs>(0), starts.operator()<le::law_table>(0),
                       "is not a formula node");
  }
}
