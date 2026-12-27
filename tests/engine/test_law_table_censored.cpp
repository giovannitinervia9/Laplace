// The table of operations against its list on a censored law, and the refusals of its expected information.
#include "censored_fit.hpp"
#include "law_table_common.hpp"

namespace {
using law_table_test::law_case;
using namespace law_table_test;
using censored_list = le::distrib_list<censored_fit_test::cens_weibull>;

law_case censored_case() {
  const auto s = censored_fit_test::censored_spec(censored_fit_test::WEIBULL, 240, 10, 31u);
  law_case c;
  c.name = "censored weibull";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<censored_list>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = padded({0.5, 0.6, 0.3, 0.4}, c.model);
  c.u0 = {std::log(0.4)};
  return c;
}
}  // namespace

TEST_CASE("engine law table: a censored law, the table equals the list") {
  const law_case c = censored_case();
  compare_rows<censored_list>(c, 3);
  compare_start<censored_list>(c);
  compare_inner_fit<censored_list>(c);
  compare_criterion<censored_list>(c);
}

TEST_CASE("engine law table: a censored law refuses the expected information as on the list") {
  const law_case c = censored_case();
  const auto expected = [](auto& crit) {
    crit.set_determinant_information(le::marginal_determinant_information::expected);
  };
  check_same_refusal("determinant", criterion<censored_list>(c, expected), criterion<le::law_table>(c, expected),
                     "censored");
  const auto objective = [&]<class L>() {
    return outcome_of([&] {
      le::row_model_objective<L> o(c.model, c.penalties, natural_values(c), le::row_curvature::expected);
      return std::vector<entry>{};
    });
  };
  check_same_refusal("objective", objective.operator()<censored_list>(), objective.operator()<le::law_table>(),
                     "censored");
  check_same_refusal("rows", rows<censored_list>(c, le::row_quantity::expected_information),
                     rows<le::law_table>(c, le::row_quantity::expected_information), "no expected information");
}
