// The table of operations against its list on a latent class per group, and the refusals: the start and a table built on
// a plain list.
#include "latent_class_common.hpp"
#include "law_table_common.hpp"

namespace {
using namespace law_table_test;
using latent_class_test::p2_mixture;
using latent_law_list = latent_class_test::latent_list<p2_mixture>;

law_case latent_case() {
  const auto s = latent_class_test::latent_reference_spec("p2");
  law_case c;
  c.name = "latent class";
  c.model = le::build_row_model(s, p2_mixture::n_params);
  le::attach_law(c.model, le::law_operations_on<latent_law_list>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = {0.4, 0.3, 2.2, 0.4, 0.0, -0.3, -0.2, -0.1, -0.8, 0.4, 1.0};
  c.u0 = {std::log(0.4)};
  return c;
}
}  // namespace

TEST_CASE("engine law table: a latent class per group, the table equals the list") {
  const law_case c = latent_case();
  compare_rows<latent_law_list>(c, 3);
  compare_inner_fit<latent_law_list>(c);
  compare_criterion<latent_law_list>(c);
  check_same_refusal("start", start<latent_law_list>(c), start<le::law_table>(c), "give x0");
}
