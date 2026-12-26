// The table of operations against its list on plain models (a list of several laws), and the refusals of a model
// without a law and of order 5 where order 4 is the highest asked.
#include "law_table_common.hpp"

namespace {
using namespace law_table_test;
using engine_test::engine_distribs;

law_case plain_case(bool gamma) {
  const auto s = gamma ? engine_test::gamma_spec(300, 12, 12) : engine_test::gauss_spec(300, 12, 11);
  law_case c;
  c.name = gamma ? "gamma1 and a formula" : "gaussian1";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<engine_distribs>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.outer = {3};
  c.x0 = padded(gamma ? std::vector<double>{3.0, 5.0, std::log(1.5), -2.0} : std::vector<double>{1.0, 0.5, -0.3, 0.8},
                c.model);
  c.u0 = {std::log(0.4), gamma ? -1.8 : 0.7};
  return c;
}

std::vector<double> outer_pass(const le::row_model& m, const std::vector<double>& x, int order, bool order5) {
  Kokkos::View<double*, le::row_model_view::mem> Hi("Hi", m.view.information_size);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", m.n_coordinates(), 2);
  std::vector<double> out;
  if (order5) le::assemble_outer_row_model<le::law_table, 5>(m, order, device_point(x), Hi, V, 1, out);
  else le::assemble_outer_row_model<le::law_table, 4>(m, order, device_point(x), Hi, V, 1, out);
  return out;
}
}  // namespace

TEST_CASE("engine law table: plain models, the table equals the list") {
  for (const bool gamma : {false, true}) {
    const law_case c = plain_case(gamma);
    compare_rows<engine_distribs>(c);
    if (!gamma) compare_start<engine_distribs>(c);  // a formula has no start from the data
    compare_inner_fit<engine_distribs, lo::sparse_curvature_matrix>(c);
    compare_inner_fit<engine_distribs, lo::dense_curvature_matrix>(c);
    compare_criterion<engine_distribs>(c);
    compare_criterion<engine_distribs>(
        c, [](auto& crit) { crit.set_determinant_information(le::marginal_determinant_information::expected); });
  }
}

TEST_CASE("engine law table: a copy of a model keeps its law") {
  const law_case c = plain_case(false);
  const le::row_model copy = c.model;
  CHECK(copy.law == &le::law_operations_on<engine_distribs>());
}

TEST_CASE("engine law table: a model without a law is refused at every entry") {
  law_case c = plain_case(false);
  c.model.law = nullptr;
  const le::row_model& m = c.model;
  const std::vector<std::pair<const char*, std::function<void()>>> entries = {
      {"check", [&] { le::check_row_model_distrib<le::law_table>(m); }},
      {"expected information", [&] { (void)le::detail_rows::model_distrib_has_expected_information<le::law_table>(m); }},
      {"vector response", [&] { (void)le::detail_rows::model_distrib_is_vector<le::law_table>(m); }},
      {"rows", [&] {
         le::row_assembly a;
         le::assemble_row_model<le::law_table>(m, device_point(c.x0), le::row_quantity::value, a);
       }},
      {"outer rows, order 4 at most", [&] { (void)outer_pass(m, c.x0, 3, false); }},
      {"outer rows", [&] { (void)outer_pass(m, c.x0, 3, true); }},
      {"start", [&] { (void)le::row_model_start_value<le::law_table>(m); }},
      {"cumulants", [&] { le::detail_vector::check_cumulant_model<le::law_table>(m, "a caller"); }},
      {"path", [&] { (void)le::recursion_path<le::law_table>(m, c.x0); }},
      {"values of the units", [&] { (void)le::row_model_unit_law_values<le::law_table>(m, c.x0); }},
      {"nonlinear start", [&] { (void)le::nonlinear_start_values<le::law_table>(m, {}, 0); }},
      {"objective", [&] { le::law_objective<> o(m, c.penalties, {1.0}); }},
      {"criterion", [&] { le::law_criterion k(m, c.penalties, c.hyperparameters, c.outer, {}, c.x0); }}};
  for (const auto& [name, run] : entries) {
    const outcome o = outcome_of([&] {
      run();
      return std::vector<entry>{};
    });
    INFO(name, ": ", o.refusal);
    CHECK(o.refusal.find("the model has no law attached; call attach_law()") != std::string::npos);
  }
}

TEST_CASE("engine law table: order 5 needs MaxOrder = 5") {
  const law_case c = plain_case(false);
  const outcome o = outcome_of([&] { return std::vector<entry>{{"pass", outer_pass(c.model, c.x0, 5, false)}}; });
  CHECK(o.refusal == "assemble_outer_row_model: order 5 is compiled only with MaxOrder = 5");
  CHECK(!outer_pass(c.model, c.x0, 5, true).empty());
}
