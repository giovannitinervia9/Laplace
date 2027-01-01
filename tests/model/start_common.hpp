// Shared by the tests of the starting values of a lowered model: a model of the engine with a law attached, of
// which only the operations that look for starts are compiled, and small data for curves.
#pragma once

#define LAPLACE_TEST_NO_EXTERN_INSTANCES  // the kernels of these tests are compiled here

#include "../engine/nonlinear_start_cases.hpp"
#include "lower_common.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/law_operations.hpp>
#include <laplace/model/start_values.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace start_test {

using namespace lower_test;
using gaussian_law = laplace::distrib::gaussian1_distrib;
using gaussian_list = le::smooth_distrib_list<gaussian_law>;
constexpr double searched = std::numeric_limits<double>::quiet_NaN();

template <class Law>
class start_operations final : public le::law_operations {
 public:
  using list = le::smooth_distrib_list<Law>;
  int n_laws() const override { return 1; }
  const std::type_info& law_type(int) const override { return typeid(Law); }
  le::law_capabilities capabilities(int) const override { return le::detail_law::capabilities_in<list, Law>(); }
  void check(const le::row_model& m) const override { le::check_row_model_distrib<list>(m); }
  bool has_expected_information(const le::row_model&) const override { return true; }
  bool vector_response(const le::row_model&) const override { return laplace::distrib::multivariate_distrib<Law>; }
  std::vector<double> natural_start(const le::row_model& m) const override {
    return le::detail_inner_start::natural_start<list>(m);
  }
  le::unit_law_values unit_law_values_at(const le::row_model& m, const vector_view& x) const override {
    return le::detail_unit_values::unit_law_values_x<list>(m, x);
  }
  le::unit_score_rows unit_scores_at(const le::row_model& m, const vector_view& x) const override {
    return le::detail_unit_scores::unit_scores_x<list>(m, x);
  }
  std::vector<le::nonlinear_start> nonlinear_start_values(const le::row_model& m, const le::row_model_spec& s, int curve,
                                                          const le::penalty_set& penalties,
                                                          const le::nonlinear_start_options& options) const override {
    return le::nonlinear_start_values<list>(m, s, curve, penalties, options);
  }
  void assemble_rows(const le::row_model&, const vector_view&, le::row_quantity, le::row_assembly&) const override { absent(); }
  void assemble_outer_rows(const le::row_model&, int, const vector_view&, const le::outer_information_view&,
                           const le::outer_matrix_view&, int, std::vector<double>&, le::marginal_determinant_information, int,
                           const vector_view&,
                           const Kokkos::View<const int*, le::row_model_view::mem>&) const override {
    absent();
  }
  void check_cumulants(const le::row_model&, const char*) const override { absent(); }
  std::vector<double> recursion_path(const le::row_model&, const std::vector<double>&) const override { absent(); }
  std::vector<double> simulated_responses_at(const le::row_model&, const vector_view&, std::uint64_t,
                                             std::uint64_t) const override {
    absent();
  }

 private:
  [[noreturn]] static void absent() { throw std::logic_error("start_operations: not compiled"); }
};

inline le::row_model built(le::row_model_spec& s) {
  static const start_operations<gaussian_law> operations;
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(gaussian_law{});
  le::row_model m = le::build_row_model(s, 2);
  le::attach_law(m, operations);
  return m;
}

inline le::row_model build(lm::lowered_model& low) { return built(low.spec); }

inline std::vector<numbers> starts_of(const lm::model_description& d, const lm::data_table& data) {
  const lm::lowered_model low = lowered(d, data);
  return lm::lowered_start_values(low, lm::lower_penalties(d, data, low), build);
}

// what the engine finds for the formula that feeds parameter `parameter` of a specification written by hand
inline std::vector<le::nonlinear_start> engine_starts(le::row_model_spec s, int curve, numbers value = {}) {
  const le::row_model m = built(s);
  return le::nonlinear_start_values<gaussian_list>(m, s, curve, {}, {.value = std::move(value)});
}

inline void check_equal(const numbers& a, const numbers& b, int first, int last) {
  REQUIRE(a.size() >= static_cast<std::size_t>(last));
  REQUIRE(b.size() >= static_cast<std::size_t>(last));
  for (int c = first; c < last; ++c) {
    CAPTURE(c);
    CHECK(a[static_cast<std::size_t>(c)] == b[static_cast<std::size_t>(c)]);
  }
}

// the first coordinate of this equation and term
inline int coordinate(const lm::lowered_model& m, const std::string& equation, const std::string& label = "intercept") {
  for (std::size_t c = 0; c < m.coordinates.size(); ++c)
    if (m.coordinates[c].equation == equation && m.coordinates[c].label == label) return static_cast<int>(c);
  FAIL("no coordinate ", equation, ", ", label);
  return -1;
}

inline void check_start_refused(const lm::model_description& d, const lm::data_table& data, code expected, const std::string& text) {
  try {
    starts_of(d, data);
    FAIL("no error");
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(expected));
    CHECK(std::string(e.what()) == text);
  }
}

// 60 rows: t from 0 to 10, w a second column, g four groups, y a logistic curve of t plus 2 + w with small errors
inline lm::data_table curve_table() {
  constexpr int n = 60;
  numbers t(n), w(n), y(n), dose(n);
  codes g(n);
  for (int i = 0; i < n; ++i) {
    t[i] = 10.0 * i / (n - 1), w[i] = std::sin(1.7 * i), g[i] = i % 4, dose[i] = 1.0 + i % 3;
    y[i] = 2.0 + w[i] + 3.0 / (1.0 + std::exp(-(t[i] - 5.0) / 0.8)) + 0.05 * std::cos(3.0 * i);
  }
  lm::data_table table;
  table.add_column("y", std::move(y)), table.add_column("t", std::move(t));  // the table owns what is moved into it
  table.add_column("w", std::move(w)), table.add_column("dose", std::move(dose));
  table.add_factor("g", std::move(g), labels{"a", "b", "c", "d"});
  return table;
}

inline numbers column(const lm::data_table& data, const std::string& name) {
  numbers v(static_cast<std::size_t>(data.rows()));
  data.read_column(name, v);
  return v;
}

}  // namespace start_test
