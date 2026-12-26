// Every correlation of two coordinates, on the scale that its matrix has: held response correlations, starts from a
// matrix, the free coordinate of a graph correlation, and block correlations.
#include "after_fit_common.hpp"

#include "../../src/model/after_fit/row_laws.hpp"

#include <laplace/model/block_penalties.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/link_value.hpp>
#include <laplace/model/validate.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/toeplitz.hpp>
#include <laplace/pdmat/unstructured.hpp>

using namespace after_fit_test;

namespace {

namespace lp = laplace::pdmat;

constexpr double bound = 1e-14;

template <class F>
void with_each_correlation(F&& f) {
  f(std::string("ar1_correlation"), lm::ar1_correlation(), lp::ar1_pdmat(2));
  f(std::string("toeplitz_correlation"), lm::toeplitz_correlation(), lp::toeplitz_pdmat(2));
  f(std::string("unstructured_correlation"), lm::unstructured_correlation(), lp::unstructured_corr_pdmat(2));
  f(std::string("compound_symmetry_correlation"), lm::compound_symmetry_correlation(), lp::compound_symmetry_pdmat(2));
}

template <class S>
double correlation_at(const S& matrix, double free) {
  std::vector<double> m(static_cast<std::size_t>(lp::packed_size(2)));
  std::vector<double> w(static_cast<std::size_t>(matrix.scratch_size()) + 1);
  matrix.matrix(&free, m.data(), w.data());
  return m[static_cast<std::size_t>(lp::packed_index(1, 0))];
}

}  // namespace

TEST_CASE("correlation of two responses: a held value is the correlation of the matrix") {
  lm::data_table t;
  t.add_column("y1", numbers{0.2, -0.5, 1.1, 0.4, -0.8, 0.9});
  t.add_column("y2", numbers{-0.1, 0.7, 0.3, -0.6, 0.5, -0.2});
  with_each_correlation([&](const std::string& name, const lm::structure_description& description, const auto& matrix) {
    lm::model_description m;
    m.response(lm::column_response({"y1", "y2"}),
               lm::mvgaussian_distrib(lm::scaled_structure(description)).hold("correlation", 0.5));
    const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
    const auto it =
        std::ranges::find_if(low.parameters, [](const lm::lowered_parameter& q) { return q.name == "correlation"; });
    REQUIRE(it != low.parameters.end());
    const std::size_t p = static_cast<std::size_t>(it - low.parameters.begin());
    const int value_index = low.spec.param_value[p];
    REQUIRE(value_index >= 0);
    const std::size_t v = static_cast<std::size_t>(value_index);
    REQUIRE(v < low.spec.offset.size());
    REQUIRE(!low.spec.offset[v].empty());
    const double free = low.spec.offset[v][0];
    check_close(name + ": matrix correlation", correlation_at(matrix, free), 0.5, bound);
    check_close(name + ": fitted value table", lm::detail_fit::natural_values({low.parameters[p]}, {{free}})[0][0], 0.5,
                bound);
  });
}

TEST_CASE("correlation of two responses: a start is on the scale of the matrix") {
  const double packed[3] = {1.0, 0.5, 1.0};
  with_each_correlation([&](const std::string& name, const lm::structure_description& description, const auto& matrix) {
    double theta = 0.0;
    matrix.params_from_matrix(packed, &theta);
    const auto params = lm::described_parameters(lm::mvgaussian_distrib(description), {"y1", "y2"});
    REQUIRE(!params.empty());
    const lm::described_parameter& last = params.back();
    CHECK(last.name == "correlation");
    check_close(name + ": start on natural scale", lm::link_value(last.default_link, theta).value, 0.5, bound);
  });
}

TEST_CASE("correlation of two responses: that of a graph is a free coordinate") {
  const auto params = lm::described_parameters(lm::mvgaussian_distrib(lm::graph_correlation({{1, 2}})), {"y1", "y2"});
  REQUIRE(!params.empty());
  const lm::described_parameter& last = params.back();
  CHECK(last.name == "correlation[1]");
  CHECK(last.bare_name == "correlation");
  CHECK(last.default_link == lm::identity_map());
  const lp::graph_pdmat g(2, {{0, 1}});
  for (const double t : {0.5, -2.0})
    check_close("graph_correlation at " + std::to_string(t), correlation_at(g, t), t / std::sqrt(1.0 + t * t), bound);
  const auto empty = lm::described_parameters(lm::mvgaussian_distrib(lm::graph_correlation({})), {"y1", "y2"});
  REQUIRE(empty.size() == 2);
  CHECK(empty[0].name == "y1.mu");
  CHECK(empty[1].name == "y2.mu");
}

TEST_CASE("correlation of two coefficients: every structure has the correlation itself") {
  const std::vector<lm::structure_description> descriptions = {
      lm::ar1_correlation(),
      lm::toeplitz_correlation(),
      lm::unstructured_correlation(),
      lm::compound_symmetry_correlation(),
      lm::graph_correlation({{1, 2}}),
      lm::matrix_log_correlation(),
  };
  for (const auto& description : descriptions) {
    CAPTURE(description.name);
    const lm::block_law_table table =
        lm::describe_block_law({{lm::mvgaussian_distrib(lm::scaled_structure(description))}, {"a", "b"}});
    REQUIRE(!table.hyperparameters.empty());
    const lm::block_hyperparameter& last = table.hyperparameters.back();
    CHECK(last.name == "correlation");
    CHECK(last.default_link == lm::atanh_map());
    const numbers free = {0.1, -0.2, lm::hyperparameter_free_value(last, 0.5)};
    check_close(description.name + ": block correlation", lm::covariance_of_block(table, free).correlation[1], 0.5,
                bound);
  }
}

TEST_CASE("correlation of two coefficients: the pairs of a graph are checked") {
  const lm::model_error e = error_of([] {
    (void)lm::describe_block_law(
        {{lm::mvgaussian_distrib(lm::scaled_structure(lm::graph_correlation({{1, 3}})))}, {"a", "b"}});
  });
  CHECK(e.code() == code::invalid_number);
}
