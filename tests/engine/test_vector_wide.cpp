// A vector response beyond the 32 parameters, 32 predictors and 8 nodes of one response: the passes against central
// differences, the two storages against each other, and the limits that remain.
#include "vector_unit_checks.hpp"
#include "vector_wide_common.hpp"

namespace {

using namespace vector_wide_test;
using vector_unit_test::check_outer_fd;
using vector_unit_test::check_rows_fd;
using vector_unit_test::run_vector_rows;

constexpr double bound_fd = 3e-9;
constexpr double bound_exact = 2e-15;

std::string refusal(const le::row_model_spec& s) {
  try {
    le::build_row_model(s, static_cast<int>(s.param_value.size()));
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST_CASE("engine vector: 4 components with a free correlation against differences") {
  const auto c = make_model(4, 40, 2);
  CHECK_FALSE(c.model.view.has_wide_layer);
  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 41, bound_fd, bound_exact);
}

TEST_CASE("engine vector: 8 components with a free correlation, 44 parameters and 9 nodes, against differences") {
  const auto c = make_model(8, 40, 9);
  CHECK(c.model.view.has_wide_layer);
  check_rows_fd(c, bound_fd, bound_exact);
}

TEST_CASE("engine vector: outer passes with 8 components, 44 parameters and 9 nodes, against differences") {
  check_outer_fd(make_model(8, 40, 9), 81, bound_fd, bound_exact);
}

TEST_CASE("engine vector: the two storages of the parameters and the nodes give the same numbers") {
  check_storages(make_model(4, 40, 2));
  check_storages(vector_unit_test::make_model_dirichlet());
  check_storages(vector_unit_test::make_model_mvgaussian2());
  check_storages(vector_unit_test::make_model_mvstudent_t1());
}

TEST_CASE("engine vector: start and values of the units with 44 parameters") {
  const auto c = make_model(8, 40, 9);
  const std::vector<double> x0 = le::row_model_start_value<laws>(c.model);
  const auto u = le::row_model_unit_law_values<laws>(c.model, x0);
  double sum = 0.0;
  for (const double l : u.log_density) sum += l;
  const double f = run_vector_rows<law_type, le::row_quantity::value>(c.model, c.law, x0).value;
  CHECK(std::abs(sum + f) <= 1e-13 * std::abs(f));
  // the start has the sample mean of the first component, read through the node
  double mean = 0.0;
  for (int i = 0; i < 40; ++i) mean += c.spec.y[static_cast<std::size_t>(i) * 8] / 40;
  CHECK(std::abs(std::sinh(x0[0]) - mean) <= 1e-14);
  // a copy of the model keeps the storage alive
  le::row_model copy;
  {
    const auto other = make_model(8, 40, 9);
    copy = other.model;
  }
  CHECK(run_vector_rows<law_type, le::row_quantity::value>(copy, c.law, x0).value == doctest::Approx(f).epsilon(1e-13));
}

TEST_CASE("engine vector: the message of each limit") {
  le::row_model_spec s;
  s.y = {0.0, 1.0};
  const auto with = [&](int R, int P, int nodes, int dimension) {
    s.response_dimension = dimension, s.n_predictors = R, s.param_value.assign(P, 0);
    s.nodes.assign(nodes, vector_unit_test::make_link_node(0, lb::scalar_bijector{lb::scalar_bijector_map::log}));
    return refusal(s);
  };
  CHECK(contains(with(1, 33, 0, 1), "the model needs 33 parameters of the distrib, and the engine holds 32 with one response (row_param_capacity)"));
  CHECK(contains(with(33, 1, 0, 1), "the model needs 33 linear predictors, and the engine holds 32 with one response (row_predictor_capacity)"));
  CHECK(contains(with(1, 1, 9, 1), "the model needs 9 nodes, and the engine holds 8 with one response (row_node_capacity)"));
  CHECK(contains(with(251, 1, 0, 2), "the model needs 251 linear predictors, and the engine holds 250 with a vector response (row_vector_predictor_capacity)"));
  CHECK(with(250, 300, 20, 2).empty());
  CHECK(with(32, 32, 8, 1).empty());
  s.param_value = {0};
  try {
    le::build_row_model(s, 2);
  } catch (const std::invalid_argument& e) {
    CHECK(contains(e.what(), "param_value names 1 values, and the distrib has 2 parameters"));
  }
}
