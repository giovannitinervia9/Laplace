// The laws of independent coefficients, on the coefficients, with weights and on their differences, against the types
// built by hand; their names and domains against those that the types declare.
#include "block_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>
#include <laplace/penalty/nonconvex_penalty.hpp>

using namespace block_test;
namespace ld = laplace::distrib;

namespace {

// a value inside the domain of each parameter, for the laws that need one
lm::distrib_description with_values(const std::string& law, const std::vector<std::pair<std::string, double>>& values) {
  lm::distrib_description d = lm::named_distrib(law);
  for (const auto& [name, v] : values) d.hold(name, v);
  return d;
}

void check_parameters(const lm::block_law_table& t, const ld::distrib_param_info* declared, int count) {
  REQUIRE(static_cast<int>(t.hyperparameters.size()) == count);
  for (int j = 0; j < count; ++j) {
    const lm::block_hyperparameter& h = t.hyperparameters[static_cast<std::size_t>(j)];
    CHECK(h.name == declared[j].name);
    CHECK(h.lower == declared[j].lower);
    CHECK(h.upper == declared[j].upper);
  }
}

template <class F>
void check_maps(const std::string& what, const lm::distrib_description& law, F&& inner) {
  const int d = 6;
  const std::vector<double> weights = {1.5, 0.7, 2.0, 1.0, 0.4, 1.1};
  check_against_type(what, describe(law, d), inner(d));
  check_against_type(what + ", weights", describe(law, d, 0, weights),
                     lpen::linear_map_penalty(inner(d), lpen::diagonal_map(weights.data(), d)));
  check_against_type(what + ", differences of order 1", describe(law, d, 1),
                     lpen::linear_map_penalty(inner(d - 1), lpen::difference_map<1>(d)));
  check_against_type(what + ", differences of order 2", describe(law, d, 2),
                     lpen::linear_map_penalty(inner(d - 2), lpen::difference_map<2>(d)));
  check_against_type(what + ", differences of order 3", describe(law, d, 3),
                     lpen::linear_map_penalty(inner(d - 3), lpen::difference_map<3>(d)));
}

template <class D>
void check_law(const std::string& name, const std::vector<std::pair<std::string, double>>& values = {}) {
  using one = ld::univariate_as_multivariate<D>;
  using product = ld::independent_product_distrib<one>;
  const lm::distrib_description law = with_values(name, values);
  check_maps(name, law, [](int rows) {
    return lpen::distrib_penalty<product>(product(ld::independent_product_component<one>{one{}, rows, 1}));
  });
  check_parameters(describe(law, 6), D::params + 1, D::n_params - 1);
}

}  // namespace

TEST_CASE("block laws: smooth laws of independent coefficients") {
  check_law<ld::gaussian1_distrib>("gaussian1");
  check_law<ld::gaussian2_distrib>("gaussian2");
  check_law<ld::gaussian3_distrib>("gaussian3");
  check_law<ld::logistic_distrib>("logistic");
  check_law<ld::cauchy_distrib>("cauchy");
  check_law<ld::student_t1_distrib>("student_t1");
  check_law<ld::student_t2_distrib>("student_t2");
  check_law<ld::pseudohuber_distrib>("pseudohuber");
  check_law<ld::gumbel_distrib>("gumbel");
  check_law<ld::skewnormal_distrib>("skewnormal");
  check_law<ld::gaussian1_distrib>("ridge");
}

TEST_CASE("block laws: laws of independent coefficients with kinks") {
  check_law<ld::laplace1_distrib>("laplace1", {{"sigma", 0.5}});
  check_law<ld::laplace2_distrib>("laplace2", {{"lambda", 0.5}});
  check_law<ld::enet_distrib>("enet", {{"lambda", 0.5}, {"alpha", 0.5}});
  check_law<ld::powerexp_distrib>("powerexp", {{"sigma", 0.5}, {"p", 1.5}});
  check_law<ld::laplace2_distrib>("lasso", {{"lambda", 0.5}});
  check_law<ld::enet_distrib>("elastic_net", {{"lambda", 0.5}, {"alpha", 0.5}});
}

TEST_CASE("block laws: SCAD and MCP") {
  const auto scad = with_values("scad", {{"lambda", 0.5}, {"a", 3.7}});
  const auto mcp = with_values("mcp", {{"lambda", 0.5}, {"gamma", 3.0}});
  check_maps("scad", scad, [](int rows) { return lpen::scad_penalty{rows}; });
  check_maps("mcp", mcp, [](int rows) { return lpen::mcp_penalty{rows}; });
  check_parameters(describe(scad, 6), lpen::scad_penalty_theta_params, 2);
  check_parameters(describe(mcp, 6), lpen::mcp_penalty_theta_params, 2);
}
