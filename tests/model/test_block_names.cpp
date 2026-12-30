// The table of the hyperparameters of a block: names, order, domains, links and settings. No compiled penalty.
#include <doctest/doctest.h>

#include <laplace/model/block_laws.hpp>

#include "catalogue_common.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace lm = laplace::model;
using catalogue_test::map_text;
using catalogue_test::number;

namespace {

const std::vector<std::string> abc = {"a", "b", "c"};

std::string line(const lm::block_hyperparameter& h) {
  return h.name + ": " + number(h.lower) + " to " + number(h.upper) + ", " + map_text(h.default_link) + "; engine " +
         map_text(h.outer_map);
}

std::vector<std::string> lines(const lm::block_law_table& t) {
  std::vector<std::string> all;
  for (const auto& h : t.hyperparameters) all.push_back(line(h));
  return all;
}

std::vector<std::string> names(const lm::distrib_description& law, const std::vector<std::string>& coordinates = abc) {
  std::vector<std::string> all;
  for (const auto& h : lm::describe_block_law({{law}, coordinates}).hyperparameters) all.push_back(h.name);
  return all;
}

lm::distrib_description over(const std::string& law, const lm::structure_description& s) {
  lm::distrib_description d = lm::named_distrib(law);
  d.structure = s;
  return d;
}

using list = std::vector<std::string>;

}  // namespace

TEST_CASE("block names: the laws of a block") {
  CHECK(lm::block_law_names() ==
        list{"cauchy",      "elastic_net", "enet",       "gaussian1",  "gaussian2",   "gaussian3",  "group_lasso",
             "gumbel",      "laplace1",    "laplace2",   "lasso",      "logistic",    "mcp",        "mvgaussian",
             "mvgaussian2", "mvpowerexp",  "mvpowerexp2", "mvstudent", "mvstudent2",  "powerexp",   "pseudohuber",
             "quadratic",   "ridge",       "scad",       "skewnormal", "student_t1",  "student_t2"});
}

TEST_CASE("block names: a law without a structure has standard deviations and an unrestricted correlation") {
  const auto t = lm::describe_block_law({{lm::mvgaussian_distrib()}, abc});
  CHECK(t.laws[0].law == "mvgaussian1");
  CHECK(t.laws[0].structure == lm::scaled_structure(lm::unstructured_correlation()));
  CHECK(lines(t) == list{"sd[a]: 0 to inf, log; engine identity", "sd[b]: 0 to inf, log; engine identity",
                         "sd[c]: 0 to inf, log; engine identity", "correlation[1]: -inf to inf, identity; engine identity",
                         "correlation[2]: -inf to inf, identity; engine identity",
                         "correlation[3]: -inf to inf, identity; engine identity"});
  for (const auto& h : t.hyperparameters) CHECK(h.setting == lm::estimate_value());
}

TEST_CASE("block names: the structures") {
  CHECK(names(over("mvgaussian", lm::diagonal_structure())) == list{"sd[a]", "sd[b]", "sd[c]"});
  CHECK(names(over("mvgaussian", lm::scaled_identity_structure())) == list{"sd"});
  CHECK(names(over("mvgaussian", lm::common_scale_structure(lm::ar1_correlation()))) == list{"sd", "correlation"});
  CHECK(names(over("mvgaussian", lm::unstructured_structure()), {"a", "b"}) ==
        list{"covariance[1]", "covariance[2]", "covariance[3]"});
  CHECK(names(over("mvgaussian", lm::matrix_log_structure()), {"a", "b"}) ==
        list{"covariance[1]", "covariance[2]", "covariance[3]"});
  CHECK(names(over("mvgaussian", lm::factor_structure(1))) ==
        list{"loading[a,1]", "loading[b,1]", "loading[c,1]", "unique_sd[a]", "unique_sd[b]", "unique_sd[c]"});
  CHECK(names(over("mvgaussian", lm::correlation_inverse_structure(lm::toeplitz_correlation()))) ==
        list{"correlation[1]", "correlation[2]"});
  CHECK(names(over("mvgaussian2", lm::scaled_structure(lm::compound_symmetry_correlation()))) ==
        list{"root_precision[a]", "root_precision[b]", "root_precision[c]", "precision_correlation"});
  // the scales over an inverse are standard deviations in a law whose matrix is a precision
  const auto inverse = lm::correlation_inverse_structure(lm::compound_symmetry_correlation());
  CHECK(names(over("mvgaussian2", lm::scaled_structure(inverse))) ==
        list{"sd[a]", "sd[b]", "sd[c]", "precision_correlation"});
  CHECK(names(over("mvgaussian2", lm::common_scale_structure(inverse))) == list{"sd", "precision_correlation"});
  CHECK(names(over("mvgaussian2", lm::scaled_structure(lm::correlation_inverse_structure(
                                      lm::graph_correlation({{1, 2}, {2, 3}}))))) ==
        list{"sd[a]", "sd[b]", "sd[c]", "precision_correlation[1]", "precision_correlation[2]"});
  CHECK(names(over("mvgaussian2", lm::scaled_structure(inverse)), {"a"}) == list{"sd[a]"});
  CHECK(names(over("mvgaussian2", lm::factor_structure(1)), {"a", "b"}) ==
        list{"precision_loading[a,1]", "precision_loading[b,1]", "unique_root_precision[a]", "unique_root_precision[b]"});
  CHECK(names(over("mvgaussian2", lm::unstructured_structure()), {"a"}) == list{"precision[1]"});
  // one coordinate: a correlation has nothing to say
  const auto one = lm::describe_block_law({{lm::mvgaussian_distrib()}, {"a"}});
  CHECK(one.laws[0].structure == lm::diagonal_structure());
  CHECK(one.hyperparameters.size() == 1);
}

TEST_CASE("block names: the ready laws and the laws of one number") {
  const auto t = lm::describe_block_law({{lm::elastic_net_law({lm::hold_value(2.0), lm::hold_value(0.25)})}, abc});
  CHECK(t.laws[0].law == "enet");
  CHECK(lines(t) == list{"lambda: 0 to inf, log; engine log", "alpha: 0 to 1, logit; engine logit"});
  CHECK(t.hyperparameters[1].setting == lm::hold_value(0.25));
  CHECK(lines(lm::describe_block_law({{lm::scad_law({lm::hold_value(2.0), lm::hold_value(3.7)})}, abc})) ==
        list{"lambda: 0 to inf, log; engine log", "a: 1 to inf, lower_bounded(1); engine lower_bounded(1)"});
  CHECK(lines(lm::describe_block_law({{lm::mcp_law({lm::hold_value(2.0), lm::hold_value(3.0)})}, abc})) ==
        list{"lambda: 0 to inf, log; engine log", "gamma: 0 to inf, log; engine log"});
  CHECK(lines(lm::describe_block_law({{lm::ridge_law()}, abc})) == list{"sigma: 0 to inf, log; engine log"});
  CHECK(lines(lm::describe_block_law({{lm::group_lasso_law({lm::hold_value(1.0)})}, abc})) ==
        list{"sigma: 0 to inf, log; engine identity"});
  CHECK(lines(lm::describe_block_law({{lm::quadratic_law("S")}, abc})) == list{"lambda: 0 to inf, log; engine identity"});
  CHECK(lines(lm::describe_block_law({{lm::mvgaussian_distrib(lm::known_precision("K"))}, abc})) ==
        list{"sd: 0 to inf, log; engine affine(0, -2)"});
}

TEST_CASE("block names: a setting on a bare name holds for the copies that have none of their own") {
  lm::distrib_description law = lm::mvgaussian_distrib(lm::diagonal_structure());
  law.hold("sd", 2.0).hyper("sd[b]", lm::estimate_value());
  const auto t = lm::describe_block_law({{law}, abc});
  CHECK(t.hyperparameters[0].setting == lm::hold_value(2.0));
  CHECK(t.hyperparameters[1].setting == lm::estimate_value());
  CHECK(t.hyperparameters[2].setting == lm::hold_value(2.0));
}
