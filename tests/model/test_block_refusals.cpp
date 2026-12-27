// Every refusal of describe_block_law() and of the functions of block_penalties.hpp, with its whole text.
#include "block_common.hpp"
#include "refusal_common.hpp"

#include <limits>

using namespace block_test;
using code = lm::model_error_code;

namespace {

void refused(code c, const std::string& text, const lm::block_description& block, const std::string& column = {}) {
  check_refused(c, column, text, [&] { lm::describe_block_law(block); });
}
void refused(code c, const std::string& text, const lm::distrib_description& law, int d = 3) {
  refused(c, text, lm::block_description{{law}, labels(d)});
}

lm::distrib_description over(const std::string& law, const lm::structure_description& s) {
  lm::distrib_description d = lm::named_distrib(law);
  d.structure = s;
  return d;
}

}  // namespace

TEST_CASE("block refusals: the block") {
  refused(code::missing_statement, "a block needs the names of its coordinates",
          lm::block_description{{lm::ridge_law()}, {}});
  refused(code::duplicate_name, "the block has two coordinates `a`", lm::block_description{{lm::ridge_law()}, {"a", "a"}});
  refused(code::length_mismatch, "a block takes one law, or one per coordinate: here there are 2 laws and 3 coordinates",
          lm::block_description{{lm::ridge_law(), lm::ridge_law()}, labels(3)});
  refused(code::length_mismatch, "a block takes one weight per coordinate: here there are 1 weights and 3 coordinates",
          lm::block_description{{lm::ridge_law()}, labels(3), 0, {1.0}});
  refused(code::invalid_number, "the weights of a block must be positive, and one is 0",
          lm::block_description{{lm::ridge_law()}, labels(2), 0, {1.0, 0.0}});
  refused(code::invalid_number,
          "the order of the differences is 4: the compiled ones are 1, 2 and 3, and 0 is the law of the coefficients "
          "themselves",
          lm::block_description{{lm::ridge_law()}, labels(6), 4});
  refused(code::invalid_number, "differences of order 3 need at least 4 coordinates, and the block has 3",
          lm::block_description{{lm::ridge_law()}, labels(3), 3});
  refused(code::invalid_number, "`random_walk` of order 4: the compiled ones are 1, 2 and 3",
          lm::mvgaussian_distrib(lm::random_walk_structure(4)), 6);
  refused(code::unsupported_combination, "`ridge`: weights and differences together have no compiled penalty",
          lm::block_description{{lm::ridge_law()}, labels(2), 1, {1.0, 2.0}});
  refused(code::unsupported_combination,
          "`mvgaussian` with weights has no compiled penalty: they need a law of independent coordinates, such as "
          "`ridge` or `lasso`",
          lm::block_description{{lm::mvgaussian_distrib()}, labels(2), 0, {1.0, 2.0}});
  refused(code::unsupported_combination,
          "`mvgaussian` on differences has no compiled penalty: they need a law of independent coordinates, such as "
          "`ridge` or `lasso`",
          lm::block_description{{lm::mvgaussian_distrib()}, labels(2), 1});
  refused(code::unsupported_combination, "differences take one law, not one per coordinate",
          lm::block_description{{lm::ridge_law(), lm::ridge_law()}, labels(2), 1});
  refused(code::not_applicable, "`mvgaussian` is the law of a whole block, not of the coordinate `b`",
          lm::block_description{{lm::ridge_law(), lm::mvgaussian_distrib()}, labels(2)});
}

TEST_CASE("block refusals: the law") {
  refused(code::unknown_name, "there is no law `gamma7`; the laws of a block are `gumbel`, `cauchy`, `lasso`, `mcp`, `scad`, `enet`, `gaussian1`, "
          "`gaussian2`, `gaussian3`, `laplace1` and 15 more",
          lm::named_distrib("gamma7"));
  refused(code::unsupported_combination,
          "`gamma1` cannot be the law of a block: it is not a law on the whole real line; the laws of a block are "
          "`gumbel`, `cauchy`, `gaussian1`, `laplace1`, `lasso`, `mcp`, `scad`, `enet`, `gaussian2`, `gaussian3` and 15 "
          "more",
          lm::named_distrib("gamma1"));
  for (const auto& [law, reason] : std::vector<std::pair<std::string, std::string>>{
           {"poisson", "it is discrete"},
           {"vonmises", "it is not a law on the whole real line"},
           {"skewt", "it has no compiled penalty"},
           {"mvstudent", "it has no compiled penalty"},
           {"dirichlet", "it is not a law on the whole real line"},
           {"copula", "coefficients joined by a copula have no compiled penalty"}}) {
    CAPTURE(law);
    try {
      lm::describe_block_law({{lm::named_distrib(law)}, labels(3)});
      FAIL("not refused");
    } catch (const lm::model_error& e) {
      CHECK(static_cast<int>(e.code()) == static_cast<int>(code::unsupported_combination));
      CHECK(std::string(e.what()).starts_with("`" + law + "` cannot be the law of a block: " + reason +
                                              "; the laws of a block are "));
    }
  }
  refused(code::unsupported_combination,
          "`gaussian1`: the law of a block takes no transformation, truncation, point of mass or components in this "
          "version",
          lm::named_distrib("gaussian1").inflated_at(0.0));
  refused(code::not_applicable, "`ridge` takes no structure", over("ridge", lm::diagonal_structure()));
  refused(code::not_applicable, "`random_walk` is a structure of `mvgaussian` only",
          over("mvgaussian2", lm::random_walk_structure(1)));
  refused(code::contradictory_statement,
          "`random_walk` is already the law of the differences: no order of differences is given with it",
          lm::block_description{{lm::mvgaussian_distrib(lm::random_walk_structure(1))}, labels(3), 1});
  lm::block_description none{{lm::quadratic_law("S")}, labels(3)};
  none.matrices = 0;
  refused(code::invalid_number, "`quadratic`: at least one matrix is needed", none);
}

TEST_CASE("block refusals: the structure") {
  refused(code::not_applicable,
          "`ar1_correlation` has no parameter with one coordinate: the variance is fixed. Use the structure `scaled` over it, "
          "which adds a scale",
          over("mvgaussian", lm::ar1_correlation()), 1);
  for (const std::string law : {"mvgaussian", "mvpowerexp"})
    for (const auto& s : {lm::scaled_structure(lm::correlation_inverse_structure(lm::ar1_correlation())),
                          lm::common_scale_structure(lm::correlation_inverse_structure(lm::ar1_correlation()))})
      refused(code::not_applicable,
              "`" + law + "`: the scales over `correlation_inverse` are standard deviations only in a law whose matrix is a "
                          "precision. Use `" + law + "2`",
              over(law, s));
  refused(code::missing_statement, "`common_scale`: one correlation is needed", over("mvgaussian", {.name = "common_scale"}));
  refused(code::unknown_name,
          "there is no structure `diagonale`; the structures are `diagonal`, `common_scale`, `scaled`, `factor`, "
          "`unstructured`, `scaled_identity` and the "
          "correlations",
          over("mvgaussian", {.name = "diagonale"}));
  lm::block_description wide{{over("mvgaussian", lm::graph_correlation({{1, 2}}))}, {}};
  for (int k = 0; k < 17; ++k) wide.coordinates.push_back("x" + std::to_string(k));
  refused(code::capacity_exceeded, "a graph correlation has at most 16 coordinates, and here there are 17", wide);
}

TEST_CASE("block refusals: the settings") {
  refused(code::missing_statement,
          "`lambda` of `lasso` has no value: the penalty has kinks, its hyperparameters are not estimated in this "
          "version and have no default value. Hold it, or give candidate values and a rule that chooses among them",
          lm::lasso_law());
  refused(code::missing_statement,
          "`sd[a]` of `mvpowerexp` has no value: the penalty has kinks, its hyperparameters are not estimated in this "
          "version and have no default value. Hold it, or give candidate values and a rule that chooses among them",
          over("mvpowerexp", lm::diagonal_structure()));
  refused(code::unsupported_combination,
          "`lambda` of `lasso` cannot be estimated in this version. Hold it, or give candidate values and a rule that "
          "chooses among them",
          lm::lasso_law({.lambda = lm::estimate_value()}));
  refused(code::unknown_name, "`ridge` has no parameter `lambda`; its parameters are `sigma`",
          lm::ridge_law().hold("lambda", 1.0));
  refused(code::unknown_name, "`gaussian1` has no parameter `sd`; its parameters are `mu`, `sigma`",
          lm::named_distrib("gaussian1").hold("sd", 1.0));
  refused(code::invalid_number, "`sigma` of `ridge` cannot be 0: its values lie strictly between 0 and inf",
          lm::ridge_law({.sigma = lm::hold_value(0.0)}));
  refused(code::invalid_number, "`alpha` of `elastic_net` cannot be 1: its values lie strictly between 0 and 1",
          lm::elastic_net_law({lm::hold_value(1.0), lm::candidate_values({0.5, 1.0})}));
  refused(code::missing_statement, "`sigma` of `ridge`: a held value is one number, and candidates are a list or a grid",
          lm::ridge_law({.sigma = lm::candidate_values(std::vector<double>{})}));
  refused(code::not_applicable,
          "`mu` of `gaussian1` is the location of a block of coefficients, which can only be held. Put what is common to "
          "the coefficients in the equation",
          lm::named_distrib("gaussian1").hyper("mu", lm::estimate_value()));
  refused(code::invalid_number, "`mu` of `gaussian1` must be finite",
          lm::named_distrib("gaussian1").hold("mu", std::numeric_limits<double>::infinity()));
  // one name for two parameters on different scales
  lm::distrib_description deviation = lm::named_distrib("gaussian1"), skewed = lm::named_distrib("skewnormal");
  deviation.hyper("sigma", lm::shared("s"));
  skewed.hyper("gamma", lm::shared("s"));
  refused(code::unsupported_combination,
          "`a.sigma` and `b.gamma` cannot be one hyperparameter: their laws read it on different scales",
          lm::block_description{{deviation, skewed}, labels(2)});
}

TEST_CASE("block refusals: the compiled side") {
  const auto ridge = describe(lm::ridge_law(), 2);
  const auto quadratic = describe(lm::quadratic_law("S"), 2);
  const auto terms = [](code c, const std::string& text, const lm::block_law_table& t, std::vector<int> copy,
                        std::vector<int> outer, std::vector<double> natural, std::vector<lm::block_matrix> m = {}) {
    check_refused(c, "", text, [&] { lm::make_block_penalty_terms(t, {copy}, outer, natural, m); });
  };
  terms(code::length_mismatch, "make_block_penalty_terms: 1 coefficients in a copy of the block for 2", ridge, {0}, {0}, {0.0});
  terms(code::length_mismatch, "make_block_penalty_terms: 0 outer coordinates for 1", ridge, {0, 1}, {}, {0.0});
  terms(code::length_mismatch, "make_block_penalty_terms: 2 values for 1", ridge, {0, 1}, {0}, {0.0, 1.0});
  terms(code::invalid_number, "`sigma`: the outer coordinate is -1 or counted from zero", ridge, {0, 1}, {-2}, {1.0});
  terms(code::invalid_number, "`sigma` cannot be held at -1", ridge, {0, 1}, {-1}, {-1.0});
  terms(code::length_mismatch, "make_block_penalty_terms: 0 matrices for 1", quadratic, {0, 1}, {0}, {0.0});
  terms(code::length_mismatch, "make_block_penalty_terms: 3 rows of a matrix for 2", quadratic, {0, 1}, {0}, {0.0},
        {{3, std::vector<double>(9, 1.0)}});
  terms(code::length_mismatch, "make_block_penalty_terms: 3 entries of a matrix for 4", quadratic, {0, 1}, {0}, {0.0},
        {{2, {1.0, 0.0, 0.0}}});
  terms(code::invalid_number, "a matrix of the law of a block is not symmetric: rows 1 and 2", quadratic, {0, 1}, {0}, {0.0},
        {{2, {1.0, 0.5, 0.0, 1.0}}});
  terms(code::invalid_number,
        "a matrix of the law of a block cannot be a precision: weighted_sum_psdmat: a matrix is not positive semidefinite",
        quadratic, {0, 1}, {0}, {0.0}, {{2, {1.0, 0.0, 0.0, -1.0}}});

  check_refused(code::invalid_number, "", "block_start_values: the standard deviations must be positive",
                [&] { lm::block_start_values(ridge, {1.0, 0.0}); });
  check_refused(code::length_mismatch, "", "block_start_values: 1 standard deviations for 2 coordinates",
                [&] { lm::block_start_values(ridge, {1.0}); });
  check_refused(code::missing_statement, "",
                "`lambda` starts from the ratio between the trace of the information and that of its matrix, which is not "
                "given",
                [&] { lm::block_start_values(quadratic, {1.0, 1.0}); });
  check_refused(code::invalid_number, "", "`lambda` cannot start from the trace ratio 0",
                [&] { lm::block_start_values(quadratic, {1.0, 1.0}, {0.0}); });
  check_refused(code::not_applicable, "",
                "only a law with a matrix structure has standard deviations and correlations of its own",
                [&] { lm::covariance_of_block(ridge, {0.0}); });
  const auto joint = describe(lm::mvgaussian_distrib(lm::diagonal_structure()), 2);
  check_refused(code::length_mismatch, "", "1 free coordinates for 2 hyperparameters",
                [&] { lm::covariance_of_block(joint, {0.0}); });
  std::vector<double> free(2, 0.0);
  check_refused(code::length_mismatch, "",
                "set_block_covariance: 2 standard deviations and as many rows and columns of correlations are needed",
                [&] { lm::set_block_covariance(joint, {{1.0}, {1.0}}, free); });
  check_refused(code::invalid_number, "",
                "set_block_covariance: the standard deviations must be positive and the correlation matrix positive definite",
                [&] { lm::set_block_covariance(joint, {{1.0, 1.0}, {1.0, 2.0, 2.0, 1.0}}, free); });
  check_refused(code::unknown_name, "",
                "there is no map `logg`; the maps are `log`, `logit`, `loglog`, `cloglog`, `exp`, `power`, `sqrt`, "
                "`asinh`, `atanh`, `probit` and 11 more",
                [] { lm::scalar_bijector_of({"logg", {}}); });
  check_refused(code::invalid_number, "", "the map `power`: it takes 1 numbers, not 0",
                [] { lm::scalar_bijector_of({"power", {}}); });
}
