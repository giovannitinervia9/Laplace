// The description of laws, structures, maps, hyperparameter settings and responses (laplace/model/
// distrib_description.hpp, laplace/model/description.hpp): every factory, property and refusal.
#include <doctest/doctest.h>

#include "description_models.hpp"

#include <cmath>
#include <map>
#include <string>
#include <vector>

using namespace model_description_test;

TEST_CASE("law description: settings of a hyperparameter") {
  CHECK(lm::estimate_value() == lm::hyper_setting{});
  CHECK(lm::hold_value(2.0).values == std::vector<double>{2.0});
  CHECK(lm::candidate_values({0.1, 1.0}).values == std::vector<double>{0.1, 1.0});
  CHECK(lm::candidate_values(lm::log_grid(0.1, 10.0, 5)).grid == lm::log_spaced_values{0.1, 10.0, 5});
  CHECK(lm::shared("tau") == lm::estimate_value().shared("tau"));
  const auto law = [](lm::hyper_setting s) { return lm::lasso_law({.lambda = s}); };
  CHECK(laws_differ({lm::lasso_law(), law(lm::estimate_value()), law(lm::hold_value(0.1)), law(lm::hold_value(0.2)),
                     law(lm::candidate_values({0.1})), law(lm::candidate_values({0.1, 0.2})),
                     law(lm::candidate_values(lm::log_grid(0.1, 0.2, 2))),
                     law(lm::candidate_values(lm::log_grid(0.1, 0.2, 3))), law(lm::shared("tau")),
                     law(lm::shared("rho")), law(lm::candidate_values({0.1, 0.2}).shared("tau")),
                     law(lm::candidate_values(lm::grid_from_data())), law(lm::candidate_values(lm::grid_from_data(10))),
                     law(lm::candidate_values(lm::grid_from_data(50, 0.01)))}));
  CHECK(lm::candidate_values(lm::grid_from_data()).data_grid == lm::data_spaced_values{50, 1e-3});
  CHECK(refusal([&] { lm::log_grid(0.0, 1.0, 5); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { lm::log_grid(1.0, 1.0, 5); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { lm::log_grid(0.1, 1.0, 1); }) == lm::model_error_code::invalid_number);
  for (const auto& [count, ratio] : {std::pair(1, 0.1), std::pair(5, 0.0), std::pair(5, 1.0), std::pair(5, std::nan(""))})
    CHECK(refusal([&, count = count, ratio = ratio] { lm::grid_from_data(count, ratio); }) == lm::model_error_code::invalid_number);
}

TEST_CASE("law description: maps") {
  const std::vector<lm::map_description> maps = {
      lm::identity_map(), lm::log_map(), lm::exp_map(), lm::logit_map(), lm::probit_map(), lm::cauchit_map(), lm::cloglog_map(),
      lm::loglog_map(), lm::inverse_map(), lm::inverse_sq_map(), lm::sqrt_map(), lm::atanh_map(), lm::asinh_map(),
      lm::affine_map(1.0, 2.0), lm::affine_map(2.0, 1.0), lm::power_map(3.0), lm::softplus_map(1.0),
      lm::bounded_map(0.0, 2.0), lm::lower_bounded_map(1.0), lm::upper_bounded_map(1.0), lm::box_cox_map(0.5),
      lm::yeo_johnson_map(0.5)};
  std::vector<lm::distrib_description> laws;
  for (const auto& m : maps) laws.push_back(lm::named_distrib("gaussian1").transformed(m));
  CHECK(laws_differ(laws));
  CHECK(lm::bounded_map(0.0, 2.0).numbers == std::vector<double>{0.0, 2.0});
}

TEST_CASE("law description: structures and vector laws") {
  const auto g = [](lm::structure_description s) { return lm::mvgaussian_distrib(std::move(s)); };
  CHECK(laws_differ({lm::mvgaussian_distrib(), g(lm::unstructured_structure()), g(lm::diagonal_structure()),
                     g(lm::factor_structure(1)), g(lm::factor_structure(2)), g(lm::random_walk_structure(1)),
                     g(lm::random_walk_structure(2)), g(lm::known_precision("Q")), g(lm::known_precision("R")),
                     g(lm::unstructured_correlation()), g(lm::ar1_correlation()),
                     g(lm::compound_symmetry_correlation()), g(lm::toeplitz_correlation()),
                     g(lm::graph_correlation({{1, 2}})), g(lm::graph_correlation({{1, 2}, {2, 3}})),
                     g(lm::scaled_structure(lm::ar1_correlation())),
                     g(lm::scaled_structure(lm::graph_correlation({{1, 2}}))), lm::mvstudent_distrib(),
                     lm::mvstudent_distrib(lm::ar1_correlation()), lm::multinomial_distrib(),
                     lm::dirichlet_distrib()}));
  CHECK(refusal([&] { lm::factor_structure(0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { lm::random_walk_structure(0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { lm::graph_correlation({{0, 1}}); }) == lm::model_error_code::invalid_number);

  const std::vector<lm::distrib_description> margins = {lm::named_distrib("gaussian1"), lm::named_distrib("gamma1")};
  const auto c = lm::copula_distrib(margins, lm::ar1_correlation());
  CHECK(c == lm::copula_distrib(margins, lm::gaussian_coupling(lm::ar1_correlation())));
  CHECK(c.margins == margins);
  CHECK(laws_differ({c, lm::copula_distrib(margins, lm::unstructured_correlation()),
                     lm::copula_distrib({margins[1], margins[0]}, lm::ar1_correlation()),
                     lm::copula_distrib(margins, lm::student_coupling(lm::ar1_correlation()))}));
}

TEST_CASE("law description: ready laws of coefficients") {
  const auto v = lm::hold_value(0.5);
  CHECK(laws_differ({lm::ridge_law(), lm::ridge_law({.sigma = v}), lm::lasso_law(), lm::lasso_law({.lambda = v}),
                     lm::elastic_net_law(), lm::elastic_net_law({.lambda = v}), lm::elastic_net_law({.alpha = v}),
                     lm::scad_law(), lm::scad_law({.lambda = v}), lm::scad_law({.a = v}), lm::mcp_law(),
                     lm::mcp_law({.lambda = v}), lm::mcp_law({.gamma = v}), lm::group_lasso_law(),
                     lm::group_lasso_law({.sigma = v}), lm::quadratic_law("S"), lm::quadratic_law("T")}));

  // the parameters carry the names of the distrib that the ready law stands for
  using settings = std::map<std::string, lm::hyper_setting>;
  CHECK(lm::ridge_law({.sigma = v}).parameters == settings{{"sigma", v}});
  CHECK(lm::lasso_law({.lambda = v}).parameters == settings{{"lambda", v}});
  CHECK(lm::elastic_net_law({.lambda = v, .alpha = v}).parameters == settings{{"alpha", v}, {"lambda", v}});
  CHECK(lm::scad_law({.lambda = v, .a = v}).parameters == settings{{"a", v}, {"lambda", v}});
  CHECK(lm::mcp_law({.lambda = v, .gamma = v}).parameters == settings{{"gamma", v}, {"lambda", v}});
  CHECK(lm::group_lasso_law({.sigma = v}).parameters == settings{{"sigma", v}});
}

TEST_CASE("law description: properties") {
  const auto p = [] { return lm::named_distrib("poisson"); };
  CHECK(laws_differ({p(), lm::named_distrib("negbin2"), p().hold("mu", 1.0), p().hold("mu", 2.0),
                     p().hyper("mu", lm::shared("m")), p().truncated({.above = 0}), p().truncated({.from = 0}),
                     p().truncated({.below = 9}), p().truncated({.to = 9}), p().truncated({.from = 1, .to = 9}),
                     p().inflated_at(0), p().inflated_at(1), p().adjusted_at(0), p().inflated_at(0).inflated_at(1),
                     p().transformed(lm::log_map()), p().mixture(2), p().mixture(3),
                     p().latent_classes(2, {.by = "id"}), p().latent_classes(2, {.by = "subject"}),
                     p().hidden_states(2, {.order = "t"}), p().hidden_states(2, {.order = "day"}),
                     p().hidden_states(2, {.order = "t", .series = "s"}),
                     p().hidden_states(2, {.order = "t", .initial = lm::free_initial()})}));
  CHECK(p().hidden_states(2, {.order = "t", .initial = lm::uniform_initial()}) ==
        p().hidden_states(2, {.order = "t"}));
  // properties are not a nesting: the order of the calls has no meaning
  CHECK(p().truncated({.to = 9}).mixture(2).hold("mu", 1.0) == p().hold("mu", 1.0).mixture(2).truncated({.to = 9}));

  CHECK(refusal([&] { p().truncated({}); }) == lm::model_error_code::missing_statement);
  CHECK(refusal([&] { p().truncated({.above = 0, .from = 1}); }) == lm::model_error_code::contradictory_statement);
  CHECK(refusal([&] { p().truncated({.below = 5, .to = 5}); }) == lm::model_error_code::contradictory_statement);
  CHECK(refusal([&] { p().truncated({.to = 9}).truncated({.from = 1}); }) ==
        lm::model_error_code::contradictory_statement);
  CHECK(refusal([&] { p().transformed(lm::log_map()).transformed(lm::sqrt_map()); }) ==
        lm::model_error_code::contradictory_statement);
  CHECK(refusal([&] { p().mixture(1); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { p().latent_classes(1, {.by = "id"}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { p().hidden_states(1, {.order = "t"}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { p().mixture(2).latent_classes(2, {.by = "id"}); }) ==
        lm::model_error_code::contradictory_statement);
  CHECK(refusal([&] { p().mixture(2).hidden_states(2, {.order = "t"}); }) ==
        lm::model_error_code::contradictory_statement);
  CHECK_THROWS_WITH(p().mixture(1), "poisson.mixture(): at least 2 components are needed");
}

TEST_CASE("response description: every form") {
  const auto model = [](lm::response_description r) {
    lm::model_description m;
    m.response(std::move(r), lm::named_distrib("weibull"));
    return m;
  };
  CHECK(lm::response_description("y") == lm::column_response("y"));
  CHECK(lm::response_description({"a", "b"}) == lm::column_response({"a", "b"}));
  CHECK(all_differ({model("y"), model({"y", "z"}), model({"z", "y"}), model(lm::column_response("y").entry("a")),
                    model(lm::column_response("y").exit("a")), model(lm::column_response("y").field("size", "n")),
                    model(lm::column_response("y").field("size", "k")), model(lm::interval_response("y", "z")),
                    model(lm::right_censored_response("y", "z")), model(lm::left_censored_response("y", "z")),
                    model(lm::box_cox_response("y")), model(lm::interval_response("y", "z").entry("a").exit("b"))}));

  // response() returns what it stores
  lm::model_description m;
  m.response("y", lm::named_distrib("binomial")).field("size", "n");
  CHECK(m.content().response->fields.at("size") == "n");
  CHECK(contains(lm::description_text(m), "\"size\": \"n\""));
  m.response("z", lm::named_distrib("poisson"));
  CHECK(m.content().response->fields.empty());
  CHECK(m.content().distrib->name == "poisson");

  lm::model_description weighted = m;
  weighted.weights("w");
  CHECK(texts_and_values_differ(m, weighted));
}
