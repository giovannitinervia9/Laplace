// Equations of hyperparameters: the terms of the engine against the same terms written with the engine's types, and
// against densities written by hand.
#include "equation_common.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>


using namespace equation_test;

TEST_CASE("hyperparameter equations: a standard deviation and the correlation of two effects") {
  // coordinates: the constant of mu, that of sigma, then two effects for each level of g
  using scaled_ar1 = laplace::pdmat::unit_diagonal_scaled_pdmat<laplace::pdmat::ar1_pdmat>;
  using law = laplace::distrib::mvgaussian1_distrib<scaled_ar1>;
  const auto model = with_block(
      [](lm::block_handle& u) {
        u.hyper("sd[1]") = lm::intercept_term() + lm::linear_term("of_g");
        u.hyper("correlation") = lm::intercept_term() + lm::linear_term("of_g");
      },
      2);
  const lm::lowered_penalties p = penalties_of(model);
  CHECK(coordinate_names(p) == labels{"sd[1]: intercept", "sd[1]: of_g", "sd[2]", "correlation: intercept",
                                      "correlation: of_g"});
  CHECK(p.coordinates[1] == lm::penalty_coordinate{"sd[1]: of_g", 0, 0, true});
  CHECK(p.coordinates[2] == lm::penalty_coordinate{"sd[2]", 0, 1, false});
  // the outer search bounds the steps of a hyperparameter, not those of the coefficients of an equation
  const auto outer = lm::lowered_outer_hyperparameters(p);
  REQUIRE(outer.size() == 5);
  for (const auto& h : outer) CHECK_FALSE(h.max_outer_step.has_value());
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].sources[0] ==
        lm::hyperparameter_source{-1, {}, {{0, 1.0, {1, 1, 1}, "intercept", "intercept"}, {1, 1.0, {7, 8, 9}, "linear(of_g)", "of_g"}}});
  CHECK(p.held.empty());

  const std::vector<std::vector<int>> replicates = {{2, 3}, {4, 5}, {6, 7}};
  const numbers ones(3, 1.0), rows{1, 7, 1, 8, 1, 9};
  const std::vector<le::penalty_term> by_hand = le::make_design_penalty_terms(
      laplace::penalty::distrib_penalty<law>(law(scaled_ar1(laplace::pdmat::ar1_pdmat(2)))), replicates,
      {{{}, {0, 1}, rows, 0.0}, {{}, {2}, ones, 0.0}, {{}, {3, 4}, rows, 0.0}});
  const std::vector<le::penalty_term> terms = lm::make_lowered_penalty_terms(p, 0);
  CHECK(terms.size() == 3);
  for (const le::penalty_term& t : terms) CHECK(t.design_coefficients == std::vector<int>{0, 1, 3, 4});
  double worst = 0.0;
  for (int point = 0; point < 3; ++point) {
    const numbers x = point_of(8, point);
    numbers u = point_of(5, point + 3);
    u[1] *= 0.1, u[4] *= 0.1;
    const criterion_sum a = evaluate(terms, lm::lowered_outer_hyperparameters(p), x, u);
    const criterion_sum b = evaluate(by_hand, hyper_list(5), x, u);
    CHECK(relative(a.value, b.value) <= 1e-14);
    for (const auto& [one, other] : {std::pair(a.x, b.x), std::pair(a.u, b.u), std::pair(a.xu, b.xu), std::pair(a.uu, b.uu)})
      worst = std::fmax(worst, largest_difference(one, other));
    penalty_sum s{0.0, numbers(8, 0.0)};
    for (std::size_t g = 0; g < 3; ++g) {
      const double w = 7.0 + static_cast<double>(g);
      add_gaussian(s, x, replicates[g], pair_precision(std::exp(u[0] + u[1] * w), std::exp(u[2]), std::tanh(u[3] + u[4] * w)));
    }
    CHECK(relative(a.value, s.value) <= 1e-13);
    CHECK(largest_difference(a.x, s.gradient) <= 1e-13);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("derivatives against the engine's types %.3g\n", worst);
  CHECK(worst <= 1e-13);

  // the outer coordinates of a model come after others
  const std::vector<le::penalty_term> later = lm::make_lowered_penalty_terms(p, 4);
  REQUIRE(later.size() == 3);
  CHECK(later[0].theta_source == std::vector<int>{4, 5, 6, 7, 8});
}

TEST_CASE("hyperparameter equations: beside it, a hyperparameter whose map is that of the criterion") {
  // the engine keeps the natural nu, and the criterion takes it from its logarithm: the design must not do so again
  const auto model = [] {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g"});
    u.coordinate("level", lm::named_distrib("student_t1"));
    u.coordinate("slope", lm::named_distrib("gaussian1"));
    u.hyper("level.sigma") = lm::linear_term("of_g");
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + u["level"] + u["slope"] * lm::column("x");
    return d;
  }();
  const lm::lowered_penalties p = penalties_of(model);
  CHECK(coordinate_names(p) == labels{"level.sigma: of_g", "level.nu", "slope.sigma"});
  check_values("a Student t with an equation on its scale", p, 8, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g) {
      const double sigma = std::exp(u[0] * (7.0 + static_cast<double>(g))), nu = std::exp(u[1]), z = x[2 + 2 * g] / sigma;
      s -= std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) - 0.5 * std::log(nu * std::acos(-1.0)) - std::log(sigma) -
           0.5 * (nu + 1.0) * std::log1p(z * z / nu);
      s += gaussian_part(x[3 + 2 * g], std::exp(u[2]));
    }
    return s;
  });
  CHECK(lm::make_lowered_penalty_terms(p, 0).size() == 4);  // one per level, and one for the coordinate without equation
}

TEST_CASE("hyperparameter equations: a block with one coordinate that has its own law") {
  // the table of a single law has the names without that of the coordinate, and the description has them with it
  const auto model = [](bool with_equation) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g"});
    u.coordinate("level", lm::named_distrib("gaussian1"));
    if (with_equation) u.hyper("level.sigma") = lm::intercept_term() + lm::linear_term("of_g");
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + u["level"];
    return d;
  };
  const lm::lowered_penalties plain = penalties_of(model(false));
  CHECK(coordinate_names(plain) == labels{"sigma"});
  check_values("one law", plain, 5, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g) s += gaussian_part(x[2 + g], std::exp(u[0]));
    return s;
  });
  const lm::lowered_penalties p = penalties_of(model(true));
  CHECK(coordinate_names(p) == labels{"sigma: intercept", "sigma: of_g"});
  check_values("one law with an equation", p, 5, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g) s += gaussian_part(x[2 + g], std::exp(u[0] + u[1] * (7.0 + static_cast<double>(g))));
    return s;
  });
}

TEST_CASE("hyperparameter equations: a bare name gives each hyperparameter its own coefficients") {
  const auto common = [](lm::block_handle& u) {
    u.hyper("sd") = lm::intercept_term();
    u.hyper("correlation") = lm::hold_value(0.0);
  };
  const lm::lowered_penalties p = penalties_of(with_block(common, 2));
  CHECK(coordinate_names(p) == labels{"sd[1]: intercept", "sd[2]: intercept"});
  CHECK(lm::make_lowered_penalty_terms(p, 0).size() == 1);
  check_values("sd by a bare name", p, 8, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t c = 2; c < 8; ++c) s += gaussian_part(x[c], std::exp(u[c % 2]));
    return s;
  });

  // the correlations of three coordinates are free coordinates of a matrix
  lm::model_description three;
  auto v = three.effects("v", {.by = "g", .size = 3});
  v.hyper("correlation[2]") = lm::intercept_term();
  three.response("y", lm::named_distrib("gaussian1"));
  three.parameter("mu") = lm::intercept_term() + v[1] + v[2] * lm::column("x") + v[3] * lm::column("z");
  CHECK(decided(penalties_of(three), "`correlation[2]` is a free coordinate of the matrix and not one of its entries: the "
                                     "coefficients of its equation have no reading of their own."));

  // what is said of one of them counts before what is said of all
  const auto one_held = [](lm::block_handle& u) {
    u.hyper("sd") = lm::intercept_term();
    u.hyper("sd[2]") = lm::hold_value(2.0);
  };
  CHECK(coordinate_names(penalties_of(with_block(one_held, 2))) == labels{"sd[1]: intercept", "correlation"});
}
