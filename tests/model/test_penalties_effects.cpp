// lower_penalties(), effects of groupings and blocks of coefficients: against the priors that the engine's tests write by
// hand and against Gaussian densities written here; the places where the hyperparameters are read.
#include "../engine/engine_models.hpp"
#include "penalty_common.hpp"

using namespace penalty_test;
namespace et = engine_test;

namespace {

labels numbered(const std::string& name, int n) {
  labels l;
  for (int k = 1; k <= n; ++k) l.push_back(name + std::to_string(k));
  return l;
}

lm::data_table table_of(const le::row_model_spec& s) {
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("x", s.design[1].value);
  t.add_column("w", s.design[3].value);
  t.add_factor("g", s.group, numbered("g", s.n_groups));
  if (!s.crossed.empty()) t.add_factor("b", s.crossed[0].group, numbered("b", s.crossed[0].n_groups));
  return t;
}

}  // namespace

TEST_CASE("lowered penalties: the engine's prior of a group effect") {
  const le::row_model_spec s = et::gauss_spec(200, 9, 11);
  auto d = gaussian(lm::intercept_term() + lm::linear_term("x") + lm::random_term("g"));
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w");
  const auto p = penalties_of(d, table_of(s));
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].owner == lm::block_owner_kind::term);
  CHECK(p.blocks[0].equation == "mu");
  CHECK(p.blocks[0].term == "random(g)");
  CHECK(p.blocks[0].part.empty());
  CHECK(p.blocks[0].replicate_labels == numbered("g", 9));
  CHECK(coordinate_names(p) == labels{"sd[1]"});
  CHECK(p.held.empty());
  check_same_penalty("one effect per level", terms_at(p, {0.7}), 13, {et::group_gaussian_prior(s, 0, -1, 0.7)});
  // the hyperparameter is read from the outer coordinate asked for
  const auto terms = lm::make_lowered_penalty_terms(p, 5);
  REQUIRE(terms.size() == 1);
  CHECK(terms[0].theta_source == std::vector<int>{5});
}

TEST_CASE("lowered penalties: two effects per level with a covariance, and an effect of a crossed factor") {
  const int G = 9, H = 5;
  const le::row_model_spec s = et::crossed_spec(300, G, H, 13);
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("b") + u[1];
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w") + u[2];
  const auto p = penalties_of(d, table_of(s));
  REQUIRE(p.blocks.size() == 2);
  // the order is that of the terms of the lowered model
  const std::size_t pair = p.blocks[0].owner == lm::block_owner_kind::block ? 0 : 1;
  CHECK(p.blocks[pair].term == "u");
  CHECK(p.blocks[pair].equation.empty());
  numbers natural(4);
  for (std::size_t k = 0; k < 4; ++k) {
    const lm::penalty_coordinate& c = p.coordinates.at(k);
    natural[k] = c.block != static_cast<int>(pair) ? 0.8 : numbers{0.5, 1.4, -0.3}[static_cast<std::size_t>(c.hyperparameter)];
  }
  check_same_penalty("a pair per level and a crossed effect", terms_at(p, natural), 4 + 2 * G + H, [&](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    for (int g = 0; g < G; ++g) add_gaussian(e, x, {4 + 2 * g, 5 + 2 * g}, pair_precision(0.5, 1.4, -0.3));
    for (int h = 0; h < H; ++h) add_gaussian(e, x, {4 + 2 * G + h}, {1.0 / 0.64});
    return e;
  });
}

TEST_CASE("lowered penalties: an intercept and a slope of one term, with independent effects") {
  const auto p = penalties_of(gaussian(
      lm::intercept_term() + lm::random_term("g", {"1", "x"}, {.structure = lm::diagonal_structure()})));
  CHECK(coordinate_names(p) == labels{"sd[1]", "sd[x]"});
  const auto correlated = penalties_of(gaussian(lm::intercept_term() + lm::random_term("g", {"1", "x"})));
  CHECK(correlated.blocks.at(0).term == "random(g: 1, x)");
  CHECK(coordinate_names(correlated) == labels{"sd[1]", "sd[x]", "correlation"});
  // mu and sigma have a constant each; then the constant and the slope of a, b, c
  check_same_penalty("independent intercept and slope", terms_at(p, {0.6, 1.7}), 8, [](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    for (const int c : {2, 4, 6}) add_gaussian(e, x, {c}, {1.0 / 0.36}), add_gaussian(e, x, {c + 1}, {1.0 / 2.89});
    return e;
  });
}

TEST_CASE("lowered penalties: a level without rows has its law") {
  lm::data_table t;
  t.add_column("y", numbers{1.0, 2.0, 0.5, 1.5});
  t.add_factor("g", codes{0, 0, 2, 2}, labels{"a", "empty", "c"});
  const auto p = penalties_of(gaussian(lm::intercept_term() + lm::random_term("g")), t);
  CHECK(p.blocks.at(0).replicates == std::vector<std::vector<int>>{{2}, {3}, {4}});
  CHECK(p.blocks.at(0).replicate_labels == labels{"a", "empty", "c"});
}

TEST_CASE("lowered penalties: a law for each coordinate of a block") {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g"});
  u.coordinate("level", lm::named_distrib("gaussian1")).coordinate("slope", lm::named_distrib("logistic"));
  u.hyper("slope.sigma") = lm::hold_value(0.9);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u["level"] + u["slope"] * lm::column("x");
  const auto p = penalties_of(d);
  CHECK(coordinate_names(p) == labels{"level.sigma"});
  REQUIRE(p.blocks.at(0).sources.size() == 2);
  CHECK(p.blocks[0].sources[1] == lm::hyperparameter_source{-1, 0.9});
  check_same_penalty("one law per coordinate", terms_at(p, {0.4}), 8,
                     {et::univariate_prior(laplace::distrib::gaussian1_distrib{}, 2, 3, 2, {-1}, {0.4}),
                      et::univariate_prior(laplace::distrib::logistic_distrib{}, 3, 3, 2, {-1}, {0.9})});
}

TEST_CASE("lowered penalties: copies of a block without a grouping") {
  lm::model_description d;
  auto b = d.coefficients("b", {.size = 2, .copies = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + b.copy(2)[1] * lm::column("x") + b.copy(1)[2] * lm::column("z");
  d.parameter("sigma") = lm::intercept_term() + b.copy(1)[1] * lm::column("x") + b.copy(2)[2];
  const auto p = penalties_of(d);
  CHECK(p.blocks.at(0).replicate_labels == labels{"copy[1]", "copy[2]"});
  check_same_penalty("two copies", terms_at(p, {0.8, 1.2, 0.5}), 6, [](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    for (const int c : {1, 3}) add_gaussian(e, x, {c, c + 1}, pair_precision(0.8, 1.2, 0.5));
    return e;
  });
}

TEST_CASE("lowered penalties: held, shared and candidate values of hyperparameters") {
  const auto with = [](lm::hyper_setting of_mu, lm::hyper_setting of_sigma) {
    auto d = gaussian(lm::intercept_term() + lm::random_term("g", {.hyper = {{"sd", std::move(of_mu)}}}));
    d.parameter("sigma") = lm::intercept_term() + lm::random_term("h", {.hyper = {{"sd", std::move(of_sigma)}}});
    return penalties_of(d);
  };
  const auto one = with(lm::shared("tau"), lm::shared("tau"));
  CHECK(coordinate_names(one) == labels{"tau"});
  REQUIRE(one.blocks.size() == 2);
  CHECK(one.blocks[0].sources[0].coordinate == 0);
  CHECK(one.blocks[1].sources[0].coordinate == 0);

  const auto held = with(lm::hold_value(0.5), lm::estimate_value());
  CHECK(coordinate_names(held) == labels{"sd[1]"});
  CHECK(held.coordinates[0].block == 1);
  CHECK(held.blocks[0].sources[0] == lm::hyperparameter_source{-1, 0.5});

  auto candidates = with(lm::candidate_values({0.1, 1.0}), lm::hold_value(1.0));
  CHECK(candidates.coordinates.empty());
  CHECK(candidates.blocks[0].sources[0] == lm::hyperparameter_source{});
  std::string text;
  try {
    lm::make_lowered_penalty_terms(candidates, 0);
  } catch (const lm::model_error& e) {
    text = e.what();
  }
  CHECK(text == "equation of `mu`, term `random(g)`: its hyperparameter `sd[1]` has candidate values, and none is chosen");
  candidates.blocks[0].sources[0].value = 0.1;
  CHECK(lm::make_lowered_penalty_terms(candidates, 0).size() == 2);
}
