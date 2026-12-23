// The equations of a model and its declared objects (laplace/model/description.hpp): links, components, transitions,
// named values, blocks of coefficients and recursions.
#include <doctest/doctest.h>

#include "description_models.hpp"

#include <string>
#include <type_traits>
#include <vector>

using namespace model_description_test;

// assigning a handle to a handle would copy no equation, so it does not compile
static_assert(!std::is_copy_assignable_v<lm::parameter_handle>);
static_assert(!std::is_copy_assignable_v<lm::equation_handle>);
static_assert(!std::is_copy_assignable_v<lm::hyper_handle>);

namespace {
// a model edited by a function
template <class Edit>
lm::model_description edited(Edit edit) {
  lm::model_description m;
  edit(m);
  return m;
}
using model = lm::model_description;
const lm::block_coordinate_content& placement(const lm::model_term& t) {
  return std::get<lm::block_coordinate_content>(t.content);
}
}  // namespace

TEST_CASE("equations: links and components") {
  const auto one = lm::intercept_term();
  CHECK(all_differ({edited([](model&) {}), edited([&](model& m) { m.parameter("mu") = one; }),
                    edited([&](model& m) { m.parameter("sigma") = one; }),
                    edited([&](model& m) { m.parameter("mu").link(lm::log_map()); }),
                    edited([&](model& m) { m.parameter("mu").link(lm::log_map()) = one; }),
                    edited([&](model& m) { m.parameter("mu").link(lm::identity_map()) = one; }),
                    edited([&](model& m) { m.parameter("mu").per_component() = one; }),
                    edited([&](model& m) { m.parameter("mu").per_component().link(lm::log_map()); }),
                    edited([&](model& m) { m.parameter("mu").component(1) = one; }),
                    edited([&](model& m) { m.parameter("mu").component(2) = one; }),
                    edited([&](model& m) { m.parameter("mu").component(2).link(lm::log_map()) = one; }),
                    edited([&](model& m) {
                      m.parameter("mu") = one;
                      m.parameter("mu").component(2) = one + lm::linear_term("x");
                    }),
                    edited([&](model& m) { m.component_weight() = one; }),
                    edited([&](model& m) { m.component_weight(1) = one; }),
                    edited([&](model& m) { m.transition(1, 2) = one; }),
                    edited([&](model& m) { m.transition(2, 1) = one; })}));

  model m;
  m.parameter("mu").link(lm::log_map()) = one;
  m.parameter("mu") = lm::linear_term("x");  // new terms, the link stays
  CHECK(m.content().parameters.at("mu").equation.link == lm::log_map());
  m.parameter("mu").per_component() = one;
  CHECK(m.content().parameters.at("mu").per_component);
  m.parameter("mu") = one;
  CHECK(!m.content().parameters.at("mu").per_component);

  // reading a parameter stores nothing
  const model before = m;
  const auto read = m.parameter("phi").value();
  CHECK(m == before);
  CHECK(std::get<lm::parameter_value_content>(read.content) == lm::parameter_value_content{"phi", 0});
  CHECK(std::get<lm::parameter_value_content>(m.parameter("phi").component(2).value().content).component == 2);

  CHECK(refusal([&] { m.parameter("mu").component(0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.component_weight(0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.transition(0, 1); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.transition(1, 0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.component_weight().link(lm::log_map()); }) == lm::model_error_code::not_applicable);
  CHECK(refusal([&] { m.component_weight().value(); }) == lm::model_error_code::not_applicable);
}

TEST_CASE("equations: components with different terms share an effect") {
  model m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  auto u = m.effects("subject", {.by = "id", .size = 1});
  m.parameter("mu").component(1) = lm::intercept_term() + lm::linear_term("x") + u[1];
  m.parameter("mu").component(2) = lm::intercept_term() + u[1];
  const auto& c = m.content().parameters.at("mu").components;
  CHECK(c.at(1).terms->terms.size() == 3);
  CHECK(c.at(2).terms->terms.back() == c.at(1).terms->terms.back());
}

TEST_CASE("values: declared once, read by name") {
  model m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("x"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::intercept_term() + eta;
  CHECK(m.content().values.at("eta").terms.size() == 2);
  CHECK(std::get<lm::value_content>(m.content().parameters.at("mu").equation.terms->terms[0].content).value == "eta");
  CHECK(refusal([&] { m.value("eta", lm::intercept_term()); }) == lm::model_error_code::duplicate_name);
  CHECK_THROWS_WITH(m.value("eta", lm::intercept_term()), "a value named \"eta\" is declared already");
}

TEST_CASE("blocks: declaration and law") {
  const auto block = [](auto edit) {
    return edited([&](model& m) {
      auto u = m.effects("u", {.by = "g", .size = 2});
      edit(u);
    });
  };
  using handle = lm::block_handle;
  CHECK(all_differ(
      {block([](handle&) {}), edited([](model& m) { m.effects("u", {.by = "g", .size = 3}); }),
       edited([](model& m) { m.effects("u", {.by = "h", .size = 2}); }),
       edited([](model& m) { m.effects("v", {.by = "g", .size = 2}); }),
       edited([](model& m) { m.coefficients("u", {.size = 2}); }),
       edited([](model& m) { m.coefficients("u", {.size = 2, .copies = 2}); }),
       block([](handle& u) { u.law(lm::mvstudent_distrib()); }),
       block([](handle& u) { u.law(lm::mvgaussian_distrib(lm::diagonal_structure())); }),
       block([](handle& u) { u.joined_by(lm::gaussian_coupling(lm::ar1_correlation())); }),
       block([](handle& u) { u.across_levels(lm::ar1_correlation(), {.order = "t"}); }),
       block([](handle& u) { u.across_levels(lm::ar1_correlation(), {.order = "s"}); }),
       block([](handle& u) { u.across_levels(lm::known_precision("Q")); }),
       block([](handle& u) { u.role(lm::on_criterion); }), block([](handle& u) { u.role(lm::integrated); }),
       block([](handle& u) { u.hyper("sd") = lm::hold_value(1.0); }),
       block([](handle& u) { u.hyper("sd") = lm::shared("s"); }),
       block([](handle& u) { u.hyper("sd") = lm::intercept_term(); }),
       block([](handle& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("z"); }),
       block([](handle& u) { u.hyper("correlation") = lm::hold_value(1.0); })}));

  // a setting and an equation replace each other
  model m;
  auto u = m.effects("u", {.by = "g", .size = 2});
  u.hyper("sd") = lm::intercept_term();
  u.hyper("sd") = lm::hold_value(2.0);
  CHECK(std::get<lm::hyper_setting>(m.content().blocks.at("u").hyper.at("sd")) == lm::hold_value(2.0));

  // one named value in the equations of two hyperparameters shares its coefficients
  const auto common = m.value("common", lm::linear_term("z"));
  u.hyper("sd[1]") = lm::intercept_term() + common;
  u.hyper("sd[2]") = lm::intercept_term() + common;
  CHECK(std::get<lm::term_sum>(m.content().blocks.at("u").hyper.at("sd[1]")).terms.back() == lm::model_term(common));
}

TEST_CASE("blocks: named coordinates") {
  model m;
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("level").coordinate("spread", lm::named_distrib("gamma1"));
  const auto& c = m.content().blocks.at("u").coordinates;
  REQUIRE(c.size() == 2);
  CHECK(!c[0].law);
  CHECK(c[1].law == lm::named_distrib("gamma1"));
  CHECK(placement(u["level"]).coordinate == "level");
  CHECK(u["level"] == u[std::string("level")]);
  CHECK(refusal([&] { u.coordinate("level"); }) == lm::model_error_code::duplicate_name);

  auto sized = m.effects("v", {.by = "g", .size = 2});
  CHECK(refusal([&] { sized.coordinate("level"); }) == lm::model_error_code::not_applicable);
  CHECK(refusal([&] { sized[0]; }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.effects("v", {.by = "g", .size = 1}); }) == lm::model_error_code::duplicate_name);
  CHECK(refusal([&] { m.coefficients("v", {.size = 1}); }) == lm::model_error_code::duplicate_name);
  CHECK(refusal([&] { m.effects("w", {.size = 1}); }) == lm::model_error_code::missing_statement);
  CHECK(refusal([&] { m.effects("w", {.by = "g", .size = -1}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.coefficients("w", {.size = 0}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.coefficients("w", {.size = 1, .copies = 0}); }) == lm::model_error_code::invalid_number);
}

TEST_CASE("blocks: placement") {
  model m;
  auto u = m.effects("u", {.by = "g", .size = 2});
  auto b = m.coefficients("b", {.size = 2, .copies = 10});

  const auto scaled = u[2] * lm::column("age");
  CHECK(placement(scaled).coordinate == "2");
  CHECK(placement(scaled).multipliers == std::vector<std::string>{"age"});
  CHECK(scaled == lm::column("age") * u[2]);

  const lm::term_sum difference = u[1].at("winner") - u[1].at("loser");
  REQUIRE(difference.terms.size() == 2);
  CHECK(placement(difference.terms[0]).index_column == "winner");
  CHECK(!placement(difference.terms[0]).subtracted);
  CHECK(placement(difference.terms[1]).index_column == "loser");
  CHECK(placement(difference.terms[1]).subtracted);
  CHECK(-(-u[1]) == u[1]);

  const lm::term_sum membership =
      u[1].at("school1") * lm::column("w1") + u[1].at("school2") * lm::column("w2");
  CHECK(placement(membership.terms[1]).multipliers == std::vector<std::string>{"w2"});

  const auto copy = b.copy(3)[1] * lm::column("x");
  CHECK(placement(copy).copy == 3);
  CHECK(b.copy(3)["1"] == b.copy(3)[std::string("1")]);

  CHECK(equations_differ({u[1], u[2], -u[1], u[1].at("h"), scaled, scaled * lm::column("z"), difference, membership,
                          copy, b.copy(2)[1], b.copy(3)[1], b[1]}));

  CHECK(refusal([&] { b.copy(0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { b.copy(11); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { b.copy(1)[0]; }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { u.copy(1); }) == lm::model_error_code::invalid_number);
}

TEST_CASE("recursions: levels, what moves them and starts") {
  const auto recursion = [](auto edit) {
    return edited([&](model& m) {
      auto g = m.score_driven("g", {.order = "day"});
      edit(g);
    });
  };
  using handle = lm::recursion_handle;
  const auto one = lm::intercept_term();
  CHECK(all_differ(
      {recursion([](handle&) {}), edited([](model& m) { m.score_driven("h", {.order = "day"}); }),
       edited([](model& m) { m.score_driven("g", {.order = "t"}); }),
       edited([](model& m) { m.score_driven("g", {.order = "day", .series = "s"}); }),
       edited([](model& m) { m.score_driven("g", {.order = "day", .scaling = 1.0}); }),
       recursion([](handle& g) { g.level("mu"); }), recursion([](handle& g) { g.level("sigma"); }),
       recursion([](handle& g) { g.level("mu").score_of("sigma", {1}); }),
       recursion([](handle& g) { g.level("mu").score_of("sigma", {1, 2}); }),
       recursion([](handle& g) { g.level("mu").score_of("mu", {}); }),
       recursion([](handle& g) { g.level("mu").level_of("sigma", {1}); }),
       recursion([](handle& g) { g.level("mu").level_of("mu", {}); }),
       recursion([](handle& g) { g.level("mu").inside(lm::linear_term("x")); }),
       recursion([&](handle& g) { g.level("mu").coefficient("kappa[1]", one); }),
       recursion([&](handle& g) { g.level("mu").coefficient("xi[1]", one); }),
       recursion([](handle& g) { g.level("mu").start(lm::given_start("z1")); }),
       recursion([](handle& g) { g.start(lm::given_start("z1")).level("mu"); }),
       recursion([](handle& g) { g.start(lm::given_start("z2")); }),
       recursion([](handle& g) { g.start(lm::stationary_start()); }),
       recursion([&](handle& g) { g.start(lm::free_start(one)); }),
       recursion([](handle& g) { g.start(lm::free_start(lm::random_term("s"))); })}));

  model m;
  auto g = m.score_driven("g", {.order = "day"});
  g.level("mu").inside(lm::linear_term("x")).inside(lm::linear_term("z"));
  CHECK(m.content().recursions.at("g").levels.at("mu").inside.terms.size() == 2);
  CHECK(std::get<lm::recursion_level_content>(g["mu"].content) == lm::recursion_level_content{"g", "mu"});
  // placing a level does not declare it
  const model before = m;
  (void)g["sigma"];
  CHECK(m == before);
  CHECK(refusal([&] { g.level("mu").score_of("mu", {0}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { g.level("mu").level_of("mu", {1, 0}); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { m.score_driven("g", {.order = "day"}); }) == lm::model_error_code::duplicate_name);
}
