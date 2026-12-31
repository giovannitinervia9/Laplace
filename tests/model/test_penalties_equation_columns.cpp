// The columns of an equation of a hyperparameter: factors, offsets, held coefficients and declared values.
#include "equation_common.hpp"

using namespace equation_test;

namespace {

lm::data_table table_with_levels() {
  lm::data_table t = small_table();
  t.add_factor("region", codes{1, 1, 0, 0, 1, 1}, labels{"north", "south"});
  t.add_column("half", numbers{0.5, 0.5, -0.25, -0.25, 0.0, 0.0});
  return t;
}

double sum_of_levels(const numbers& x, const std::function<double(std::size_t)>& log_sd) {
  double s = 0.0;
  for (std::size_t g = 0; g < 3; ++g) s += gaussian_part(x[2 + g], std::exp(log_sd(g)));
  return s;
}

}  // namespace

TEST_CASE("hyperparameter equations: a factor of the levels") {
  const auto model = with_block([](lm::block_handle& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("region"); });
  const lm::lowered_penalties p = penalties_of(model, table_with_levels());
  CHECK(coordinate_names(p) == labels{"sd[1]: intercept", "sd[1]: region[south]"});
  CHECK(lm::make_lowered_penalty_terms(p, 0).size() == 2);  // the levels with one region share a term
  check_values("a factor", p, 5, [](const numbers& x, const numbers& u) {
    return sum_of_levels(x, [&](std::size_t g) { return u[0] + (g == 1 ? 0.0 : u[1]); });
  });
  CHECK(std::ranges::any_of(p.decisions, [](const lm::lowering_decision& d) {
    return d.term == "u" && d.text.starts_with("In the equation of `sd[1]`: ");
  }));
}

TEST_CASE("hyperparameter equations: an offset and a held coefficient") {
  const auto model = with_block([](lm::block_handle& u) {
    u.hyper("sd") = lm::intercept_term() + lm::offset_term("half") + lm::linear_term("of_g").hold(0.1);
  });
  const lm::lowered_penalties p = penalties_of(model, table_with_levels());
  CHECK(coordinate_names(p) == labels{"sd[1]: intercept"});
  CHECK(p.blocks[0].sources[0] == lm::hyperparameter_source{-1, {}, {{0, 1.0, {1, 1, 1}, "intercept", "intercept"},
                                                                     {-1, 0.1, {7, 8, 9}, "linear(of_g)", "of_g"},
                                                                     {-1, 1.0, {0.5, -0.25, 0.0}}}});
  const auto by_hand = [](const numbers& x, const numbers& u) {
    const double half[3] = {0.5, -0.25, 0.0};
    return sum_of_levels(x, [&](std::size_t g) { return u[0] + half[g] + 0.1 * (7.0 + static_cast<double>(g)); });
  };
  check_values("an offset and a held coefficient", p, 5, by_hand);

  // nothing is estimated
  const auto known = with_block([](lm::block_handle& u) { u.hyper("sd") = lm::term_sum(lm::offset_term("half")); });
  const lm::lowered_penalties q = penalties_of(known, table_with_levels());
  CHECK(q.coordinates.empty());
  check_values("an offset alone", q, 5, [](const numbers& x, const numbers&) {
    const double half[3] = {0.5, -0.25, 0.0};
    return sum_of_levels(x, [&](std::size_t g) { return half[g]; });
  });
}

TEST_CASE("hyperparameter equations: a declared value that two of them read") {
  lm::model_description d;
  const auto common = d.value("common", lm::linear_term("of_g"));
  auto u = d.effects("u", {.by = "g", .size = 2});
  u.hyper("sd[1]") = lm::intercept_term() + common;
  u.hyper("sd[2]") = common;
  u.hyper("correlation") = lm::hold_value(0.0);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u[1] + u[2] * lm::column("x");
  const lm::lowered_penalties p = penalties_of(d);
  CHECK(coordinate_names(p) == labels{"sd[1]: intercept", "common: of_g"});
  check_values("a declared value", p, 8, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g) {
      const double shared = u[1] * (7.0 + static_cast<double>(g));
      s += gaussian_part(x[2 + 2 * g], std::exp(u[0] + shared)) + gaussian_part(x[3 + 2 * g], std::exp(shared));
    }
    return s;
  });
}

TEST_CASE("hyperparameter equations: beside it, a hyperparameter shared with another block") {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 2});
  u.hyper("sd[1]") = lm::linear_term("of_g");
  u.hyper("sd[2]") = lm::shared("s");
  u.hyper("correlation") = lm::hold_value(0.0);
  auto v = d.effects("v", {.by = "h", .size = 1});
  v.hyper("sd") = lm::shared("s");
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u[1] + u[2] * lm::column("x") + v[1];
  const lm::lowered_penalties p = penalties_of(d);
  CHECK(coordinate_names(p) == labels{"sd[1]: of_g", "s"});
  std::vector<std::vector<int>> of_u, of_v;
  for (const lm::penalized_block& b : p.blocks) (b.term == "u" ? of_u : of_v) = b.replicates;
  check_values("a shared standard deviation", p, 10, [&](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g)
      s += gaussian_part(x[static_cast<std::size_t>(of_u[g][0])], std::exp(u[0] * (7.0 + static_cast<double>(g)))) +
           gaussian_part(x[static_cast<std::size_t>(of_u[g][1])], std::exp(u[1]));
    for (const std::vector<int>& r : of_v) s += gaussian_part(x[static_cast<std::size_t>(r[0])], std::exp(u[1]));
    return s;
  });
}
