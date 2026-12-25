// lower_penalties(), effects whose levels depend on each other: random walks, AR(1) and known precisions, against
// Gaussian densities written here; what is held or refused because the data cannot tell it apart.
#include "penalty_common.hpp"

using namespace penalty_test;

namespace {

// twelve rows, six levels in an order that is not that of their labels
lm::data_table dated() {
  codes level{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  const numbers time{3, 1, 6, 2, 5, 4};  // of a to f, so in time: b, d, a, f, e, c
  lm::data_table t;
  numbers y, when, x, uneven;
  for (std::size_t i = 0; i < level.size(); ++i) {
    y.push_back(std::sin(static_cast<double>(i)));
    x.push_back(std::cos(2.0 * static_cast<double>(i)));
    when.push_back(time[static_cast<std::size_t>(level[i])]);
    uneven.push_back(when.back() * when.back());
  }
  t.add_column("y", std::move(y));  // an array that is not moved in is a view
  t.add_column("x", std::move(x));
  t.add_column("t", std::move(when));
  t.add_column("uneven", std::move(uneven));
  t.add_factor("g", std::move(level), labels{"a", "b", "c", "d", "e", "f"});
  // tridiagonal, its rows by the labels in the order c, a, b, f, e, d
  numbers q(36, 0.0);
  for (std::size_t i = 0; i < 6; ++i) {
    q[7 * i] = 2.0 + 0.1 * static_cast<double>(i);
    if (i > 0) q[7 * i - 1] = q[7 * i - 6] = -0.6;
  }
  t.add_auxiliary_matrix("Q", lm::dense_matrix(std::move(q), 6, 6, lm::matrix_order::row_major),
                         labels{"c", "a", "b", "f", "e", "d"});
  numbers walk(36, 0.0);
  for (std::size_t i = 0; i + 1 < 6; ++i) walk[7 * i] += 1, walk[7 * i + 7] += 1, walk[7 * i + 1] -= 1, walk[7 * i + 6] -= 1;
  t.add_auxiliary_matrix("walk", lm::dense_matrix(std::move(walk), 6, 6, lm::matrix_order::row_major),
                         labels{"a", "b", "c", "d", "e", "f"});
  return t;
}

struct levels_model {
  lm::model_description d;
  explicit levels_model(lm::structure_description s, const std::string& order = "", bool with_constant = true,
                        const std::string& column = "") {
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(std::move(s), {.order = order});
    d.response("y", lm::named_distrib("gaussian1"));
    lm::term_sum mu = with_constant ? lm::intercept_term() + u[1] : lm::term_sum(u[1]);
    if (!column.empty()) mu = std::move(mu) + lm::linear_term(column);
    d.parameter("mu") = std::move(mu);
  }
};

// the coordinates of b, d, a, f, e, c when the effects start at `first`
std::vector<int> in_time(int first) { return {first + 1, first + 3, first, first + 5, first + 4, first + 2}; }

}  // namespace

TEST_CASE("lowered penalties: a random walk over the levels in the order of a column") {
  const auto p = penalties_of(levels_model(lm::random_walk_structure(1), "t").d, dated());
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{in_time(2)});
  CHECK(p.blocks[0].table.coordinates == labels{"b", "d", "a", "f", "e", "c"});
  CHECK(coordinate_names(p) == labels{"sd"});
  check_same_penalty("random walk", terms_at(p, {0.6}), 8, [](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    add_gaussian_differences(e, x, in_time(2), 0.6);
    return e;
  });
}

TEST_CASE("lowered penalties: the first level of a random walk is held where the model has a constant") {
  const auto with = penalties_of(levels_model(lm::random_walk_structure(1), "t").d, dated());
  CHECK(with.held == std::vector<lm::held_coordinate>{{3, 0.0}});
  CHECK(decided(with, "The law across the levels of `g` leaves their common value free, and the rest of the model gives it "
                      "already: the effect of the level `b` is held at 0."));
  const auto without = penalties_of(levels_model(lm::random_walk_structure(1), "t", false).d, dated());
  CHECK(without.held.empty());
  CHECK(without.decisions.empty());
  // a smooth has the constant in its span
  lm::model_description d = levels_model(lm::random_walk_structure(1), "t", false).d;
  auto u = d.effects("v", {.by = "g", .size = 1});
  d.parameter("mu") = u[1] + lm::smooth_term("x", {.dimension = 4});
  u.across_levels(lm::random_walk_structure(1), {.order = "t"});
  d.content().blocks.erase("u");
  CHECK(penalties_of(d, dated()).held.size() == 1);
}

TEST_CASE("lowered penalties: a random walk of order two beside a line in its order") {
  const auto p = penalties_of(levels_model(lm::random_walk_structure(2), "t").d, dated());
  CHECK(p.held.size() == 1);
  const std::string refused =
      "block `u`: its random walk leaves free a polynomial of degree 1 in the order of the levels, which the rest of the "
      "model gives already. Remove the term in `t`, or use a random walk of a lower order";
  check_penalties_refused(levels_model(lm::random_walk_structure(2), "t", true, "t").d, code::not_identified, refused,
                          dated());
  // a smooth does not penalize the line in its variable, and has others that it does penalize
  const auto beside = [](const std::string& column) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::random_walk_structure(2), {.order = "t"});
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + u[1] + lm::smooth_term(column, {.dimension = 6});
    return d;
  };
  check_penalties_refused(beside("t"), code::not_identified, refused, dated());
  CHECK(penalties_of(beside("x"), dated()).held.size() == 1);
  CHECK(penalties_of(beside("uneven"), dated()).held.size() == 1);
  // the line is no polynomial of degree 0
  CHECK(penalties_of(levels_model(lm::random_walk_structure(1), "t", true, "t").d, dated()).held.size() == 1);
}

TEST_CASE("lowered penalties: a random walk beside a recursion or in its start") {
  const auto with = [](bool in_start) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::random_walk_structure(1), {.order = "of_g"});
    d.response("y", lm::named_distrib("gaussian1"));
    lm::score_driven_options o{.order = "day", .series = "g"};
    if (in_start) o.start = lm::free_start(u[1]);
    const lm::term_sum state = lm::intercept_term() + lm::score_driven_term(std::move(o));
    d.parameter("mu") = in_start ? state : state + u[1];
    d.parameter("sigma") = lm::intercept_term() + lm::random_term("h");
    return d;
  };
  for (const bool in_start : {false, true}) {
    CAPTURE(in_start);
    const auto d = with(in_start);
    const lm::lowered_model low = lowered(d);
    const auto p = lm::lower_penalties(d, small_table(), low);
    REQUIRE(p.blocks.size() == 2);
    const std::size_t walk = p.blocks[0].term == "u" ? 0 : 1;
    REQUIRE(p.blocks[walk].term == "u");
    REQUIRE(p.blocks[walk].replicates.size() == 1);
    for (const int c : p.blocks[walk].replicates[0]) CHECK(low.coordinates.at(static_cast<std::size_t>(c)).equation.empty());
    // with a start of its own the constant is inside the step, and the effects in the start are in no design
    CHECK(p.held.size() == (in_start ? 0u : 1u));
    CHECK(p.decisions.size() == (in_start ? 0u : 1u));
  }
}

TEST_CASE("lowered penalties: a random walk beside a recursion with a free start") {
  // with y(t) = f(t) + u, f(t+1) = w + xi f(t) + kappa s(t) and s the score, u + c, f(1) - c and w - c (1 - xi) give the
  // same numbers: the constant w and the start make up for a shift of all the levels, though neither is in the design
  const auto held = [](const lm::score_driven_options& options, const lm::term_sum& constant = lm::intercept_term(),
                       const lm::term_sum& xi = lm::intercept_term()) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::random_walk_structure(1), {.order = "of_g"});
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = constant + lm::score_driven_term(options).coefficient("xi[1]", xi) + u[1];
    return lm::lower_penalties(d, small_table(), lowered(d)).held.size();
  };
  const lm::term_sum one = lm::intercept_term();
  const auto starting = [](const lm::term_sum& start) {
    return lm::score_driven_options{.order = "day", .series = "g", .start = lm::free_start(start)};
  };
  CHECK(held(starting(one)) == 1);
  CHECK(held(starting(lm::linear_term("g", {.coding = lm::factor_coding::full}))) == 1);
  // what cannot move, or moves under a law
  CHECK(held(starting(lm::intercept_term().hold(0.0))) == 0);
  CHECK(held(starting(lm::random_term("g"))) == 0);
  CHECK(held(starting(one), lm::intercept_term().hold(0.0)) == 0);
  CHECK(held({.order = "day", .series = "g", .start = lm::given_start("z")}) == 0);
  // w cannot follow a xi that changes with the row; the states before the first are zero, and with two lags they enter
  CHECK(held(starting(one), one, one + lm::linear_term("z")) == 0);
  lm::score_driven_options two = starting(one);
  two.state_lags = 2;
  CHECK(held(two) == 0);
}

TEST_CASE("lowered penalties: a random walk beside a level without its own past") {
  // f(t+1) = w + kappa s(t): a held w cannot follow the shift
  const auto held = [](const lm::term_sum& constant) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::random_walk_structure(1), {.order = "of_g"});
    d.response("y", lm::named_distrib("gaussian1"));
    auto f = d.score_driven("f", {.order = "day", .series = "g"});
    f.level("mu").level_of("mu", {}).start(lm::free_start(lm::intercept_term()));
    d.parameter("mu") = constant + f["mu"] + u[1];
    return lm::lower_penalties(d, small_table(), lowered(d)).held.size();
  };
  CHECK(held(lm::intercept_term()) == 1);
  CHECK(held(lm::intercept_term().hold(0.0)) == 0);
}

#ifdef LAPLACE_TEST_HAS_FORMULA  // the sum of the curve and of the effects is a formula
TEST_CASE("lowered penalties: a random walk beside a smooth of a value that has the constant") {
  const auto held = [](const lm::term_sum& rest, const lm::smooth_of_term_options& options) {
    lm::model_description d;
    auto u = d.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::random_walk_structure(1), {.order = "of_g"});
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = u[1] + lm::smooth_of_term(lm::linear_term("x"), options) + rest;
    const lm::lowered_model low = lowered(d);
    return lm::lower_penalties(d, small_table(), low).held.size() + low.held.size();
  };
  const lm::value_range range{0.0, 7.0};
  const lm::term_sum nothing;
  CHECK(held(nothing, {.range = range}) == 1);
  CHECK(held(nothing, {.basis = lm::smooth_basis::legendre, .range = range}) == 1);
  CHECK(held(lm::intercept_term(), {.range = range}) == 2);  // the constant of the curve, and the first level
  // a penalty that the constant does not escape
  CHECK(held(nothing, {.penalty = lm::oscillator_penalty(3.0, 1), .range = range}) == 0);
}
#endif

TEST_CASE("lowered penalties: AR(1) over the levels") {
  const auto p = penalties_of(levels_model(lm::ar1_correlation(), "uneven").d, dated());
  CHECK(coordinate_names(p) == labels{"sd", "correlation"});
  CHECK(p.held.empty());
  CHECK(decided(p, "The levels of `g` are not equally spaced in `uneven`, and their law uses the order alone."));
  const double sd = 0.8, r = 0.55;
  check_same_penalty("AR(1)", terms_at(p, {sd, r}), 8, [&](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    numbers q(36, 0.0);
    const double v = sd * sd * (1.0 - r * r);
    for (std::size_t i = 0; i < 6; ++i) {
      q[7 * i] = (i == 0 || i == 5 ? 1.0 : 1.0 + r * r) / v;
      if (i > 0) q[7 * i - 1] = q[7 * i - 6] = -r / v;
    }
    add_gaussian(e, x, in_time(2), q);
    return e;
  });
}

TEST_CASE("lowered penalties: a known precision, its rows matched to the levels by label") {
  const auto p = penalties_of(levels_model(lm::known_precision("Q")).d, dated());
  CHECK(p.blocks.at(0).replicates == std::vector<std::vector<int>>{{2, 3, 4, 5, 6, 7}});
  CHECK(p.held.empty());
  check_same_penalty("known precision", terms_at(p, {1.3}), 8, [](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    numbers q(36, 0.0);
    for (std::size_t i = 0; i < 6; ++i) {
      q[7 * i] = (2.0 + 0.1 * static_cast<double>(i)) / 1.69;
      if (i > 0) q[7 * i - 1] = q[7 * i - 6] = -0.6 / 1.69;
    }
    add_gaussian(e, x, {4, 2, 3, 7, 6, 5}, q);  // c, a, b, f, e, d
    return e;
  });
  // the precision of a random walk is flat along the constant
  CHECK(penalties_of(levels_model(lm::known_precision("walk")).d, dated()).held ==
        std::vector<lm::held_coordinate>{{2, 0.0}});
}

TEST_CASE("lowered penalties: independent coordinates that each depend across the levels") {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g"});
  u.coordinate("level").coordinate("slope");
  u.law(lm::mvgaussian_distrib(lm::diagonal_structure())).across_levels(lm::random_walk_structure(1), {.order = "t"});
  u.hyper("sd[slope]") = lm::hold_value(0.2);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u["level"] + u["slope"] * lm::column("x");
  const auto p = penalties_of(d, dated());
  REQUIRE(p.blocks.size() == 2);
  CHECK(p.blocks[0].part == "level");
  CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{{4, 8, 2, 12, 10, 6}});
  CHECK(p.blocks[1].part == "slope");
  CHECK(p.blocks[1].replicates == std::vector<std::vector<int>>{{5, 9, 3, 13, 11, 7}});
  CHECK(p.blocks[1].sources[0] == lm::hyperparameter_source{-1, 0.2});
  CHECK(coordinate_names(p) == labels{"sd"});
  // the slope has no fixed part in the model, so its common value stays
  CHECK(p.held == std::vector<lm::held_coordinate>{{4, 0.0}});
}
