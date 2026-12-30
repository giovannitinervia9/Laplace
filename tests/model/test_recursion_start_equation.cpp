// lower_plain_model(), the equation of the free start of a score-driven recursion: explanatory variables, random effects,
// shared covariates across levels, non-identified starts and held slopes.
#include <doctest/doctest.h>

#include "recursion_lowering_common.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace lower_test;

namespace {

lm::score_driven_model_term state(lm::score_driven_options o = {}) {
  o.order = "day", o.series = "g";
  return lm::score_driven_term(std::move(o));
}

lm::term_sum with_state(lm::score_driven_options o = {}) { return lm::intercept_term() + state(std::move(o)); }

lm::model_description declared(const std::function<void(lm::recursion_handle&)>& say) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu");
  f.level("sigma");
  say(f);
  m.parameter("mu") = lm::intercept_term() + f["mu"];
  m.parameter("sigma") = lm::intercept_term() + f["sigma"];
  return m;
}

void check_builds(const lm::lowered_model& m) {
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

}  // namespace

TEST_CASE("recursion start equation: constant and explanatory variable") {
  const auto m = lowered(gaussian(with_state({.start = lm::free_start(lm::intercept_term() + lm::linear_term("x"))})));
  const le::row_recursion& r = m.spec.reduction.recursion;
  CHECK(r.start == le::row_recursion_start::free);
  CHECK(r.start_slot == 4);
  CHECK(m.coordinates[4] == lm::lowered_coordinate{"mu.start", "intercept", "intercept", {0}});
  CHECK(m.coordinates[5] == lm::lowered_coordinate{"mu.start", "linear(x)", "x", {0}});
  CHECK(r.n_start_covariates == 1);
  CHECK(r.start_covariates == numbers{1, 3, 5});
  REQUIRE(r.start_terms.size() == 1);
  CHECK(r.start_terms[0].level == 0);
  CHECK(r.start_terms[0].covariate == 0);
  CHECK(r.start_terms[0].slot == 5);
  CHECK(m.spec.design.size() == 1);  // only the constant of sigma; neither start coordinate is in the design
  for (const le::design_entries& d : m.spec.design)
    for (int c : d.coefficient) CHECK((c != 4 && c != 5));
  CHECK(decided(m, "mu", "",
                "The start of each series reads `linear(x)` in its first row; the term has other values in the rows that "
                "follow."));
  check_builds(m);
}

TEST_CASE("recursion start equation: random intercept and slope") {
  const auto m = lowered(gaussian(with_state({.start = lm::free_start(lm::random_term("g", {"1", "x"}))})));
  const le::row_recursion& r = m.spec.reduction.recursion;
  CHECK(r.start == le::row_recursion_start::free);
  CHECK(r.start_slot == -1);
  CHECK(r.n_start_covariates == 2);
  CHECK(r.start_covariates == numbers{1, 1, 1, 3, 1, 5});
  REQUIRE(r.start_terms.size() == 2);
  CHECK(r.start_terms[0].level == 0);
  CHECK(r.start_terms[0].covariate == 0);
  CHECK(r.start_terms[0].slot == m.spec.n_global + 0);
  CHECK(r.start_terms[1].level == 0);
  CHECK(r.start_terms[1].covariate == 1);
  CHECK(r.start_terms[1].slot == m.spec.n_global + 1);
  check_builds(m);
}

TEST_CASE("recursion start equation: two levels sharing one covariate") {
  const auto m = lowered(declared([](auto& f) {
    f.level("mu").start(lm::free_start(lm::intercept_term() + lm::linear_term("x")));
    f.level("sigma").start(lm::free_start(lm::linear_term("x")));
  }));
  const le::row_recursion& r = m.spec.reduction.recursion;
  CHECK(r.step == 2);
  CHECK(r.start == le::row_recursion_start::free);
  CHECK(r.start_slots == codes{6, -1});
  CHECK(r.n_start_covariates == 1);
  CHECK(r.start_covariates == numbers{1, 3, 5});
  REQUIRE(r.start_terms.size() == 2);
  CHECK(r.start_terms[0].level == 0);
  CHECK(r.start_terms[0].covariate == 0);
  CHECK(r.start_terms[0].slot == 7);
  CHECK(r.start_terms[1].level == 1);
  CHECK(r.start_terms[1].covariate == 0);
  CHECK(r.start_terms[1].slot == 8);
  CHECK(m.spec.design.empty());
  check_builds(m);
}

TEST_CASE("recursion start equation: non-identified starts are refused") {
  const std::string text =
      "recursion of `mu`, start: it is read in the first rows of the series, which are 3, and there its columns depend on "
      "each other, so that the data do not tell its coefficients apart. Leave a term out, or give the starts a law, with a "
      "random effect";

  lm::data_table collinear = small_table();
  collinear.add_column("two_x", numbers{1, 3, 5, 7, 9, 11});  // 2 * x - 1
  check_refused(gaussian(with_state({.start = lm::free_start(lm::intercept_term() + lm::linear_term("x") +
                                                             lm::linear_term("two_x"))})),
                code::not_identified, text, collinear);

  lm::data_table wide = small_table();
  wide.add_column("x2", numbers{1, 4, 9, 16, 25, 36});
  check_refused(gaussian(with_state({.start = lm::free_start(lm::intercept_term() + lm::linear_term("x") +
                                                             lm::linear_term("x2") + lm::linear_term("z"))})),
                code::not_identified, text, wide);
}

TEST_CASE("recursion start equation: a held slope is kept in held and not refused") {
  const auto alone = lowered(gaussian(with_state({.start = lm::free_start(lm::linear_term("x").hold("x", 0.5))})));
  CHECK(alone.spec.reduction.recursion.start_slot == -1);
  REQUIRE(alone.spec.reduction.recursion.start_terms.size() == 1);
  CHECK(alone.held == std::vector<lm::held_coordinate>{{4, 0.5}});
  check_builds(alone);

  // holding a collinear slope removes it from the identification check
  lm::data_table collinear = small_table();
  collinear.add_column("two_x", numbers{1, 3, 5, 7, 9, 11});
  const auto beside = lowered(
      gaussian(with_state({.start = lm::free_start(lm::intercept_term() + lm::linear_term("x") +
                                                   lm::linear_term("two_x").hold("two_x", 0.5))})),
      collinear);
  CHECK(beside.held == std::vector<lm::held_coordinate>{{6, 0.5}});
  check_builds(beside);
}
