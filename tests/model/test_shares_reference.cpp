// The reference category of laws of shares, its lowering for the engine, and a factor as the response.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <laplace/model/distrib_catalogue.hpp>

#include <string>
#include <vector>

using namespace new_rows_test;

namespace {

labels names_of(const lm::distrib_description& law, const labels& coordinates = {}) {
  labels names;
  for (const lm::described_parameter& p : lm::described_parameters(law, coordinates)) names.push_back(p.name);
  return names;
}

labels parameter_names(const lm::lowered_model& l) {
  labels names;
  for (const lm::lowered_parameter& p : l.parameters) names.push_back(p.name);
  return names;
}

void check_described_refused(const lm::distrib_description& law, const labels& coordinates, code expected,
                             const std::string& text) {
  try {
    (void)lm::described_parameters(law, coordinates);
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace

TEST_CASE("shares: the others are compared to the reference") {
  const labels modes{"car", "bus", "train"};
  CHECK(names_of(lm::multinomial_distrib(), modes) == labels{"mu[car]", "mu[bus]"});
  CHECK(names_of(lm::multinomial_distrib({.reference = "train"}), modes) == labels{"mu[car]", "mu[bus]"});
  CHECK(names_of(lm::multinomial_distrib({.reference = "car"}), modes) == labels{"mu[bus]", "mu[train]"});
  CHECK(names_of(lm::multinomial_distrib({.reference = "bus"}), modes) == labels{"mu[car]", "mu[train]"});
  CHECK(names_of(lm::dirichlet_distrib({.reference = "a"}), {"a", "b"}) == labels{"mu[b]", "phi"});
}

TEST_CASE("shares: a reference that is not one is refused") {
  check_described_refused(lm::multinomial_distrib({.reference = "tram"}), {"car", "bus", "train"}, code::unknown_name,
                          "`multinomial` has no coordinate `tram`; its coordinates are `train`, `car`, `bus`");
  lm::distrib_description g = lm::named_distrib("gaussian1");
  g.reference = "a";
  check_described_refused(g, {}, code::not_applicable, "`gaussian1` has no shares, so it takes no reference");
}

TEST_CASE("shares: the engine gets the reference last") {
  lm::data_table t = validate_test::with_column("others", {5, 2, 5, 3, 2, 1});
  t.add_column("none", numbers{1, 1, 0, 2, 3, 0});
  t.add_column("trials", numbers{6, 6, 6, 7, 10, 5});
  const auto m = with_law(lm::column_response({"count", "others", "none"}).field("size", "trials"),
                          lm::multinomial_distrib({.reference = "count"}));
  const auto l = lowered(m, t);
  CHECK(l.spec.y == numbers{5, 1, 0, 2, 1, 3, 5, 0, 1, 3, 2, 2, 2, 3, 5, 1, 0, 4});
  CHECK(l.response_coordinates == labels{"count", "others", "none"});
  CHECK(parameter_names(l) == labels{"mu[others]", "mu[none]"});
  CHECK(l.spec.response_dimension == 3);

  const auto reordered = with_law(lm::column_response({"others", "none", "count"}).field("size", "trials"),
                                  lm::multinomial_distrib());
  check_same_spec(l.spec, lowered(reordered, t).spec);
}

TEST_CASE("shares: a factor is one choice for each row") {
  const auto l = lowered(with_law("g", lm::multinomial_distrib()));
  CHECK(l.spec.y == numbers{1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1});
  CHECK(parameter_names(l) == labels{"mu[a]", "mu[b]"});
  CHECK(l.response_coordinates == labels{"a", "b", "c"});

  const auto la = lowered(with_law("g", lm::multinomial_distrib({.reference = "a"})));
  CHECK(la.spec.y == numbers{0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0});
  CHECK(parameter_names(la) == labels{"mu[b]", "mu[c]"});

  auto d = with_law("g", lm::multinomial_distrib());
  d.parameter("mu[a]") = lm::intercept_term() + lm::linear_term("x");
  const auto fit = lowered(d);
  lm::data_table only_x;
  only_x.add_column("x", numbers{2.0, 5.0});
  CHECK(lm::lower_new_rows(d, fit, only_x, all_of(only_x)).coordinates == fit.coordinates);
}

TEST_CASE("shares: what a factor response refuses") {
  validate_test::check_error(
      with_law(lm::column_response("g").field("size", "size"), lm::multinomial_distrib()),
      code::contradictory_statement,
      "response: the response is a factor, one choice for each row, so its `size` is 1 and takes no column. Leave `size` out");

  lm::data_table t;
  t.add_factor("f", codes{0, 0, 1, 1, 0, 1}, labels{"a", "b", "never"});
  validate_test::check_error(
      with_law("f", lm::multinomial_distrib()), t, code::not_identified,
      "response: no row has the category `never`. Leave it out: its probability would be estimated at zero");

  // the same rule for columns of counts
  t.add_column("one", numbers{1, 2, 0, 1, 0, 3});
  t.add_column("never", numbers{0, 0, 0, 0, 0, 0});
  t.add_column("two", numbers{0, 1, 3, 1, 1, 0});
  t.add_column("trials", numbers{1, 3, 3, 2, 1, 3});
  validate_test::check_error(
      with_law(lm::column_response({"one", "never", "two"}).field("size", "trials"), lm::multinomial_distrib()), t,
      code::not_identified,
      "response: no row has the category `never`. Leave it out: its probability would be estimated at zero");
}
