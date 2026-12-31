// Forms in the catalogue of laws without any kernel (laplace/model/compiled_forms.hpp): their names, the window of
// constant bounds, distrib_registry::add_form() and the refusal of a program that compiles no form.
#include "refusal_common.hpp"

#include <laplace/model/distrib_catalogue.hpp>

#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace {
namespace lm = laplace::model;
using code = lm::model_error_code;
constexpr double inf = std::numeric_limits<double>::infinity();

lm::distrib_compiled_form form_of_two(bool smooth) {
  lm::distrib_compiled_form f;
  f.capabilities = {.rows = true, .smooth_of_value = smooth};
  f.law_parameters = {"mu", "sigma"};
  return f;
}

lm::distrib_catalogue_entry entry_of_two() {
  lm::distrib_catalogue_entry e;
  e.name = "two";
  e.parameters = {{"mu", -inf, inf, false, lm::identity_map(), ""}, {"sigma", 0.0, inf, false, lm::log_map(), ""}};
  return e;
}
}  // namespace

TEST_CASE("compiled forms: the name of a form and of its unit") {
  const auto text = [](const lm::distrib_description& law, bool windowed = false) {
    return lm::form_text(lm::described_form(law, windowed));
  };
  const auto poisson = [] { return lm::named_distrib("poisson"); };
  CHECK(text(poisson()) == "plain");
  CHECK(text(poisson().hold("mu", 2.0)) == "plain");
  CHECK(text(poisson(), true) == "windowed");
  CHECK(text(poisson().truncated({.above = 0.0})) == "truncated");
  CHECK(text(poisson().truncated({.above = 0.0}), true) == "windowed");
  CHECK(text(poisson().truncated({.above = 0.0}).adjusted_at(0)) == "truncated, adjusted");
  CHECK(text(poisson().truncated({.above = 0.0}).adjusted_at(0), true) == "truncated, adjusted, windowed");
  CHECK(text(poisson().inflated_at(0).mixture(3)) == "inflated, 3 components");
  CHECK(text(lm::named_distrib("gamma1").transformed(lm::log_map())) == "transformed");
  CHECK(text(lm::mvgaussian_distrib()) == "scaled(unstructured_correlation)");
  CHECK(text(lm::mvgaussian_distrib(lm::factor_structure(2))) == "factor");
  const auto gamma = lm::named_distrib("gamma1");
  CHECK(text(lm::copula_distrib({gamma, lm::named_distrib("weibull"), gamma}, lm::ar1_correlation())) ==
        "gaussian(ar1_correlation) of gamma1, weibull");
  CHECK(text(lm::copula_distrib({gamma, lm::named_distrib("gamma1").truncated({.above = 1.0})},
                                lm::student_coupling(lm::unstructured_correlation()))) ==
        "student(unstructured_correlation) of gamma1, gamma1 (truncated)");

  const auto unit = [](const lm::distrib_form& form, const laplace::engine::law_capabilities& c) {
    return lm::law_unit_name("a", form, c);
  };
  CHECK(unit({}, {.rows = true}) == "a-plain");
  CHECK(unit({}, {.rows = true, .smooth_of_value = true}) == "a-smooth");
  CHECK(unit({.transformed = true}, {.rows = true}) == "a-transformed");
  CHECK(unit({.transformed = true}, {.rows = true, .smooth_of_value = true}) == "");
  CHECK(unit({.transformed = true, .truncated = true}, {.rows = true}) == "");
  CHECK(unit({.components = 2}, {.rows = true, .hidden_states = 2}) == "a-regime2");
  CHECK(unit({.components = 2}, {.rows = true, .smooth_of_value = true}) == "");
  CHECK(unit({.atoms = {lm::atom_kind::inflated}, .windowed = true}, {.rows = true}) == "");
  CHECK(unit({.structure = "unstructured"}, {.rows = true, .vector_response = true}) == "a-unstructured");
  const laplace::engine::law_capabilities vector{.rows = true, .vector_response = true};
  CHECK(unit({.structure = "student(compound_symmetry_correlation)", .margins = {"b1", "c"}}, vector) ==
        "student_a-compound_symmetry-b1-c");
  CHECK(unit({.structure = "gaussian(ar1_correlation)", .margins = {"b1", "c (truncated)"}}, vector) == "");
  CHECK(unit({.structure = "student(graph_correlation)", .margins = {"b1", "c"}}, vector) == "student_a-graph-b1-c");
  CHECK(unit({.structure = "gaussian(correlation_inverse(graph_correlation))", .margins = {"b1", "c"}}, vector) ==
        "gaussian_a-inversegraph-b1-c");
  CHECK(unit({.structure = "gaussian(correlation_inverse(ar1_correlation))", .margins = {"b1", "c"}}, vector) == "");
  const std::string scaled_inverse = "scaled(correlation_inverse(graph_correlation))";
  CHECK(lm::law_unit_name("a2", {.structure = scaled_inverse}, vector) == "a2-scaledinversegraph");
  CHECK(lm::law_unit_name("a", {.structure = scaled_inverse}, vector) == "");
}

TEST_CASE("compiled forms: the window of constant bounds") {
  CHECK(lm::truncation_window({}) == lm::constant_window{-inf, inf});
  CHECK(lm::truncation_window({.above = 0.0, .to = 4.0}) == lm::constant_window{0.0, 4.0});
  CHECK(lm::truncation_window({.from = 1.0, .below = 7.0}) ==
        lm::constant_window{std::nextafter(1.0, 0.0), std::nextafter(7.0, 0.0)});
}

TEST_CASE("compiled forms: a form is entered before or after its law") {
  lm::distrib_registry r;
  r.add_form("two", form_of_two(true));  // the law comes later
  r.add(entry_of_two());
  REQUIRE(r.entry("two").forms.size() == 1);
  r.add_form("two", form_of_two(false));
  REQUIRE(r.entry("two").forms.size() == 2);
  CHECK(!r.entry("two").forms[0].capabilities.smooth_of_value);  // the one that does least comes first
  check_refused(code::duplicate_name, "",
                "`two` has already the form `plain` compiled for plain rows, a smooth of a value",
                [&] { r.add_form("two", form_of_two(true)); });
  lm::distrib_compiled_form other = form_of_two(false);
  other.form.truncated = true;
  other.law_parameters = {"mu"};
  check_refused(code::contradictory_statement, "",
                "the form `truncated` given for `two` wraps a law with other parameters",
                [&] { r.add_form("two", other); });
}

TEST_CASE("compiled forms: a program without compiled laws") {
  check_refused(code::not_compiled, "",
                "no law has a compiled form in this program",
                [&] { lm::find_compiled_form(lm::named_distrib("poisson")); });
}
