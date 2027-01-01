// The forms that LAPLACE_LAW_UNITS compiled, and find_compiled_form(): what it takes and every refusal with its text. The
// texts that list the compiled laws are those of the default units, and of the copula of test_catalogue_forms_copula.cpp.
#include "refusal_common.hpp"

#include <laplace/engine/law_operations.hpp>
#include <laplace/model/break_point_laws.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_TEST_LAW_UNITS
#error "LAPLACE_TEST_LAW_UNITS must hold the names of the units, separated by commas"
#endif

namespace {
namespace lm = laplace::model;
using code = lm::model_error_code;

std::vector<std::string> expected_units() {
  std::vector<std::string> units;
  std::stringstream text(LAPLACE_TEST_LAW_UNITS);
  for (std::string unit; std::getline(text, unit, ',');) units.push_back(unit);
  std::ranges::sort(units);
  return units;
}

std::string served_by(const lm::distrib_description& law, const lm::compiled_form_request& request = {}) {
  const lm::compiled_form_choice c = lm::find_compiled_form(law, request);
  return lm::law_unit_name(law.name, c.form.form, c.form.capabilities);
}

lm::distrib_description law(const char* name) { return lm::named_distrib(name); }
}  // namespace

TEST_CASE("compiled forms: the catalogue holds the forms of LAPLACE_LAW_UNITS") {
  std::vector<std::string> units;
  for (const std::string& name : lm::distrib_catalogue().names())
    for (const lm::distrib_compiled_form& f : lm::distrib_catalogue().entry(name).forms) {
      if (name == "lookup_law" || name == "copula") continue;  // entered by the case below and by test_catalogue_forms_copula.cpp
      units.push_back(lm::law_unit_name(name, f.form, f.capabilities));
      REQUIRE(f.operations != nullptr);
      CHECK(f.operations->capabilities(0) == f.capabilities);
      CHECK(f.write_instance);
      CHECK(f.devices.size() == 1);
#if !defined(KOKKOS_ENABLE_CUDA)
      CHECK(f.devices.front() == lm::compute_device::cpu);
#endif
    }
  for (const std::string& name : lm::break_point_laws()) {
    CHECK(lm::find_break_point_solver(name) != nullptr);
    units.push_back(name + "-breakpoint");
  }
  std::ranges::sort(units);
  CHECK(units == expected_units());
}

#if defined(LAPLACE_TEST_DEFAULT_LAW_UNITS) || defined(LAPLACE_TEST_LAW_UNITS_OF_TESTS)
TEST_CASE("compiled forms: the form that serves a law") {
  CHECK(served_by(law("gaussian1")) == "gaussian1-plain");
  CHECK(served_by(law("gaussian1"), {.capabilities = {.rows = true, .smooth_of_value = true}}) == "gaussian1-smooth");
  CHECK(served_by(law("gaussian1"), {.capabilities = {.rows = true, .third_cumulant = true}}) == "gaussian1-plain");
  CHECK(served_by(law("gaussian1"), {.windowed = true}) == "gaussian1-windowed");
  CHECK(served_by(law("gaussian1").truncated({.above = 0.0})) == "gaussian1-windowed");
  CHECK(served_by(law("poisson").mixture(2)) == "poisson-mixture2");
  CHECK(served_by(law("poisson").latent_classes(2, {.by = "g"})) == "poisson-latent2");
  CHECK(served_by(law("poisson").hidden_states(2, {.order = "t"})) == "poisson-regime2");
  CHECK(served_by(law("poisson").inflated_at(0)) == "poisson-inflated");
  CHECK(served_by(lm::mvgaussian_distrib()) == "mvgaussian-scaled");

  const auto windowed = lm::find_compiled_form(law("gaussian1").truncated({.above = 0.0}), {.windowed = true});
  CHECK(windowed.window == lm::constant_window{.after = 0.0});
  CHECK(windowed.cost.empty());
  CHECK(!lm::find_compiled_form(law("gaussian1")).window);
}

TEST_CASE("compiled forms: a form that is not compiled") {
#ifdef LAPLACE_TEST_DEFAULT_LAW_UNITS
  check_refused(code::not_compiled, "",
                "`weibull` has no compiled form in this program; the laws that have one are `bernoulli`, `copula`, "
                "`negbin2`, `poisson`, `binomial`, `gamma1`, `gaussian1`, `mvgaussian`, `student_t1`",
                [&] { lm::find_compiled_form(law("weibull")); });
  check_refused(code::not_compiled, "",
                "`negbin2` in the form `plain` is not compiled for a score-driven recursion; it is compiled for plain "
                "rows, a third cumulant; the laws compiled in that form for a score-driven recursion are `poisson`",
                [&] { lm::find_compiled_form(law("negbin2"), {.capabilities = {.rows = true, .score_recursion = true}}); });
#else
  check_refused(code::not_compiled, "",
                "`weibull` has no compiled form in this program; the laws that have one are `bernoulli`, `copula`, "
                "`negbin2`, `poisson`, `binomial`, `gamma1`, `mvstudent`, `gaussian1`, `mvgaussian`, `mvpowerexp` and 4 more",
                [&] { lm::find_compiled_form(law("weibull")); });
  check_refused(code::not_compiled, "",
                "`negbin2` in the form `plain` is not compiled for a score-driven recursion; it is compiled for plain "
                "rows, a third cumulant; the laws compiled in that form for a score-driven recursion are `gaussian1`, "
                "`poisson`",
                [&] { lm::find_compiled_form(law("negbin2"), {.capabilities = {.rows = true, .score_recursion = true}}); });
#endif
  check_refused(code::not_compiled, "",
                "`gamma1` in the form `inflated, adjusted` is not compiled; its compiled forms are `adjusted`, `plain`",
                [&] { lm::find_compiled_form(law("gamma1").inflated_at(2.0).adjusted_at(0)); });
#ifdef LAPLACE_TEST_DEFAULT_LAW_UNITS
  check_refused(code::not_compiled, "",
                "`poisson` in the form `3 components` is not compiled; its compiled forms are `2 components`, `plain`, "
                "`windowed`, `inflated`",
                [&] { lm::find_compiled_form(law("poisson").latent_classes(3, {.by = "g"})); });
  check_refused(code::not_compiled, "",
                "`mvgaussian` in the form `unstructured` is not compiled; its compiled forms are "
                "`scaled(unstructured_correlation)`",
                [&] { lm::find_compiled_form(lm::mvgaussian_distrib(lm::unstructured_structure())); });
#else
  check_refused(code::not_compiled, "",
                "`poisson` in the form `3 components` is not compiled for 3 latent classes per group; it is compiled "
                "for plain rows, a hidden chain of 3 states, a third cumulant",
                [&] { lm::find_compiled_form(law("poisson").latent_classes(3, {.by = "g"})); });
  check_refused(code::not_compiled, "",
                "`mvstudent` in the form `unstructured` is not compiled; its compiled forms are `scaled_identity`, "
                "`scaled(unstructured_correlation)`; the laws compiled in that form for plain rows are `mvgaussian`, "
                "`mvgaussian2`",
                [&] { lm::find_compiled_form(lm::mvstudent_distrib(lm::unstructured_structure())); });
#endif

  // the unit to compile is data of the error, and empty where there is none
  const auto unit = [](const lm::distrib_description& d, const lm::compiled_form_request& request = {}) {
    try {
      lm::find_compiled_form(d, request);
    } catch (const lm::model_error& e) {
      return e.place().unit;
    }
    return std::string("nothing was refused");
  };
  CHECK(unit(law("weibull")) == "weibull-plain");
  CHECK(unit(law("negbin2"), {.capabilities = {.rows = true, .score_recursion = true}}) == "negbin2-recursion");
  CHECK(unit(law("gamma1").inflated_at(2.0).adjusted_at(0)).empty());
  CHECK(unit(law("gamma1").adjusted_at(0).adjusted_at(10)) == "gamma1-adjusted2");
  CHECK(unit(law("poisson").inflated_at(0).inflated_at(1).inflated_at(2)) == "poisson-inflated3");
  CHECK(unit(law("poisson").latent_classes(3, {.by = "g"})) == "poisson-latent3");
  CHECK(unit(lm::mvstudent_distrib(lm::unstructured_structure())) == "mvstudent-unstructured");
}
#endif

TEST_CASE("compiled forms: what no test has compared is refused") {
  lm::distrib_catalogue_entry e = lm::distrib_catalogue().entry("poisson");
  lm::distrib_compiled_form f;
  f.capabilities = {.rows = true};
  f.law_parameters = {"mu"};
  f.form.windowed = true;
  e.name = "lookup_law", e.forms = {f};
  lm::distrib_catalogue().add(e);
  check_refused(code::unsupported_combination, "",
                "`lookup_law` in the form `plain` is not compiled, and its form `windowed` in its place: not verified in "
                "this version",
                [&] { lm::find_compiled_form(law("lookup_law")); });
#if defined(LAPLACE_TEST_DEFAULT_LAW_UNITS) || defined(LAPLACE_TEST_LAW_UNITS_OF_TESTS)
  const std::string remedy =
      ": not verified in this version. Give the parameter an equation, or hold it in a model of plain rows";
  check_refused(code::unsupported_combination, "",
                "`poisson`: the parameter `mu` held in the form `2 components` for plain rows" + remedy,
                [&] { lm::find_compiled_form(law("poisson").hold("mu", 2.0).mixture(2)); });
  check_refused(code::unsupported_combination, "",
                "`gaussian1`: the parameter `sigma` held in the form `plain` for a smooth of a value" + remedy,
                [&] { lm::find_compiled_form(law("gaussian1").hold("sigma", 2.0), {.capabilities = {.rows = true, .smooth_of_value = true}}); });
#endif
}
