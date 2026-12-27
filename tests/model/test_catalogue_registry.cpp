// The catalogue of laws (laplace/model/distrib_catalogue.hpp): its whole content against a text written by hand, the
// default links by domain, and every refusal. Nothing here names a law's type or the unit that enters the laws, so the
// first case also shows that linking Laplace::catalogue is enough.
#include "catalogue_common.hpp"
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_TEST_MODEL_DIR
#error "LAPLACE_TEST_MODEL_DIR must point to tests/data/model"
#endif

using namespace catalogue_test;
using code = lm::model_error_code;

namespace {

std::string catalogue_text() {
  std::string text;
  for (const std::string& name : lm::distrib_catalogue().names()) {
    const lm::distrib_catalogue_entry& e = lm::distrib_catalogue().entry(name);
    text += e.name + (e.kind == lm::distrib_value_kind::discrete ? ": discrete" : ": continuous");
    text += ", values " + number(e.support_lower) + " to " +
            (e.support_upper_field.empty() ? number(e.support_upper) : e.support_upper_field);
    if (e.has_start_value) text += ", start";
    if (e.has_expected_info) text += ", expected information";
    if (e.value_continuous_order)
      text += ", continuous order " + std::to_string(*e.value_continuous_order) + " in the value";
    text += "\n";
    std::string location, repeated;
    for (const auto& field : e.data_fields) text += "  data " + field.name + ": " + field.meaning + "\n";
    for (const auto& p : e.parameters) {
      text += "  " + parameter_text(p) + "\n";
      if (p.location) location += " " + p.name;
      if (p.extent != lm::parameter_extent::one)
        repeated += " " + p.name + (p.extent == lm::parameter_extent::per_label ? " but the last" : "");
    }
    text += "  location:" + (location.empty() ? " none" : location) + "\n";
    if (e.vector) text += "  vector; one per coordinate:" + (repeated.empty() ? " none" : repeated) + "\n";
    if (e.takes_structure) text += "  takes a structure\n";
    if (e.matrix_is_precision) text += "  its matrix is a precision\n";
    if (e.takes_missing_components) text += "  takes missing components\n";
    if (e.takes_margins) text += "  takes margins\n";
  }
  return text;
}

lm::distrib_catalogue_entry entry_named(std::string name) {
  lm::distrib_catalogue_entry e;
  e.name = std::move(name);
  return e;
}

}  // namespace

TEST_CASE("law catalogue: the whole content is the frozen one") {
  std::ifstream file(std::string(LAPLACE_TEST_MODEL_DIR) + "/distrib_catalogue.txt");
  REQUIRE(file.is_open());
  std::istringstream text(catalogue_text());
  std::string expected, found;
  int line = 0;
  while (true) {
    ++line;
    const bool more_expected = static_cast<bool>(std::getline(file, expected));
    const bool more_found = static_cast<bool>(std::getline(text, found));
    CAPTURE(line);
    REQUIRE(more_expected == more_found);
    if (!more_expected) break;
    CHECK(found == expected);
  }
  CHECK(line > 100);
}

TEST_CASE("law catalogue: the default link follows from the domain") {
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(lm::default_link_map(-inf, inf) == lm::identity_map());
  CHECK(lm::default_link_map(-inf, inf, true) == lm::identity_map());
  CHECK(lm::default_link_map(-3.0, 3.0, true) == lm::identity_map());
  CHECK(lm::default_link_map(0.0, inf) == lm::log_map());
  CHECK(lm::default_link_map(2.0, inf) == lm::lower_bounded_map(2.0));
  CHECK(lm::default_link_map(-inf, 0.0) == lm::upper_bounded_map(0.0));
  CHECK(lm::default_link_map(0.0, 1.0) == lm::logit_map());
  CHECK(lm::default_link_map(-1.0, 1.0) == lm::bounded_map(-1.0, 1.0));
  CHECK(lm::default_link_map(0.0, 2.0) == lm::bounded_map(0.0, 2.0));
  check_refused(code::invalid_number, "", "default_link_map: the domain needs lower < upper",
                [] { lm::default_link_map(1.0, 1.0); });
  check_refused(code::invalid_number, "", "default_link_map: the domain needs lower < upper",
                [&] { lm::default_link_map(std::numeric_limits<double>::quiet_NaN(), inf); });
}

TEST_CASE("law catalogue: refusals of a name") {
  check_refused(code::unknown_name, "",
                "the catalogue has no law `gama1`; its laws are `gamma1`, `gamma2`, `beta`, `gumbel`, `mcp`, `scad`, "
                "`cauchy`, `chisq`, `enet`, `gaussian1` and 35 more",
                [] { lm::distrib_catalogue().entry("gama1"); });
  CHECK(lm::distrib_catalogue().contains("gamma1"));
  CHECK_FALSE(lm::distrib_catalogue().contains("Gamma1"));

  // a registry of its own, so that the catalogue of the program stays as it is
  lm::distrib_registry registry;
  check_refused(code::unknown_name, "",
                "the catalogue has no law `b`; it is empty. Link the program with the CMake target laplace_catalogue",
                [&] { registry.entry("b"); });
  registry.add(entry_named("b"));
  registry.add(entry_named("a"));
  CHECK(registry.names() == std::vector<std::string>{"a", "b"});
  check_refused(code::duplicate_name, "", "the catalogue already has a law `b`",
                [&] { registry.add(entry_named("b")); });
  check_refused(code::empty_name, "", "a law needs a name: the name given is empty",
                [&] { registry.add(entry_named("")); });
  CHECK(registry.names() == std::vector<std::string>{"a", "b"});
}
