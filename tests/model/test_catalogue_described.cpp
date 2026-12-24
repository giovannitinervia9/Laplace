// The parameters of a described law (laplace::model::described_parameters) against tables written by hand: each
// property alone, the laws of the models with censoring, atoms, regimes and latent classes, combinations, and every
// refusal.
#include "catalogue_common.hpp"
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <limits>
#include <string>
#include <vector>

using namespace catalogue_test;
using code = lm::model_error_code;
using role = lm::described_parameter_role;

namespace {

// one line per parameter: the role with its numbers, then the text of the parameter
std::string table_text(const lm::distrib_description& law) {
  std::string text;
  for (const lm::described_parameter& p : lm::described_parameters(law)) {
    switch (p.role) {
      case role::law: text += "law"; break;
      case role::atom_mass: text += "mass"; break;
      case role::component_weight: text += "weight"; break;
      case role::transition: text += "transition"; break;
      case role::initial_state: text += "initial"; break;
    }
    if (p.component) text += " " + std::to_string(p.component);
    if (p.to) text += " to " + std::to_string(p.to);
    text += " | " + parameter_text(p) + "\n";
  }
  return text;
}

const std::string gaussian1_text =
    "law | mu: -inf to inf, identity; mean\n"
    "law | sigma: 0 to inf, log; standard deviation\n";

}  // namespace

TEST_CASE("described law: a law without properties has the parameters of the catalogue") {
  CHECK(table_text(lm::named_distrib("gaussian1")) == gaussian1_text);
  for (const std::string& name : lm::distrib_catalogue().names()) {
    const auto& entry = lm::distrib_catalogue().entry(name);
    if (entry.vector) continue;
    const auto table = lm::described_parameters(lm::named_distrib(name));
    REQUIRE(table.size() == entry.parameters.size());
    for (std::size_t j = 0; j < table.size(); ++j)
      CHECK(table[j] == lm::described_parameter{entry.parameters[j]});
  }
}

TEST_CASE("described law: held parameters leave the table") {
  // the first, one in the middle, all of them; a setting that holds nothing changes nothing
  CHECK(table_text(lm::named_distrib("student_t1").hold("nu", 5.0)) ==
        "law | mu: -inf to inf, identity; location, the median\n"
        "law | sigma: 0 to inf, log; scale, not the standard deviation\n");
  CHECK(table_text(lm::named_distrib("student_t1").hold("nu", 5.0).hold("mu", 0.0)) ==
        "law | sigma: 0 to inf, log; scale, not the standard deviation\n");
  CHECK(lm::described_parameters(lm::named_distrib("gaussian1").hold("mu", 0.0).hold("sigma", 1.0)).empty());
  CHECK(table_text(lm::named_distrib("gaussian1").hyper("sigma", lm::estimate_value())) == gaussian1_text);
  CHECK(table_text(lm::named_distrib("gaussian1").hyper("sigma", lm::candidate_values({1.0, 2.0}))) == gaussian1_text);
}

TEST_CASE("described law: a truncation and a transformation change no parameter") {
  CHECK(table_text(lm::named_distrib("gaussian1").truncated({.from = 0.0})) == gaussian1_text);
  CHECK(table_text(lm::named_distrib("gaussian1").transformed(lm::log_map())) == gaussian1_text);
  // interval-censored times (design 4.6): the censoring is said on the response
  CHECK(table_text(lm::named_distrib("weibull")) ==
        "law | m: 0 to inf, log; mean\n"
        "law | sigma: 0 to inf, log; shape, the exponent of the cumulative hazard\n");
}

TEST_CASE("described law: points of mass") {
  // zero inflation (design 4.7)
  CHECK(table_text(lm::named_distrib("negbin2").inflated_at(0)) ==
        "law | mu: 0 to inf, log; mean\n"
        "law | theta: 0 to inf, log; dispersion: the variance is mu + mu^2 / theta\n"
        "mass | mass_at_0: 0 to 1, logit; probability added to that of the law at 0\n");
  CHECK(table_text(lm::named_distrib("exponential").adjusted_at(-0.0)) ==
        "law | mu: 0 to inf, log; mean\n"
        "mass | mass_at_0: 0 to 1, logit; probability of the value 0\n");
  // several share their sum with the law, in the order given; the name has the shortest digits of the point
  CHECK(table_text(lm::named_distrib("beta").adjusted_at(1).adjusted_at(0.1)) ==
        "law | mu: 0 to 1, logit; mean\n"
        "law | phi: 0 to inf, log; precision\n"
        "mass | mass_at_1: 0 to 1, alr; probability of the value 1\n"
        "mass | mass_at_0.1: 0 to 1, alr; probability of the value 0.1\n");
  // a mass is held as any other parameter
  CHECK(table_text(lm::named_distrib("poisson").inflated_at(0).hold("mass_at_0", 0.2)) ==
        "law | mu: 0 to inf, log; mean\n");
}

TEST_CASE("described law: components") {
  // latent classes (design 4.10); the same table for components drawn row by row
  const std::string three =
      "law 1 | mu: 0 to inf, log; mean\n"
      "law 2 | mu: 0 to inf, log; mean\n"
      "law 3 | mu: 0 to inf, log; mean\n"
      "weight 1 | component_weight: 0 to 1, alr; probability of component 1\n"
      "weight 2 | component_weight: 0 to 1, alr; probability of component 2\n";
  CHECK(table_text(lm::named_distrib("poisson").latent_classes(3, {.by = "id"})) == three);
  CHECK(table_text(lm::named_distrib("poisson").mixture(3)) == three);
}

TEST_CASE("described law: states of a chain") {
  // regimes (design 4.9)
  const std::string two =
      "law 1 | mu: -inf to inf, identity; mean\n"
      "law 1 | sigma: 0 to inf, log; standard deviation\n"
      "law 2 | mu: -inf to inf, identity; mean\n"
      "law 2 | sigma: 0 to inf, log; standard deviation\n"
      "transition 1 to 2 | transition: 0 to 1, alr; probability of a move from state 1 to state 2\n"
      "transition 2 to 1 | transition: 0 to 1, alr; probability of a move from state 2 to state 1\n";
  CHECK(table_text(lm::named_distrib("gaussian1").hidden_states(2, {.order = "t"})) == two);
  CHECK(table_text(lm::named_distrib("gaussian1").hidden_states(2, {.order = "t", .initial = lm::free_initial()})) ==
        two + "initial 1 | initial_state: 0 to 1, alr; probability of state 1 at the first row\n");
  CHECK(table_text(lm::named_distrib("poisson").hidden_states(3, {.order = "t"})) ==
        "law 1 | mu: 0 to inf, log; mean\n"
        "law 2 | mu: 0 to inf, log; mean\n"
        "law 3 | mu: 0 to inf, log; mean\n"
        "transition 1 to 2 | transition: 0 to 1, alr; probability of a move from state 1 to state 2\n"
        "transition 1 to 3 | transition: 0 to 1, alr; probability of a move from state 1 to state 3\n"
        "transition 2 to 1 | transition: 0 to 1, alr; probability of a move from state 2 to state 1\n"
        "transition 2 to 3 | transition: 0 to 1, alr; probability of a move from state 2 to state 3\n"
        "transition 3 to 1 | transition: 0 to 1, alr; probability of a move from state 3 to state 1\n"
        "transition 3 to 2 | transition: 0 to 1, alr; probability of a move from state 3 to state 2\n");
}

TEST_CASE("described law: the properties together, in any order") {
  // each component has its own mass at zero; the held parameter leaves every component
  const std::string expected =
      "law 1 | mu: 0 to inf, log; mean\n"
      "mass 1 | mass_at_0: 0 to 1, logit; probability added to that of the law at 0\n"
      "law 2 | mu: 0 to inf, log; mean\n"
      "mass 2 | mass_at_0: 0 to 1, logit; probability added to that of the law at 0\n"
      "weight 1 | component_weight: 0 to 1, alr; probability of component 1\n";
  CHECK(table_text(lm::named_distrib("negbin2")
                       .hold("theta", 2.0).truncated({.to = 50}).inflated_at(0).mixture(2)) == expected);
  CHECK(table_text(lm::named_distrib("negbin2")
                       .mixture(2).inflated_at(0).truncated({.to = 50}).hold("theta", 2.0)) == expected);
}

TEST_CASE("described law: refusals") {
  check_refused(code::unknown_name, "",
                "the catalogue has no law `poison`; its laws are `poisson`, `chisq`, `pig`, `copula`, "
                "`logistic`, `vonmises`, `beta`, `cauchy`, `enet`, `gamma1` and 30 more",
                [] { lm::described_parameters(lm::named_distrib("poison")); });
  const auto error = check_refused(
      code::unknown_name, "", "`student_t1` has no parameter `df`; its parameters are `mu`, `nu`, `sigma`",
      [] { lm::described_parameters(lm::named_distrib("student_t1").hold("nu", 5.0).hold("df", 5.0)); });
  CHECK(error.place().parameter == "df");
  check_refused(code::unknown_name, "",
                "`poisson` has no parameter `mass_at_1`; its parameters are `mass_at_0`, `mu`",
                [] { lm::described_parameters(lm::named_distrib("poisson").inflated_at(0).hold("mass_at_1", 0.5)); });
  check_refused(code::contradictory_statement, "", "`poisson`: the point of mass 0 is given twice",
                [] { lm::described_parameters(lm::named_distrib("poisson").inflated_at(0).adjusted_at(-0.0)); });
  check_refused(code::invalid_number, "", "`gamma1`: a point of mass must be finite, not inf", [] {
    lm::described_parameters(lm::named_distrib("gamma1").adjusted_at(std::numeric_limits<double>::infinity()));
  });
}
