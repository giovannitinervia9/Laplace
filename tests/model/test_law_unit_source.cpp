// The sources of the units of compiled laws that the library writes, against those that cmake/law_units.cmake wrote.
#include "refusal_common.hpp"

#include <laplace/model/law_plugin.hpp>

#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>

namespace lm = laplace::model;

namespace {

// The code without comments and empty lines, and without the passes of a recursion, which CMake puts in files of their own.
std::string code_lines(std::istream& text) {
  std::string all;
  for (std::string line; std::getline(text, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    bool left_out = line.empty();
    for (const char* start : {"//", "LAPLACE_RECURSION_", "using laplace_unit_law", "#include <laplace/engine/detail/recursion_"})
      left_out = left_out || line.starts_with(start);
    if (!left_out) all += line + "\n";
  }
  return all;
}

}  // namespace

TEST_CASE("law unit source: the text is that of a build") {
  std::ifstream names(LAPLACE_TEST_LAW_UNITS "/names.txt");
  int count = 0;
  for (std::string unit; std::getline(names, unit);) {
    if (!unit.empty() && unit.back() == '\r') unit.pop_back();
    CAPTURE(unit);
    std::ifstream written(LAPLACE_TEST_LAW_UNITS "/" + unit + ".cpp");
    REQUIRE(written.good());
    std::istringstream own(lm::law_unit_source(unit));
    CHECK(code_lines(own) == code_lines(written));
    ++count;
  }
  CHECK(count > 200);
}

TEST_CASE("law unit source: what is refused") {
  using code = lm::model_error_code;
  for (const std::string unit :
       {"", "poisson", "-plain", "poisson-", "poisson-Plain", "poisson-response", "poisson-transformed", "gaussian1-inflated", "gaussian1-inflated2", "poisson-inflated1", "poisson-adjusted7",
        "vonmises-windowed", "vonmises-truncated", "vonmises-transformed", "poisson-mixture", "poisson-mixture0",
        "poisson-mixture1", "poisson-mixture7", "poisson-mixture22", "poisson-regime5", "poisson-plain2", "poisson-plain-plain",
        "mvgaussian-plain", "mvgaussian-scaled2", "multinomial-smooth", "enet-plain", "gaussian_copula-ar1",
        "gaussian_copula-inverse-gaussian1", "gaussian_copula-graph", "mvgaussian-scaledinversegraph",
        "student_copula-ar1-poisson", "censored_student_copula-ar1-beta", "censored_gaussian_copula-ar1", "censored_poisson-plain", "gaussian_copula-ar1-binomial", "gaussian_copula-ar1-betabinom",
        "student_copula-ar1-gamma1_adjusted", "gaussian_copula-ar1-gamma1_inflated", "gaussian_copula-ar1-gamma1_adjusted7",
        "gaussian_copula-ar1-poisson_inflated1", "gaussian_copula-ar1-_adjusted", "gaussian_copula-ar1-binomial_adjusted",
        "poisson-plain\"); }"})
    check_refused(code::unknown_name, "",
                  "there is no unit `" + unit + "`. A unit is named <law>-<kind>, for example `poisson-latent2`",
                  [&] { lm::law_unit_source(unit); });
  const lm::model_error error = check_refused(
      code::not_applicable, "",
      "a library of compiled laws does not add the fit of random break-points for a law. The unit `poisson-breakpoint` goes in "
      "LAPLACE_LAW_UNITS when Laplace itself is built",
      [] { lm::law_unit_source("poisson-breakpoint"); });
  CHECK(error.place().unit == "poisson-breakpoint");
}
