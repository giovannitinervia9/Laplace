// Discrete margins in a Gaussian copula: parameter tables, unit names, validation without data, and values outside the law.
#include "validate_common.hpp"

#include <laplace/engine/law_operations.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <string>
#include <vector>

using namespace validate_test;
using lm::copula_distrib;
using lm::named_distrib;

TEST_CASE("discrete margins: parameters and units") {
  const lm::distrib_description law =
      copula_distrib({named_distrib("gaussian1"), named_distrib("poisson"), named_distrib("bernoulli"),
                      named_distrib("negbin2"), named_distrib("poisson")},
                     lm::unstructured_correlation());
  const std::vector<lm::described_parameter> params = lm::described_parameters(law, {"a", "b", "c", "d", "e"});
  const std::string negbin_second = lm::distrib_catalogue().entry("negbin2").parameters[1].name;
  REQUIRE(params.size() == 17);
  CHECK(params[0].name == "a.mu");
  CHECK(params[1].name == "a.sigma");
  CHECK(params[2].name == "b.mu");
  CHECK(params[3].name == "c.mu");
  CHECK(params[4].name == "d.mu");
  CHECK(params[5].name == "d." + negbin_second);
  CHECK(params[6].name == "e.mu");
  for (std::size_t i = 7; i < params.size(); ++i) CHECK(params[i].name.starts_with("correlation"));

  laplace::engine::law_capabilities c{};
  c.rows = c.vector_response = true;
  CHECK(lm::law_unit_name("copula", lm::described_form(law), c) ==
        "gaussian_copula-unstructured-gaussian1-poisson-bernoulli-negbin2");

  for (const char* discrete : {"bernoulli", "geometric", "negbin1", "negbin2", "pig", "poisson"}) {
    CAPTURE(std::string(discrete));
    const lm::model_description m =
        with_law({"y", "count"}, copula_distrib({named_distrib("gaussian1"), named_distrib(discrete)},
                                                lm::unstructured_correlation()));
    CHECK_NOTHROW(lm::validate(m));
  }
}

TEST_CASE("discrete margins: values outside the law") {
  const lm::model_description m = with_law(
      {"y", "x"}, copula_distrib({named_distrib("gaussian1"), named_distrib("bernoulli")}, lm::unstructured_correlation()));
  check_error(m, code::outside_support,
              "response: column `x` is 2 at row 2 (5 such rows), and the values of `bernoulli` are integers from 0 and "
              "up to 1");
}
