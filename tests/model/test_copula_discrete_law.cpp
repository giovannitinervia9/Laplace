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

TEST_CASE("margins with points of mass: parameters and units") {
  const lm::distrib_description cost = named_distrib("gamma1").adjusted_at(0);
  const lm::distrib_description law =
      copula_distrib({named_distrib("gaussian1"), cost, named_distrib("gaussian1").adjusted_at(0).adjusted_at(1.5),
                      named_distrib("poisson").inflated_at(0), cost},
                     lm::unstructured_correlation());
  const std::vector<lm::described_parameter> params = lm::described_parameters(law, {"a", "b", "c", "d", "e"});
  std::vector<std::string> names;
  for (const auto& p : params) names.push_back(p.name);
  names.resize(14);
  CHECK(names == std::vector<std::string>{"a.mu", "a.sigma", "b.mu", "b.phi", "b.mass_at_0", "c.mu", "c.sigma", "c.mass_at_0",
                                          "c.mass_at_1.5", "d.mu", "d.mass_at_0", "e.mu", "e.phi", "e.mass_at_0"});
  CHECK(params[4].default_link.name == "logit");
  CHECK(params[8].default_link.name == "alr");

  laplace::engine::law_capabilities c{};
  c.rows = c.vector_response = true;
  CHECK(lm::described_form(law).margins ==
        std::vector<std::string>{"gaussian1", "gamma1 (adjusted)", "gaussian1 (adjusted, adjusted)", "poisson (inflated)"});
  CHECK(lm::law_unit_name("copula", lm::described_form(law), c) ==
        "gaussian_copula-unstructured-gaussian1-gamma1_adjusted-gaussian1_adjusted2-poisson_inflated");
  CHECK(lm::law_unit_name("copula", lm::described_form(copula_distrib(
                                        {named_distrib("poisson").inflated_at(0).adjusted_at(1), named_distrib("gaussian1")},
                                        lm::unstructured_correlation())), c) == "");
}

TEST_CASE("margins with points of mass: the values and their count in a row") {
  lm::data_table t = small_table();
  for (const char* name : {"c1", "c2", "c3", "c4"}) t.add_column(name, numbers{0.5, 0, 1.25, 0, 2, 0});
  t.add_column("low", numbers{-1, 0, 1.25, 0, 2, 0});
  const auto model = [](std::vector<std::string> columns, const lm::distrib_description& first) {
    std::vector<lm::distrib_description> margins{first};
    for (std::size_t k = 1; k < columns.size(); ++k) margins.push_back(named_distrib("gamma1").adjusted_at(0));
    return with_law(std::move(columns), copula_distrib(std::move(margins), lm::unstructured_correlation()));
  };
  const lm::distrib_description plain = named_distrib("gaussian1"), cost = named_distrib("gamma1").adjusted_at(0);
  check_valid(model({"y", "c1", "c2", "c3"}, plain), t);
  const auto place = check_error(model({"c4", "c1", "c2", "c3"}, cost), t, code::capacity_exceeded,
                                 "response: 4 responses are discrete, censored or at a point of mass, `c4`, `c1`, `c2` and `c3`, "
                                 "at row 2 (3 such rows), and `copula` takes at most 3 in a row. Leave out one of these columns");
  CHECK(place.row == 2);
  check_error(model({"y", "low"}, plain), t, code::outside_support,
              "response: column `low` is -1 at row 1, and the values of `gamma1` are numbers above 0");
  check_error(with_law({"y", "c1"}, copula_distrib({plain, named_distrib("gamma1")}, lm::unstructured_correlation())), t,
              code::outside_support,
              "response: column `c1` is 0 at row 2 (3 such rows), and the values of `gamma1` are numbers above 0");
  // a point outside the support of the law
  check_valid(with_law({"y", "low"}, copula_distrib({plain, named_distrib("gamma1").adjusted_at(-1).adjusted_at(0)},
                                                    lm::unstructured_correlation())), t);
}
