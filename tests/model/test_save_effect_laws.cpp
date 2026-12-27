// Saving fits whose coefficients have a law with a matrix: every structure that the law of a block takes.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/block_laws.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace save_test;

namespace {

std::vector<lm::structure_description> correlations() {
  return {lm::ar1_correlation(),          lm::compound_symmetry_correlation(), lm::toeplitz_correlation(),
          lm::unstructured_correlation(), lm::matrix_log_correlation(),        lm::graph_correlation({{1, 2}, {2, 3}})};
}

std::vector<lm::structure_description> structures() {
  std::vector<lm::structure_description> all = {lm::diagonal_structure(), lm::scaled_identity_structure(),
                                                lm::unstructured_structure(), lm::matrix_log_structure(),
                                                lm::factor_structure(1)};
  for (const auto& r : correlations())
    for (const auto& s : {r, lm::scaled_structure(r), lm::common_scale_structure(r), lm::correlation_inverse_structure(r)})
      all.push_back(s);
  return all;
}

std::string text(const lm::structure_description& s) {
  return s.correlation.empty() ? s.name : s.name + "(" + text(s.correlation.front()) + ")";
}

void collect_names(const lm::structure_description& s, std::set<std::string>& names) {
  names.insert(s.name);
  for (const auto& inner : s.correlation) collect_names(inner, names);
}

struct effects_data {
  lm::data_table table, new_rows;
  effects_data() {
    engine_test::rng r(131);
    std::vector<double> y, x, z;
    std::vector<int> g, time;
    std::vector<std::string> names;
    for (int k = 0; k < 24; ++k) {
      names.push_back("g" + std::to_string(k));
      const double a = 0.8 * r.norm(), b = 0.5 * a + 0.5 * r.norm(), c = 0.6 * r.norm();
      for (int m = 0; m < 8; ++m) {
        x.push_back(r.norm()), z.push_back(r.norm());
        g.push_back(k), time.push_back(k);
        y.push_back(1.0 + a + b * x.back() + c * z.back() + 0.4 * r.norm());
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("z", std::move(z));
    table.add_column("time", std::vector<double>(time.begin(), time.end()));
    table.add_factor("g", std::move(g), names);
    new_rows.add_column("x", std::vector<double>{-0.5, 0.0, 1.0});
    new_rows.add_column("z", std::vector<double>{0.3, -1.0, 0.0});
    new_rows.add_column("time", std::vector<double>{0.0, 5.0, 23.0});
    new_rows.add_factor("g", std::vector<int>{0, 5, 23}, names);
  }
};

lm::model_description with_effects(lm::random_term_options options) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x", "z"}) + lm::random_term("g", {"1", "x", "z"}, std::move(options));
  return m;
}

}  // namespace

TEST_CASE("save: the law of a block over every structure") {
  // one fit, whose block takes the law of each structure in turn: what is saved, read and checked is the lowered law
  const effects_data d;
  const lm::fitted_model fit = lm::fit(with_effects({.structure = lm::diagonal_structure(),
                                                     .hyper = {{"sd[1]", lm::hold_value(0.8)},
                                                               {"sd[x]", lm::hold_value(0.6)},
                                                               {"sd[z]", lm::hold_value(0.6)}}}),
                                       d.table);
  REQUIRE(fit.data().penalties.blocks.size() == 1);
  REQUIRE(fit.data().penalties.coordinates.empty());
  const auto check = [&](const std::string& law, const lm::structure_description& s) {
    CAPTURE(law);
    const std::string structure = text(s);
    CAPTURE(structure);
    lm::fitted_model_data data = fit.data();
    lm::penalized_block& block = data.penalties.blocks.front();
    lm::distrib_description described = lm::named_distrib(law);
    described.structure = s;
    block.table = lm::describe_block_law({{described}, block.table.coordinates});
    block.sources.assign(block.table.hyperparameters.size(), {.value = 1.0});
    const lm::block_law_entry want = block.table.laws.front();
    const lm::fitted_model changed(std::make_shared<const lm::fitted_model_data>(std::move(data)));
    const auto bytes = lm::fitted_model_to_bytes(changed);
    std::optional<lm::fitted_model> back;
    REQUIRE_NOTHROW(back.emplace(lm::fitted_model_from_bytes(bytes)));
    CHECK(back->data().penalties.blocks.front().table.laws.front() == want);
    CHECK(lm::fitted_model_to_bytes(*back) == bytes);
  };
  for (const std::string law : {"mvgaussian", "mvgaussian2"})
    for (const auto& s : structures()) check(law, s);
  for (const auto& r : correlations()) {  // these scales are only for a law whose matrix is a precision
    check("mvgaussian2", lm::scaled_structure(lm::correlation_inverse_structure(r)));
    check("mvgaussian2", lm::common_scale_structure(lm::correlation_inverse_structure(r)));
  }
}

TEST_CASE("save: the structures that the library lists all have a case") {
  std::set<std::string> covered;
  for (const auto& s : structures()) collect_names(s, covered);
  const std::vector<std::string> abc = {"a", "b", "c"};
  for (const auto& asked : {lm::structure_description{.name = "none"}, lm::scaled_structure({.name = "none"})}) {
    const lm::model_error e = fit_test::error_of([&] { (void)lm::described_parameters(lm::mvgaussian_distrib(asked), abc); });
    const std::string sentence = e.sentence();
    CAPTURE(sentence);
    CHECK(sentence.find(" more") == std::string::npos);  // the list is whole
    int listed = 0;
    for (std::size_t at = sentence.find('`'); at != std::string::npos;) {
      const std::size_t end = sentence.find('`', at + 1);
      REQUIRE(end != std::string::npos);
      const std::string name = sentence.substr(at + 1, end - at - 1);
      at = sentence.find('`', end + 1);
      if (name == "none") continue;
      CAPTURE(name);
      CHECK(covered.contains(name));
      ++listed;
    }
    CHECK(listed >= 4);
  }
}

TEST_CASE("save: random effects of three columns, over every structure that a term takes") {
  const effects_data d;
  int fitted = 0;
  for (const auto& s : structures()) {
    const std::string structure = text(s);
    CAPTURE(structure);
    const lm::model_description m = with_effects({.structure = s});
    try {
      (void)lm::validate(m, d.table);
    } catch (const lm::model_error&) {
      continue;  // not a structure of a term
    }
    const lm::fitted_model fit = lm::fit(m, d.table);
    check_saved(fit, &d.new_rows);
    ++fitted;
  }
  CHECK(fitted >= 8);
}

TEST_CASE("save: effects dependent across the levels, and a group lasso") {
  const effects_data d;
  {
    lm::model_description m;
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.across_levels(lm::ar1_correlation(), {.order = "time"});
    u.hyper("sd") = lm::hold_value(0.5);  // the fit takes this law with every hyperparameter held
    u.hyper("correlation") = lm::hold_value(0.4);
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1];
    const lm::fitted_model fit = lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood});
    REQUIRE(fit.data().penalties.blocks.front().table.laws.front().structure.name == "common_scale");
    check_saved(fit);
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() +
                        lm::penalized_term({"x", "z"}, lm::group_lasso_law({.sigma = lm::hold_value(0.05)}), {.groups = {1, 1}});
    const lm::fitted_model fit = lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood});
    REQUIRE(fit.data().penalties.blocks.front().table.laws.front().structure.name == "scaled_identity");
    check_saved(fit, &d.new_rows);
  }
}
