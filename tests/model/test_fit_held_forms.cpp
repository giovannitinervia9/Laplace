// fit() with a parameter held in a law with constant bounds or transformed, beside a score-driven recursion, a smooth of a
// value and a Box-Cox response, against the same value as an offset.
#include "held_common.hpp"

using namespace held_test;

namespace {

constexpr std::size_t n_rows = 120;

// z = 0.4 + 0.5 x + an effect of 8 groups + noise of standard deviation 0.5
struct held_data {
  numbers z, x, time;
  lm::data_table table;
  held_data() {
    et::rng r(81);
    numbers effect, positive, above, curved;
    std::vector<int> group;
    labels names;
    for (int k = 0; k < 8; ++k) effect.push_back(0.6 * r.norm()), names.push_back("g" + std::to_string(k));
    for (std::size_t i = 0; i < n_rows; ++i) {
      x.push_back(2.0 * r.unif() - 1.0), group.push_back(static_cast<int>(i % 8)), time.push_back(static_cast<double>(i));
      z.push_back(0.4 + 0.5 * x.back() + effect[i % 8] + 0.5 * r.norm());
      positive.push_back(std::exp(z.back()));
      above.push_back(std::fabs(z.back()));
      curved.push_back(std::sin(4.0 * x.back()) + 0.3 * r.norm());
    }
    table.add_column("z", z);
    table.add_column("y", std::move(positive));
    table.add_column("above", std::move(above));
    table.add_column("curved", std::move(curved));
    table.add_column("x", x);
    table.add_column("time", time);
    table.add_factor("group", std::move(group), names);
  }
};

const std::vector<held_parameter> sigma{{"sigma", 0.5, std::log(0.5)}};

lm::model_description with_mean(const lm::response_description& response, const lm::term_sum& mean) {
  lm::model_description m;
  m.response(response, lm::named_distrib("gaussian1"));
  m.parameter("mu") = mean;
  return m;
}

lm::term_sum mixed_mean() { return lm::intercept_term() + lm::linear_term("x") + lm::random_term("group"); }

}  // namespace

TEST_CASE("fit: a law with constant bounds and a parameter held") {
  const held_data d;
  const auto law = lm::named_distrib("gaussian1").truncated({.above = 0.0});
  CHECK(lm::find_compiled_form(law).form.form.truncated);
  const held_fits f = compare_held("truncated, sigma", with_mean("above", mixed_mean()), law, d.table, sigma, n_rows);
  check_answers("truncated, sigma", f, d.table, sigma, n_rows);
}

TEST_CASE("fit: a transformed law with a parameter held") {
  const held_data d;
  const auto law = lm::named_distrib("gaussian1").transformed(lm::exp_map());
  const held_fits f = compare_held("transformed, sigma", with_mean("y", mixed_mean()), law, d.table, sigma, n_rows);
  check_answers("transformed, sigma", f, d.table, sigma, n_rows);
}

TEST_CASE("fit: a score-driven recursion beside a held parameter") {
  const held_data d;
  const held_fits f = compare_held("recursion, sigma", with_mean("z", lm::intercept_term() + lm::score_driven_term({.order = "time"})),
                                   lm::named_distrib("gaussian1"), d.table, sigma, n_rows,
                                   {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  check_same_numbers("recursion, sigma, residuals", f.held.residual_table(), f.offset.residual_table());
}

TEST_CASE("fit: a smooth of a value beside a held parameter") {
  const held_data d;
  lm::model_description m;
  // the argument of the curve has no coefficient, because its scale and that of the curve are not both identified
  const auto eta = m.value("eta", lm::offset_term("x"));
  m.response("curved", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::smooth_of_term(eta, {.dimension = 7, .range = lm::value_range{-1.0, 1.0}});
  compare_held("smooth of a value, sigma", m, lm::named_distrib("gaussian1"), d.table, {{"sigma", 0.3, std::log(0.3)}}, n_rows);
}

TEST_CASE("fit: a Box-Cox response beside a held parameter") {
  const held_data d;
  lm::model_description m = with_mean(lm::box_cox_response("y"), mixed_mean());
  m.parameter("exponent") = lm::intercept_term().role(lm::on_criterion);
  compare_held("Box-Cox, sigma", m, lm::named_distrib("gaussian1"), d.table, sigma, n_rows);
}
