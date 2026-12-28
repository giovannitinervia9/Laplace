// fit() with coefficients that are one number: against the same model with a block of coefficients, or with the columns
// added by hand.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;

namespace {

// y moves with the group and with x in the mean and in the standard deviation
struct shared_data {
  numbers x, other, male, both, contrast;
  std::vector<int> sex, group;
  lm::data_table table;
  shared_data() {
    et::rng r(61);
    numbers y;
    for (int i = 0; i < 150; ++i) {
      x.push_back(2.0 * r.unif() - 1.0), other.push_back(r.unif());
      sex.push_back(i % 2), group.push_back(i / 2 % 3);
      male.push_back(sex.back());
      both.push_back(x.back() + other.back());
      contrast.push_back(group.back() == 2 ? -2.0 : 1.0);
      y.push_back(1.0 + 0.4 * male.back() + 0.5 * both.back() + std::exp(-0.7 + 0.4 * male.back()) * r.norm());
    }
    table.add_column("y", std::move(y));
    table.add_column("x", x);
    table.add_column("other", other);
    table.add_column("male", male);
    table.add_column("both", both);
    table.add_column("contrast", contrast);
    table.add_factor("sex", sex, {"F", "M"});
    table.add_factor("group", group, {"a", "b", "c"});
  }
};

lm::model_description gaussian(lm::term_sum mu, lm::term_sum sigma) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  m.parameter("sigma") = std::move(sigma);
  return m;
}

const lm::term_sum one{lm::intercept_term()};

}  // namespace

TEST_CASE("fit: a level of a factor shared by two equations is a coefficient of a block that both read") {
  const shared_data d;
  const auto sex = [] { return lm::linear_term("sex").share("sex[M]", "male"); };
  const lm::fitted_model f = lm::fit(gaussian(one + lm::linear_term("x") + sex(), one + sex()), d.table);

  lm::model_description twin;
  auto beta = twin.coefficients("beta", {.size = 1});
  beta.law(lm::flat_law());
  twin.response("y", lm::named_distrib("gaussian1"));
  twin.parameter("mu") = one + lm::linear_term("x") + lm::column("male") * beta[1];
  twin.parameter("sigma") = one + lm::column("male") * beta[1];
  const lm::fitted_model g = lm::fit(twin, d.table);

  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-11);
  REQUIRE(f.coefficient_table().row_count() == 4);
  const std::size_t row = row_of(g.coefficient_table(), {{"term", "beta"}});
  for (const std::string column : {"estimate", "standard_error"}) {
    check_close(column, coefficient(f, "mu", "sex[M]", column), g.coefficient_table().numbers(column)[row], 1e-7);
    check_close(column, coefficient(f, "mu", "x", column), coefficient(g, "mu", "x", column), 1e-7);
    check_close(column, coefficient(f, "sigma", "intercept", column), coefficient(g, "sigma", "intercept", column), 1e-7);
  }

  // the factor keeps its table in the equation that has no row for the coefficient
  lm::data_table levels;
  levels.add_factor("sex", std::vector<int>{0, 1}, {"F", "M"});
  const std::string term = f.data().lowered.terms.back().term;
  const lm::result_table curve = f.term_table("sigma", term, levels);
  CHECK(curve.numbers("estimate")[0] == 0.0);
  CHECK(curve.numbers("estimate")[1] == coefficient(f, "mu", "sex[M]"));
  check_close("standard error of the level", curve.numbers("standard_error")[1],
              coefficient(f, "mu", "sex[M]", "standard_error"), 1e-12);
}

TEST_CASE("fit: shared coefficients of one equation multiply the sum of their columns") {
  const shared_data d;
  const auto fitted = [&](const lm::term_sum& terms) { return lm::fit(gaussian(one + terms, one), d.table); };
  {
    const auto f = fitted(lm::linear_term({"x", "other"}).share("x", "b").share("other", "b"));
    const auto g = fitted(lm::linear_term("both"));
    REQUIRE(f.coefficient_table().row_count() == 3);
    check_close("criterion", f.criterion().value, g.criterion().value, 1e-11);
    check_close("estimate", coefficient(f, "mu", "x"), coefficient(g, "mu", "both"), 1e-9);
  }
  {  // two of the entries of a row are of one coefficient
    const auto f = fitted(lm::linear_term("group", {.coding = lm::factor_coding::sum}).share("group[a]", "g").share("group[b]", "g"));
    const auto g = fitted(lm::linear_term("contrast"));
    check_close("criterion", f.criterion().value, g.criterion().value, 1e-11);
    check_close("estimate", coefficient(f, "mu", "group[a]"), coefficient(g, "mu", "contrast"), 1e-9);
  }
}

TEST_CASE("fit: a shared constant, held and free") {
  const shared_data d;
  const auto constant = [] { return lm::intercept_term().share("intercept", "a"); };
  const auto m = gaussian(constant() + lm::linear_term("x"), constant() + lm::linear_term("male"));
  const auto low = lm::lower_plain_model(m, d.table, lm::validate(m, d.table));
  REQUIRE(low.coordinates.size() == 3);
  REQUIRE(low.terms.size() == 4);
  CHECK(low.terms[0].coordinates == std::vector<int>{0});
  CHECK(low.terms[2].coordinates == std::vector<int>{0});
  CHECK(low.terms[2].count == 0);
  CHECK(low.coordinates[0].parameters == std::vector<int>{0, 1});

  const auto held = [] { return lm::intercept_term().share("intercept", "a").hold("intercept", 0.2); };
  const auto f = lm::fit(gaussian(held() + lm::linear_term("x"), held() + lm::linear_term("male")), d.table);
  const auto by_hand = [] { return lm::intercept_term().hold(0.2); };
  const auto g = lm::fit(gaussian(by_hand() + lm::linear_term("x"), by_hand() + lm::linear_term("male")), d.table);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-12);
  check_close("estimate", coefficient(f, "sigma", "male"), coefficient(g, "sigma", "male"), 1e-9);
}

TEST_CASE("fit: a curve beside a shared constant on the criterion has no conditional error, and says why") {
  const shared_data d;
  const auto constant = [] { return lm::intercept_term().share("intercept", "a").role(lm::on_criterion); };
  {
    auto m = gaussian(constant() + lm::linear_term("male"), constant());
    const auto v = m.value("v", lm::smooth_term("x", {.dimension = 6}));
    m.parameter("mu") = constant() + lm::linear_term("male") + v;
    m.parameter("sigma") = constant() + v;
    const lm::result_table t = lm::fit(m, d.table).term_table("v", "smooth(x)", d.table, lm::covariance_kind::conditional);
    CHECK(std::isnan(t.numbers("standard_error")[0]));
    CHECK(t.text("no_error_because")[0].find("share a part") != std::string::npos);
  }
  {  // the first equation determines the constant, and the curve keeps its own
    const auto f = lm::fit(gaussian(constant() + lm::linear_term("male"), constant() + lm::smooth_term("x", {.dimension = 6})), d.table);
    CHECK(f.term_table("sigma", "smooth(x)", d.table, lm::covariance_kind::conditional).numbers("standard_error")[0] > 0.0);
  }
}

TEST_CASE("fit: a constant on the criterion is found beside a curve in the weights, and in a value that a parameter reads") {
  shared_data d;
  et::rng r(62);
  numbers count;  // near 2 or near 20, by a curve of x
  for (const double x : d.x) count.push_back(std::round((r.unif() < 1.0 / (1.0 + std::exp(-2.0 * std::sin(3.0 * x))) ? 2.0 : 20.0) + r.norm()));
  for (double& c : count) c = std::fmax(c, 0.0);
  d.table.add_column("count", count);
  const auto because = [&](const lm::model_description& m, const std::string& equation) {
    const lm::fitted_model f = lm::fit(m, d.table);
    return f.term_table(equation, "smooth(x)", d.table, lm::covariance_kind::conditional).text("no_error_because")[0];
  };
  const auto constant = [] { return lm::intercept_term().role(lm::on_criterion); };
  const auto curve = [] { return lm::smooth_term("x", {.dimension = 6}); };
  const auto mixture = [&](lm::term_sum weight, lm::term_sum v) {
    lm::model_description m;
    m.response("count", lm::named_distrib("poisson").mixture(2));
    m.parameter("mu").per_component() = lm::intercept_term();
    m.component_weight() = std::move(weight) + m.value("v", std::move(v));
    return m;
  };
  CHECK(because(mixture(constant(), curve().role(lm::integrated)), "v").find("share a part") != std::string::npos);
  const auto integrated = mixture(lm::intercept_term().role(lm::integrated), curve().role(lm::integrated));
  CHECK(because(integrated, "v").empty());
  {  // the straight line of the curve on the criterion too, as by default: the curve has mean zero over the rows, shares
     // nothing with the constant, and its error has the uncertainty of the line
    const auto by_default = mixture(constant(), curve());
    CHECK(because(by_default, "v").empty());
    const auto errors = [&](const lm::model_description& m, lm::covariance_kind kind) {
      return lm::fit(m, d.table).term_table("v", "smooth(x)", d.table, kind).numbers("standard_error");
    };
    const auto rms = [](const numbers& e) {
      double sum = 0.0;
      for (const double one : e) sum += one * one;
      return std::sqrt(sum / static_cast<double>(e.size()));
    };
    const auto whole = lm::covariance_kind::with_criterion_uncertainty;
    const numbers known = errors(by_default, lm::covariance_kind::conditional);
    CHECK(known == errors(by_default, whole));
    check_close("error of the curve", rms(known), rms(errors(integrated, whole)), 0.01);  // 0.0045
  }
  {  // the curve in the equation, the constant in the value
    auto m = gaussian(one, one);
    const auto level = m.value("level", constant());
    m.parameter("mu") = level + curve();
    CHECK(because(m, "mu").find("share a part") != std::string::npos);
    m.parameter("mu") = lm::intercept_term() + curve();
    m.parameter("sigma") = level;  // the constant of another equation
    CHECK(because(m, "mu").empty());
  }
}
