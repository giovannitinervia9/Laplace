// A copula entered by this unit (laplace/model/register_copula.hpp) against its list, with the margins of the description in
// another order than those of the type; its degrees of freedom held by an offset; what the form does not serve.
#include "catalogue_form_common.hpp"
#include "refusal_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/register_copula.hpp>
#include <laplace/model/validate.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>

namespace {
using namespace catalogue_form_test;
using correlation = laplace::pdmat::unstructured_corr_pdmat;
using copula =
    ld::elliptical_copula_distrib<ld::mvstudent_t1_distrib<correlation>, ld::gaussian1_distrib, ld::gamma1_distrib>;

[[maybe_unused]] const bool entered = lm::enter_copula_form<copula, le::distrib_list>({"gaussian1", "gamma1"});

lm::distrib_description described(lm::coupling_description coupling) {
  return lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("gaussian1")}, std::move(coupling));
}
lm::distrib_description student() { return described(lm::student_coupling(lm::unstructured_correlation())); }

copula instance() { return copula(correlation(2), {1, 0}); }

// log mu_1 = b0 + b1 x + u_g, mu_2 = b3; phi, sigma, the correlation and nu constant, nu = 4 in the simulation. With
// `nu` given it is held at that value, by an offset, and the last coefficient is not there.
small_model pair_model(std::optional<double> nu = {}) {
  constexpr int n = 200, G = 10;
  engine_test::rng r(83);
  const copula law = instance();
  std::vector<double> x(n), one(n, 1.0), u(G), w(static_cast<std::size_t>(law.rng_scratch_size()));
  for (double& v : u) v = 0.4 * r.norm();
  le::row_model_spec s;
  s.response_dimension = 2, s.y.resize(2 * n), s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5, s.group[i] = i % G;
    const double par[6] = {std::exp(0.6 + 0.5 * x[i] + u[i % G]), 0.4, 0.3, 0.9, 0.6, 4.0};
    law.rng(par, 83, static_cast<std::uint64_t>(i), &s.y[2 * i], w.data());
  }
  s.n_predictors = 6, s.n_global = nu ? 6 : 7, s.n_groups = G, s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  for (int p = 1; p < (nu ? 5 : 6); ++p) s.design.push_back(le::design_column(p, one, 1 + p));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  for (const int p : {0, 1, 3}) s.nodes.push_back(engine_test::link_node(p));
  s.param_value = {6, 7, 2, 8, 4, 5};
  std::vector<double> x0 = {0.6, 0.5, std::log(0.4), 0.3, std::log(0.9), 0.6};
  if (nu) {
    s.offset.resize(6);
    s.offset[5].assign(n, *nu);
  } else {
    s.nodes.push_back(engine_test::link_node(5));
    s.param_value.back() = 9;
    x0.push_back(std::log(4.0));
  }
  return with_group_prior(std::move(s), x0);
}

// the entries with these names
outcome only(const outcome& o, std::initializer_list<const char*> names) {
  outcome part;
  part.refusal = o.refusal;
  for (const entry& e : o.entries)
    for (const char* name : names)
      if (e.name == name) part.entries.push_back(e);
  REQUIRE((!o.refusal.empty() || part.entries.size() == names.size()));
  return part;
}
}  // namespace

TEST_CASE("compiled forms: a Student t copula entered by a unit") {
  const small_model a = pair_model();
  const law_case list = list_case(instance(), a), catalogue = catalogue_case(student(), {}, a);
  compare_form<le::distrib_list<copula>>(list, catalogue);
  check_equal("copula, start", start<le::distrib_list<copula>>(list), start<le::law_table>(catalogue));
}

TEST_CASE("compiled forms: a Student t copula with its degrees of freedom held") {
  lm::compiled_form_choice choice;
  const law_case held = catalogue_case(student().hold("nu", 5.0), {}, pair_model(5.0), &choice);
  CHECK(choice.held_by_offset == std::vector<std::string>{"nu"});
  CHECK(choice.cost == "one linear predictor for each held parameter");
  // the same model with a coefficient for the logarithm of nu, kept at log 5
  small_model a = pair_model();
  a.x0.back() = std::log(5.0);
  law_case reference = list_case(instance(), a);
  reference.fixed = {6};
  using list = le::distrib_list<copula>;
  const auto none = [](auto&) {};
  CHECK(largest_difference("held nu, criterion", only(criterion<list>(reference, none), {"value", "gradient", "Hessian"}),
                           only(criterion<le::law_table>(held, none), {"value", "gradient", "Hessian"})) <= rounding);
  CHECK(largest_difference("held nu, fit", only(marginal_fit<list>(reference, none), {"outer point", "criterion"}),
                           only(marginal_fit<le::law_table>(held, none), {"outer point", "criterion"})) <= rounding);

  auto margin = student();
  margin.margins[0].hold("phi", 0.4);
  CHECK(lm::find_compiled_form(margin).held_by_offset == std::vector<std::string>{"margin 1: phi"});
}

TEST_CASE("compiled forms: what a compiled copula does not serve") {
  using code = lm::model_error_code;
  const auto refused = [](const lm::distrib_description& law, const std::string& text, const std::string& unit) {
    check_refused(code::not_compiled, "",
                  "`copula` in the form `" + text +
                      "` is not compiled; its compiled forms are `student(unstructured_correlation) of gaussian1, "
                      "gamma1`",
                  [&] { lm::find_compiled_form(law); });
    try {
      lm::find_compiled_form(law);
    } catch (const lm::model_error& e) {
      CHECK(e.place().unit == unit);
    }
  };
  refused(described(lm::gaussian_coupling(lm::unstructured_correlation())),
          "gaussian(unstructured_correlation) of gamma1, gaussian1", "gaussian_copula-unstructured-gamma1-gaussian1");
  refused(described(lm::student_coupling(lm::ar1_correlation())), "student(ar1_correlation) of gamma1, gaussian1",
          "student_copula-ar1-gamma1-gaussian1");
  auto other = student();
  other.margins[1] = lm::named_distrib("weibull");
  refused(other, "student(unstructured_correlation) of gamma1, weibull", "student_copula-unstructured-gamma1-weibull");
  other.margins[1] = lm::named_distrib("gaussian1").truncated({.above = 0.0});
  refused(other, "student(unstructured_correlation) of gamma1, gaussian1 (truncated)", "");
  // two margins of one law need no other form
  other.margins[1] = lm::named_distrib("gamma1");
  CHECK(lm::find_compiled_form(other).form.form.margins == std::vector<std::string>{"gaussian1", "gamma1"});
  CHECK_THROWS_AS((lm::enter_copula_form<copula, le::distrib_list>({"gaussian1"})), lm::model_error);
}

TEST_CASE("compiled forms: a copula with missing components, from the description") {
  small_model a = pair_model();
  for (int i = 0; i < 200; ++i) {
    if (i % 5 == 1) a.spec.y[static_cast<std::size_t>(2 * i)] = std::nan("");
    if (i % 5 == 2) a.spec.y[static_cast<std::size_t>(2 * i + 1)] = std::nan("");
  }
  std::vector<double> first(201), second(201);
  for (int i = 0; i < 200; ++i) {
    first[static_cast<std::size_t>(i)] = a.spec.y[static_cast<std::size_t>(2 * i)];
    second[static_cast<std::size_t>(i)] = a.spec.y[static_cast<std::size_t>(2 * i + 1)];
  }
  first[200] = std::nan("");
  second[200] = std::nan("");
  std::vector<double> x = a.spec.design[1].value;
  x.push_back(0.0);
  std::vector<int> g = a.spec.group;
  g.push_back(0);
  std::vector<std::string> labels;
  for (int k = 0; k < 10; ++k) labels.push_back(std::to_string(k));
  lm::data_table t;
  t.add_column("first", std::move(first));
  t.add_column("second", std::move(second));
  t.add_column("x", std::move(x));
  t.add_factor("g", std::move(g), std::move(labels));

  lm::model_description m;
  m.response({"first", "second"}, student());
  m.parameter("first.mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  const std::vector<std::int64_t> rows = lm::validate(m, t, lm::missing_rule::keep_observed);
  REQUIRE(rows.size() == 200);
  for (int i = 0; i < 200; ++i) CHECK(rows[static_cast<std::size_t>(i)] == i);
  const lm::lowered_model low = lm::lower_plain_model(m, t, rows);
  small_model b = a;
  b.spec = low.spec;
  using list = le::distrib_list<copula>;
  const auto none = [](auto&) {};
  check_equal("missing components, criterion", criterion<list>(list_case(instance(), a), none),
              criterion<le::law_table>(catalogue_case(student(), {}, b), none));
  const std::vector<std::string> remarks = lm::check(m, t, {.missing = lm::missing_rule::keep_observed}).remarks;
  CHECK(std::ranges::find(remarks, "1 row has no observed component and is dropped.") != remarks.end());
}
