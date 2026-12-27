// Candidate values with a law with components: the first one is searched from the automatic
// starts, the next one from the estimates of the one before, and each reaches the fit with that value held.
#include "selection_common.hpp"

using namespace selection_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

lm::data_table mixture_data() {
  et::rng r(57);
  numbers count, columns;
  constexpr int n = 300;
  for (int i = 0; i < n; ++i) {
    const double z = 2.0 * r.unif() - 1.0, w = 2.0 * r.unif() - 1.0;
    columns.push_back(z), columns.push_back(w);
    const bool first = r.unif() < 0.4;
    count.push_back(poisson(r, first ? std::exp(0.3 + 0.4 * z) : std::exp(2.0 - 0.5 * w)));
  }
  lm::data_table t;
  t.add_column("count", std::move(count));
  t.add_matrix("Z", std::move(columns), n, 2, lm::matrix_order::row_major);
  return t;
}

// two components, each with its own coefficients and all of them with one standard deviation
lm::model_description mixture(lm::hyper_setting sigma) {
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").mixture(2));
  m.parameter("mu").per_component() =
      lm::intercept_term() + lm::penalized_term("Z", lm::ridge_law({.sigma = sigma.shared("s")}));
  return m;
}

lm::fit_options tight() {
  lm::fit_options o;
  o.inner_tolerance = o.outer_tolerance = 1e-10;
  return o;
}

}  // namespace

TEST_CASE("selection: candidates with a mixture") {
  const lm::data_table data = mixture_data();
  lm::fit_options o = tight();
  o.selection = lm::marginal_criterion_rule();
  const lm::fitted_model f = lm::fit(mixture(lm::candidate_values({0.05, 0.5})), data, o);
  // the marginal criterion is compared, so the plan keeps the weight on it, as the fit does
  CHECK(f.plan().route == lm::fit_route::marginal_criterion);
  CHECK(std::ranges::count(f.plan().terms, lm::coordinate_role::on_criterion, &lm::planned_term::role) == 1);
  const lm::result_table& t = f.selection_table();
  REQUIRE(t.row_count() == 2);
  const numbers& criterion = t.numbers("marginal_criterion");
  const std::size_t best = chosen_row(f);
  CHECK(criterion[best] == *std::ranges::min_element(criterion));
  for (std::size_t i = 0; i < 2; ++i) {
    CAPTURE(i);
    CHECK(t.text("state")[i] == "converged");
    const double sigma = t.numbers("s")[i];
    CHECK(sigma == (i == 0 ? 0.05 : 0.5));  // the strongest first
    lm::fit_options marginal = tight();  // with every value held a law with components is fitted by maximum likelihood
    marginal.method = lm::fit_method::marginal_laplace;
    const lm::fitted_model alone = lm::fit(mixture(lm::hold_value(sigma)), data, marginal);
    check_close("criterion of a candidate", criterion[i], alone.criterion().value, 1e-12);
    if (i != best) continue;
    check_close("criterion of the fit chosen", f.criterion().value, criterion[i], 1e-9);
    const lm::result_table &a = f.coefficient_table(), &b = alone.coefficient_table();
    REQUIRE(a.row_count() == b.row_count());
    CHECK(a.text("equation") == b.text("equation"));
    for (std::size_t j = 0; j < a.row_count(); ++j)
      check_close("coefficient", a.numbers("estimate")[j], b.numbers("estimate")[j], 1e-6);
  }
}
