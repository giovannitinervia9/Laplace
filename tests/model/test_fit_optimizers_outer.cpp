// fit() with the optimizers of the options on the marginal criterion: every one ends where Newton does, by the exact second
// derivative, and the budget and the tolerance of its settings are those of the search.
#include "optimizer_fit_common.hpp"
#include "save_common.hpp"

using namespace optimizer_fit_test;

TEST_CASE("fit, optimizers: each one on the criterion ends where Newton does") {
  const grouped_counts d;
  const lm::fitted_model newton = lm::fit(d.model(), d.table);
  REQUIRE(newton.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model named = lm::fit(d.model(), d.table, {.outer_optimizer = lo::newton_settings{}});
  CHECK(named.criterion().value == newton.criterion().value);
  for (const lo::smooth_optimizer_choice& choice : other_optimizers()) {
    const std::string name(lo::optimizer_name(choice));
    const lm::fitted_model f = lm::fit(d.model(), d.table, {.outer_optimizer = choice});
    check_same_end("outer " + name, f, newton);
    CHECK(f.certificate().criterion_search->decrement <= 1e-6);
    CHECK(f.certificate().criterion_search->tolerance == 1e-6);
    CHECK(!f.certificate().first_coefficient_search);
    REQUIRE(f.plan().options.outer_optimizer);
    CHECK(lo::optimizer_name(*f.plan().options.outer_optimizer) == name);
  }
}

TEST_CASE("fit, optimizers: each one before Newton in the fits over the coefficients") {
  const grouped_counts d;
  const lm::fitted_model newton = lm::fit(d.model(), d.table);
  for (const lo::smooth_optimizer_choice& choice : other_optimizers()) {
    if (std::holds_alternative<lo::nelder_mead_settings>(choice) || std::holds_alternative<lo::compass_settings>(choice)) continue;
    const std::string name(lo::optimizer_name(choice));
    const lm::fitted_model f = lm::fit(d.model(), d.table, {.inner_optimizer = as_inner(choice)});
    check_same_end("inner " + name, f, newton);
    REQUIRE(f.certificate().first_coefficient_search);
    CHECK(f.certificate().first_coefficient_search->iterations > 0);
    CHECK((f.certificate().first_coefficient_search->status == "converged") == (count_of(f, "inner_optimizer_did_not_converge") == 0));
    CHECK(f.certificate().coefficient_search.status == "converged");
  }
}

TEST_CASE("fit, optimizers: a search over the coefficients that ends too early is finished by Newton") {
  const grouped_counts d;
  const lm::fitted_model newton = lm::fit(d.model(), d.table);
  const lm::fitted_model f = lm::fit(d.model(), d.table, {.inner_optimizer = lo::lbfgs_settings{.max_iterations = 2}});
  check_same_end("inner lbfgs, 2 iterations", f, newton);
  CHECK(count_of(f, "inner_optimizer_did_not_converge") > 0);
  CHECK(f.certificate().first_coefficient_search->status == "not_converged");
}

TEST_CASE("fit, optimizers: brent where the criterion has one number") {
  const grouped_counts d;
  const lm::fitted_model newton = lm::fit(d.model(false), d.table);
  check_same_end("outer brent", lm::fit(d.model(false), d.table, {.outer_optimizer = lo::brent_settings{}}), newton);
}

TEST_CASE("fit, optimizers: the tolerance and the iterations of the settings") {
  const grouped_counts d;
  const lm::fitted_model tight =
      lm::fit(d.model(), d.table, {.outer_optimizer = lo::bfgs_settings{.tolerance = 1e-9}, .inner_tolerance = 1e-12});
  CHECK(tight.certificate().state == lm::certificate_state::converged);
  CHECK(tight.certificate().criterion_search->tolerance == 1e-9);
  CHECK(tight.certificate().criterion_search->decrement <= 1e-9);
  const lm::fitted_model newton = lm::fit(d.model(), d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});
  check_same_end("outer bfgs, tolerance 1e-9", tight, newton, 1e-9);

  // the iterations of the search and of those that go on from its end count together
  const lm::fitted_model few = lm::fit(d.model(), d.table, {.outer_optimizer = lo::bfgs_settings{.max_iterations = 2}});
  CHECK(few.certificate().state == lm::certificate_state::not_converged);
  CHECK(few.certificate().criterion_search->status == "iteration_budget");
  CHECK(few.certificate().criterion_search->iterations <= 2);
}

TEST_CASE("fit, optimizers: the curvature of the steps does not move the marginal fit") {
  const grouped_counts d;
  const lm::fitted_model usual = lm::fit(d.model(), d.table);
  for (const auto kind : {lm::curvature_kind::observed, lm::curvature_kind::expected})
    check_same_end("curvature", lm::fit(d.model(), d.table, {.inner_curvature = kind}), usual);
}

TEST_CASE("fit, optimizers: a callback stops each search, and is not called again") {
  const grouped_counts d;
  for (const lm::fit_options& o : {lm::fit_options{.outer_optimizer = lo::bfgs_settings{}},
                                   lm::fit_options{.inner_optimizer = lo::lbfgs_settings{}}}) {
    int calls = 0;
    const lm::fitted_model f = lm::fit(d.model(), d.table, o, [&](const lm::fit_progress&) {
      return ++calls == 3 ? lm::fit_request::stop : lm::fit_request::proceed;
    });
    CHECK(calls == 3);
    CHECK(f.certificate().stopped_by_request);
    CHECK(f.certificate().state == lm::certificate_state::not_converged);
  }
}

TEST_CASE("fit, optimizers: a saved fit keeps those chosen and the iterations of each") {
  const grouped_counts d;
  const lo::any_optimizer_choice inner = lo::lbfgs_settings{.memory = 7};
  const lo::smooth_optimizer_choice outer = lo::conjugate_gradient_settings{.beta = lo::conjugate_gradient_beta::dai_yuan};
  const lm::fitted_model f = lm::fit(d.model(), d.table, {.inner_optimizer = inner, .outer_optimizer = outer});
  save_test::check_saved(f);
  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(loaded.plan().options.inner_optimizer == inner);
  CHECK(loaded.plan().options.outer_optimizer == outer);
  REQUIRE(loaded.certificate().first_coefficient_search);
  CHECK(loaded.certificate().first_coefficient_search->iterations == f.certificate().first_coefficient_search->iterations);
}
