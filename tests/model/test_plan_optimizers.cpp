// The optimizers among the options of a fit: their text, the plan that check() makes of them, and those that it refuses.
#include "../../src/model/plan_tables.hpp"
#include "plan_common.hpp"

#include <cmath>
#include <type_traits>
#include <variant>

using namespace plan_test;
namespace lo = laplace::optimizers;

namespace {

lm::model_description plain() { return gaussian(lm::intercept_term() + lm::linear_term("x")); }
lm::model_description lasso() {
  return gaussian(lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)})));
}

std::string text_in_plan(const lm::model_plan& p, const std::string& row) {
  for (const auto& t : lm::detail_tables::plan_tables(p))
    if (t.name == "summary")
      for (std::size_t i = 0; i < t.table.row_count(); ++i)
        if (t.table.text("name")[i] == row) {
          const double v = t.table.numbers("number")[i];
          return std::isnan(v) ? t.table.text("text")[i] : std::to_string(v);
        }
  return "no row";
}

constexpr auto likelihood = lm::fit_method::penalized_likelihood;

}  // namespace

TEST_CASE("plan, optimizers: the text has what is not at its default") {
  lm::fit_options o;
  o.inner_optimizer = lo::lbfgs_settings{.memory = 20};
  o.outer_optimizer = lo::conjugate_gradient_settings{.tolerance = 1e-7, .beta = lo::conjugate_gradient_beta::dai_yuan};
  CHECK(lm::fit_options_text(o) ==
        "{\n  \"format\": 1,\n  \"inner_optimizer\": {\n    \"kind\": \"lbfgs\",\n    \"memory\": 20\n  },\n"
        "  \"outer_optimizer\": {\n    \"kind\": \"conjugate_gradient\",\n    \"tolerance\": 1e-07,\n    \"beta\": \"dai_yuan\"\n  }\n}");
  CHECK(lm::fit_options_from_text(lm::fit_options_text(o)) == o);
}

TEST_CASE("plan, optimizers: every optimizer and every setting goes to the text and back") {
  const std::vector<lo::any_optimizer_choice> all = {
      lo::newton_settings{1e-7, 9, 2.0, 1e-7, 2.0, 3.0, 1e-3},
      lo::trust_region_settings{1e-7, 9, 2.0, 8.0, 1e-3},
      lo::bfgs_settings{1e-7, 9, 1e-3, 0.8, 4},
      lo::lbfgs_settings{1e-7, 9, 7, 1e-3, 0.8},
      lo::conjugate_gradient_settings{1e-7, 9, lo::conjugate_gradient_beta::fletcher_reeves, 3, 0.3, 1e-3, 0.2},
      lo::barzilai_borwein_settings{1e-7, 9, lo::barzilai_borwein_step::long_step, 1e-9, 1e9},
      lo::gradient_descent_settings{1e-7, 9, 1e-3},
      lo::adam_settings{1e-7, 9, 1e-2, 0.8, 0.99, 1e-7},
      lo::bundle_settings{1e-7, 9, 2.0, 5, 0.2},
      lo::nelder_mead_settings{1e-7, 9, 0.2, false, 2},
      lo::compass_settings{1e-7, 9, 0.2, 3.0, 0.4},
      lo::brent_settings{1e-7, 9, 2.0, 40},
      lo::proximal_newton_settings{1e-7, 9, 500, 0.02, 50},
      lo::proximal_gradient_settings{1e-7, 9, 0.4, 90}};
  CHECK(all.size() == std::variant_size_v<lo::any_optimizer_choice>);
  for (std::size_t k = 0; k < all.size(); ++k) {
    CAPTURE(std::string(lo::optimizer_name(all[k])));
    CHECK(all[k].index() == k);
    lm::fit_options o;
    o.inner_optimizer = all[k];
    o.outer_optimizer = lo::smooth_choice_of(all[k]);
    const std::string text = lm::fit_options_text(o);
    CHECK(lm::fit_options_from_text(text) == o);
    std::visit([&](const auto& settings) {  // each setting is in the text: as many members as the structure has
      const long members = std::ranges::count(text, ':');
      lm::fit_options usual;
      usual.inner_optimizer = std::decay_t<decltype(settings)>{};
      CHECK(std::ranges::count(lm::fit_options_text(usual), ':') == 3);  // the format, the option, its kind
      CHECK(members >= 3 + 3);
    }, all[k]);
  }
}

TEST_CASE("plan, optimizers: a text that is not understood") {
  const auto refused = [](const std::string& text) {
    try {
      (void)lm::fit_options_from_text(text);
    } catch (const lm::model_error& e) {
      CHECK(e.code() == code::invalid_text);
      return std::string(e.what());
    }
    return std::string("nothing was refused");
  };
  CHECK(refused(R"({"format": 1, "outer_optimizer": {"kind": "bfsg"}})").find("unknown optimizer `bfsg`") != std::string::npos);
  CHECK(refused(R"({"format": 1, "outer_optimizer": {"kind": "proximal_newton"}})").find("unknown optimizer") != std::string::npos);
  CHECK(refused(R"({"format": 1, "inner_optimizer": {"kind": "bfgs", "memory": 5}})").find("memory") != std::string::npos);
  CHECK(refused(R"({"format": 1, "inner_optimizer": {"memory": 5}})").find("kind") != std::string::npos);
}

TEST_CASE("plan, optimizers: the plan names those of the fit") {
  const auto marginal = plan_of(plain());
  CHECK(text_in_plan(marginal, "inner_optimizer") == "newton");
  CHECK(text_in_plan(marginal, "outer_optimizer") == "newton");
  const auto by_likelihood = plan_of(lasso(), small_table(), {.method = likelihood});
  CHECK(text_in_plan(by_likelihood, "inner_optimizer") == "proximal_newton");
  CHECK(text_in_plan(by_likelihood, "outer_optimizer") == "");
  const auto chosen = plan_of(plain(), small_table(), {.inner_optimizer = lo::lbfgs_settings{.memory = 20}, .outer_optimizer = lo::bfgs_settings{}});
  CHECK(text_in_plan(chosen, "inner_optimizer") == "lbfgs");
  CHECK(text_in_plan(chosen, "inner_optimizer.memory") == "20.000000");
  CHECK(text_in_plan(chosen, "inner_optimizer.curvature") == "no row");
  CHECK(text_in_plan(chosen, "outer_optimizer") == "bfgs");
}

TEST_CASE("plan, optimizers: with a kink only those that read the penalty") {
  const std::vector<lo::any_optimizer_choice> smooth = {
      lo::newton_settings{},     lo::trust_region_settings{}, lo::bfgs_settings{},        lo::lbfgs_settings{},
      lo::conjugate_gradient_settings{}, lo::barzilai_borwein_settings{}, lo::gradient_descent_settings{}, lo::adam_settings{},
      lo::bundle_settings{}, lo::nelder_mead_settings{}, lo::compass_settings{}};
  for (const auto method : {likelihood, lm::fit_method::marginal_laplace}) {
    for (const lo::any_optimizer_choice& choice : smooth)
      check_refusal(lasso(), code::unsupported_combination,
                    "option `inner_optimizer = " + std::string(lo::optimizer_name(choice)) +
                        "`: the law `lasso` has a kink, and this optimizer would leave its penalty out of the fit. Use "
                        "`proximal_newton` or `proximal_gradient`",
                    {.method = method, .inner_optimizer = choice});
    CHECK(refusals(lasso(), small_table(), {.method = method, .inner_optimizer = lo::proximal_newton_settings{}}).empty());
    CHECK(refusals(lasso(), small_table(), {.method = method, .inner_optimizer = lo::proximal_gradient_settings{}}).empty());
  }
  check_refusal(plain(), code::not_applicable,
                "option `inner_optimizer = proximal_gradient`: it is for a penalty with a kink, and the model has none. Use `newton`, "
                "or another of the optimizers for a smooth function",
                {.inner_optimizer = lo::proximal_gradient_settings{}});
}

TEST_CASE("plan, optimizers: refused by the route, the size and the settings") {
  check_refusal(plain(), code::not_applicable,
                "option `outer_optimizer`: the penalized likelihood has no search over a criterion. Use `inner_optimizer`, or leave it out",
                {.method = likelihood, .outer_optimizer = lo::bfgs_settings{}});
  check_refusal(plain(), code::not_applicable,
                "option `inner_optimizer = brent`: it searches over one number, and the inner fit has 2 coefficients. Use `newton`, or "
                "another of the optimizers for a smooth function",
                {.inner_optimizer = lo::brent_settings{}});
  check_refusal(plain(), code::contradictory_statement,
                "option `outer_optimizer = bfgs`: its `tolerance` and the option `outer_tolerance` are both given. Leave one of the two out",
                {.outer_optimizer = lo::bfgs_settings{.tolerance = 1e-7}, .outer_tolerance = 1e-7});
  check_refusal(plain(), code::contradictory_statement,
                "option `outer_optimizer = bfgs`: its `max_iterations` and the option `iteration_budget` are both given. Leave one of "
                "the two out",
                {.outer_optimizer = lo::bfgs_settings{.max_iterations = 7}, .iteration_budget = 7});
  // a length, and where Newton takes over: not the same numbers as the tolerances
  CHECK(refusals(plain(), small_table(), {.outer_optimizer = lo::nelder_mead_settings{.tolerance = 1e-4}, .outer_tolerance = 1e-7}).empty());
  CHECK(refusals(plain(), small_table(), {.inner_optimizer = lo::lbfgs_settings{.tolerance = 1e-3}, .inner_tolerance = 1e-9}).empty());
  check_refusal(plain(), code::invalid_number, "option `outer_optimizer.memory`: it must be at least 1",
                {.outer_optimizer = lo::lbfgs_settings{.memory = 0}});
  check_refusal(plain(), code::invalid_number, "option `outer_optimizer.curvature`: it is between 0 and 1, both left out",
                {.outer_optimizer = lo::bfgs_settings{.curvature = 1.0}});
  const auto large = refusals(plain(), small_table(), {.inner_optimizer = lo::bfgs_settings{}, .memory_limit = 31});
  CHECK(std::ranges::any_of(large, [](const std::string& e) { return e.find("it keeps dense matrices") != std::string::npos; }));
}

TEST_CASE("plan, optimizers: break-points of each subject") {
  lm::model_description m = gaussian(lm::intercept_term() + lm::random_term("g", {"1"}) + lm::break_point_term("x", {.kind = lm::jump_change}).position(lm::intercept_term() + lm::random_term("g", {"1"})));
  CHECK(text_in_plan(plan_of(m), "outer_optimizer") == "bfgs");
}
