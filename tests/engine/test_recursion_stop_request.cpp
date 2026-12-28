// The stop request on a score-driven recursion (engine/marginal_criterion.hpp, engine/inner_fit.hpp): during the first
// outer fit, during the check of the starting values at its end, and in the starts of fit_inner(). Host code: the kernels are launched by the library's functions.

#include "recursion_models.hpp"
#include "stop_request_checks.hpp"

namespace {

using namespace stop_request_test;
using criterion = le::laplace_marginal_criterion<recursive_distribs>;

struct gas_model {
  le::row_model_spec s = gas_simulated_spec(10, 60, true, 1, nullptr, false);
  le::row_model m = le::build_row_model(s, 2, 16);
  std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
  criterion make(call_counter& count) const {
    auto inner = tight();
    inner.trace = count.trace();
    return criterion(m, pen, {{log_link()}}, {}, {}, starts[1], inner);
  }
};

const std::vector<double> u0 = {-2.3};

lo::newton_optimizer<> outer_newton() {
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;
  return outer;
}

}  // namespace

TEST_CASE("stop request: a marginal fit of a recursion, before and during the check of the starts") {
  const gas_model gm;
  // the calls of the first outer fit alone, and its optimum
  call_counter first;
  auto alone = gm.make(first);
  alone.set_recursion_starts(false);
  const auto optimum = le::fit_marginal(alone, vec(u0), outer_newton());
  REQUIRE(lo::optimizer_succeeded(optimum.optimizer.status));
  REQUIRE(first.calls >= 2);
  // The variance of the groups goes to 0 here, the criterion is almost flat at its end and the last point is known only
  // to the rounding of the gradient over the curvature H. On the device the sums change order at every launch.
  REQUIRE(optimum.outer_hessian_available);
  const double H = optimum.outer_hessian[0], V = std::abs(optimum.optimizer.value);
  REQUIRE(H > 0.0);
  const double rounding = std::max(1e-8, 1e-15 * V / H);
  MESSAGE("first fit: point ", optimum.optimizer.point(0), ", V ", V, ", H ", H, ", places compared within ", rounding);
  // the calls of the whole fit
  call_counter whole;
  auto complete = gm.make(whole);
  const auto done = le::fit_marginal(complete, vec(u0), outer_newton());
  REQUIRE(done.recursion_start_checked);
  REQUIRE_FALSE(done.recursion_start_restarted);
  MESSAGE("calls of the inner trace: first fit ", first.calls, ", with the check ", whole.calls);
  REQUIRE(whole.calls > first.calls + 1);
  for (const long at : {first.calls / 2, first.calls + 1, whole.calls}) {
    call_counter stop{0, at};
    auto crit = gm.make(stop);
    const auto r = le::fit_marginal(crit, vec(u0), outer_newton());
    CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
    CHECK(stop.calls == at);
    CHECK(r.counts.inner_stops == 1);
    CHECK_FALSE(r.recursion_start_restarted);
    CHECK_FALSE(r.recursion_start_checked);
    CHECK(crit.recursion_starts());
    CHECK_FALSE(crit.stop_requested());
    if (at > first.calls) {  // the first fit had ended: its optimum is reported
      CHECK(std::abs(r.optimizer.point(0) - optimum.optimizer.point(0)) <= rounding);
      CHECK(std::abs(r.optimizer.value - optimum.optimizer.value) <= 1e-13 * V);
      CHECK(r.outer_hessian_available);
    }
  }
}

TEST_CASE("stop request: the starts of an inner fit of a recursion") {
  const gas_model gm;
  using objective = le::row_model_objective<recursive_distribs, lo::sparse_curvature_matrix>;
  objective obj(gm.m, gm.pen, {0.3}, le::row_curvature::observed_else_expected);
  call_counter one;
  auto newton = tight();
  newton.trace = one.trace();
  const auto first = le::fit_inner(obj, vec(gm.starts[0]), newton);
  REQUIRE(one.calls >= 1);
  call_counter stop{0, one.calls + 1};
  newton.trace = stop.trace();
  const auto r = le::fit_inner(obj, newton);
  CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
  CHECK(r.starts == 2);
  CHECK(stop.calls == one.calls + 1);
  if (lo::optimizer_succeeded(first.optimizer.status)) {  // the start that had ended is the one kept
    CHECK(r.start_kept == 0);
    CHECK(std::abs(r.optimizer.value - first.optimizer.value) <= 1e-12 * std::abs(first.optimizer.value));
  }
}
