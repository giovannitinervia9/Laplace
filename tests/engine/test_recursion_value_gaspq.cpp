// gas_pq with step coefficients read from values of the model: value, gradient and information against mpmath (nested,
// crossed, scratch route), gas_pq(1, 1) against gas, whose coefficients are values, the starts and the refusals.
#include "recursion_value_models.hpp"

#include <functional>
#include <limits>

using namespace recursion_value_test;

constexpr double value_reference_bound = 5e-14;
constexpr double value_twin_bound = 5e-14;

TEST_CASE("engine: gas_pq with coefficients read from values against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "pq_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(pq_value_spec(d, crossed), 2, 16);
      REQUIRE(m.rec.crossed == crossed);
      const model_reference ref = read_model(value_reference_file, name);
      check_inner<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m, ref, value_reference_bound);
      le::detail_scratch::force_scratch_route = true;
      check_inner<recursive_distribs>(name + " scratch", m, ref, value_reference_bound);
      le::detail_scratch::force_scratch_route = false;
    }
}

namespace {

// the model s, a gas, against the same as gas_pq(1, 1) at x, and their starts
void check_gas_twin(const std::string& name, const le::row_model_spec& s, const std::vector<double>& x) {
  const le::row_model a = le::build_row_model(s, 2, 16), b = le::build_row_model(gas_as_gas_pq(s), 2, 16);
  REQUIRE(b.rec.has_term_values);
  const double worst = worst_difference<recursive_distribs, recursive_distribs>(b, a, x);
  double starts = 0.0;
  const auto xa = le::row_model_start_values<recursive_distribs>(a), xb = le::row_model_start_values<recursive_distribs>(b);
  REQUIRE(xa.size() == 4);
  REQUIRE(xb.size() == 4);
  for (std::size_t k = 0; k < 4; ++k)
    for (std::size_t i = 0; i < xa[k].size(); ++i) starts = std::max(starts, relative_to_one(xb[k][i], xa[k][i]));
  MESSAGE("gas_pq(1, 1) with values against gas, ", name, ": ", worst, ", starts ", starts);
  CHECK(worst <= value_twin_bound);
  CHECK(starts <= value_twin_bound);
}

void refused(const char* what, const std::function<void(le::row_model_spec&)>& change, le::row_model_spec s) {
  change(s);
  std::string message;
  try {
    (void)le::build_row_model(s, 2, 16);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(what, ": ", message);
  CHECK(message.find(what) != std::string::npos);
}

}  // namespace

TEST_CASE("engine: gas_pq(1, 1) with coefficients read from values equals gas") {
  std::vector<double> x;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 11u, &x, true);
  for (const bool crossed : {false, true})
    for (const double d : {0.0, 0.5, 1.0}) {
      le::row_model_spec a = s;
      a.reduction.recursion.force_union = crossed;
      a.reduction.recursion.score_power = d;
      check_gas_twin((crossed ? "crossed, d = " : "nested, d = ") + std::to_string(d), a, x);
    }
  le::row_model_spec silent = s;  // units without a response: the state moves on by its coefficients
  silent.reduction.recursion.no_response.assign(s.y.size(), 0);
  for (const std::size_t i : {std::size_t{3}, std::size_t{4}, std::size_t{50}}) {
    silent.reduction.recursion.no_response[i] = 1;
    silent.y[i] = std::numeric_limits<double>::quiet_NaN();
  }
  const le::row_model a = le::build_row_model(silent, 2, 16), b = le::build_row_model(gas_as_gas_pq(silent), 2, 16);
  const double worst = worst_difference<recursive_distribs, recursive_distribs>(b, a, x);
  MESSAGE("units without a response: ", worst);
  CHECK(worst <= value_twin_bound);
  le::row_model_spec reads_state = s;  // kappa = tanh of the predictor that holds the state
  reads_state.nodes[1].input[0] = 0;
  reads_state.reduction.recursion.step_value = {5, 3};
  std::vector<double> at = x;
  at[5] = 0.5;
  check_gas_twin("kappa reads the state's predictor", reads_state, at);
  std::vector<double> xc;
  const le::row_model_spec c = gas_crossed_spec(8, 12, 5, 12, true, 5u, &xc, true);
  check_gas_twin("series that cross the groups", c, xc);
}

TEST_CASE("engine: refusals of coefficients read from values") {
  const le::row_model_spec s = pq_value_spec(0.0, false), j = joint_value_spec(false);
  using S = le::row_model_spec;
  refused("one entry per coefficient", [](S& m) { m.reduction.recursion.step_value.pop_back(); }, s);
  refused("one entry per coefficient", [](S& m) { m.reduction.recursion.step_value.pop_back(); }, j);
  refused("must name a value of the model", [](S& m) { m.reduction.recursion.step_value[0] = 99; }, s);
  refused("must name a value of the model", [](S& m) { m.reduction.recursion.step_value[1] = -2; }, j);
  refused("has slot -1", [](S& m) { m.reduction.recursion.step_slot[0] = 8; }, s);
  refused("has slot -1", [](S& m) { m.reduction.recursion.terms[1].slot = 6; }, j);
  refused("a step slot must name", [](S& m) { m.reduction.recursion.step_value.clear(); }, s);
  refused("on a coefficient read from a value", [](S& m) { m.reduction.recursion.coefficient_terms = {{1, -1, 8}}; }, j);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const int N = m.n_coordinates();
  const Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> x("x", static_cast<std::size_t>(N)),
      Hi("Hi", static_cast<std::size_t>(m.view.information_size));
  const Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::DefaultExecutionSpace::memory_space> V("V", N, 1);
  std::vector<double> out;
  std::string message;
  try {
    le::assemble_outer_row_model<recursive_distribs>(m, 3, x, Hi, V, 0, out);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(message);
  CHECK(message.find("has no outer pass") != std::string::npos);
}
