// fit_break_points(): estimates at a maximum by both routes, and the reason given when a fit does not converge.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/break_point_fit.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

// break_point_subjects runs on the host only; its own test checks the refusal on a device.
constexpr bool on_device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, le::row_model_view::mem>::accessible;
using host_vector = std::vector<double>;
using distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
using law = ld::mvgaussian1_distrib<lpd::diagonal_pdmat>;
// the subjects keep the address of the model: a temporary one is refused by the compiler, a named one is not
template <class Model>
constexpr bool takes = std::is_constructible_v<le::break_point_subjects<distribs>, Model, std::vector<le::break_point_term>,
                                               std::vector<le::penalty_term>, std::vector<le::penalty_hyperparameter>>;
static_assert(takes<const le::row_model&> && !takes<le::row_model>);

struct problem {
  le::row_model_spec spec;
  std::vector<le::break_point_term> terms;
  std::vector<le::penalty_term> laws;
  std::vector<host_vector> starts;
};

// G subjects of 12 units, Gaussian or Poisson: a level by subject and one jump of random size and position. Outer
// vector: log sd of the level, the change and the position; level, coefficient of w for the position, change,
// position and, for Gaussian units, the logarithm of their standard deviation.
problem jumps(bool gaussian, int G, double level_sd = 0.5) {
  problem p;
  le::row_model_spec& s = p.spec;
  std::mt19937_64 gen(5);
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  host_vector z, w, one;
  for (int g = 0; g < G; ++g) {
    w.push_back(uniform() - 0.5);
    const double b = 1.0 + level_sd * normal(), d = 1.2 + 0.3 * normal(), psi = 5.0 + w.back() + 0.8 * normal();
    double error = 0.0;
    for (int j = 0; j < 12; ++j) {
      z.push_back(10.0 * (j + uniform()) / 12.0);
      const double eta = b + (z.back() > psi ? d : 0.0);
      if (gaussian) {
        // Without a random level the errors come in pairs of opposite sign, so that the levels of the subjects vary
        // less than independent errors would make them.
        error = level_sd == 0.0 && j % 2 == 1 ? -error : 0.4 * normal();
        s.y.push_back(eta + error);
      } else {
        int y = 0;
        for (double t = -std::log(uniform()); t < std::exp(eta); t -= std::log(uniform())) ++y;
        s.y.push_back(y);
      }
      s.group.push_back(g);
      one.push_back(1.0);
    }
  }
  s.n_predictors = gaussian ? 2 : 1;
  s.n_global = gaussian ? 5 : 4;
  s.n_groups = G;
  s.group_width = 3;
  s.distrib = gaussian ? 0 : 1;
  s.design = {le::design_column(0, one, 0), le::design_group_effect(s, 0, one, 0)};
  if (gaussian) s.design.push_back(le::design_column(1, one, 4));
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = gaussian ? 1 : 0;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = gaussian ? std::vector<int>{0, 2} : std::vector<int>{1};
  le::break_point_term t;
  t.kind = le::break_point_kind::jump;
  t.z = z;
  t.group_effect = {1, 2};
  t.constants = {{0, 2, {}}, {1, 3, {}}, {1, 1, w}};
  p.terms = {t};
  std::vector<std::vector<int>> columns;
  for (int g = 0; g < G; ++g) columns.push_back({s.n_global + 3 * g, s.n_global + 3 * g + 1, s.n_global + 3 * g + 2});
  p.laws = {le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(3))}, columns, {0, 1, 2})};
  host_vector u(gaussian ? 8 : 7, 0.0);
  u[0] = u[1] = u[2] = std::log(0.5);
  u[3] = 1.0;
  p.starts = le::break_point_starts(p.terms, 3, u);
  return p;
}

le::break_point_fit_options by_likelihood() {
  le::break_point_fit_options o;
  o.criterion = le::break_point_criterion::maximum_likelihood;
  return o;
}

// Few points: the tests look at the logic of the fit.
le::break_point_fit_options small() {
  le::break_point_fit_options o = by_likelihood();
  o.search_points = 64;
  o.first_points = 128;
  o.last_points = 256;
  o.max_points = 256;
  o.n_finished = 1;
  o.tolerance = 0.5;
  o.min_effective_points = 1.0;
  return o;
}

le::break_point_fit_result fit(const problem& p, le::break_point_route route, const le::break_point_fit_options& o) {
  const le::row_model m = le::build_row_model(p.spec, static_cast<int>(p.spec.param_value.size()), 4);
  le::break_point_subjects_options so;
  so.route = route;
  le::break_point_subjects<distribs> c(m, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(3), so);
  return le::fit_break_points(c, p.starts, o);
}

bool says(const le::break_point_fit_result& r, const std::string& text) { return r.message.find(text) != std::string::npos; }
constexpr auto points = le::break_point_route::weighted_points;
constexpr auto histories = le::break_point_route::merged_histories;
}  // namespace

TEST_CASE("fit_break_points: the maximum by both routes" * doctest::skip(on_device)) {
  const problem p = jumps(true, 12);
  const auto exact = fit(p, histories, by_likelihood());
  CHECK(exact.converged);
  CHECK(exact.message.rfind("Converged.", 0) == 0);
  CHECK(exact.maxima.size() == 5);
  for (const double v : exact.maxima) CHECK(v <= exact.log_likelihood + 1e-6);

  // No change of one entry by a tenth of its standard error gives more.
  const le::row_model m = le::build_row_model(p.spec, 2, 4);
  le::break_point_subjects<distribs> c(m, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(3));
  using search = laplace::engine::detail_break_point_fit::search<distribs>;
  c.place_points(search::view(exact.estimate));
  for (std::size_t a = 0; a < exact.estimate.size(); ++a)
    for (const double h : {-0.1, 0.1}) {
      if (!std::isfinite(exact.standard_error[a])) continue;
      host_vector u = exact.estimate;
      u[a] += h * exact.standard_error[a];
      CHECK(-c.value(search::view(u)) < exact.log_likelihood);
    }

  const auto weighted = fit(p, points, small());
  CHECK(weighted.converged);
  const double moved = search::moved(exact.estimate, weighted.estimate, exact.standard_error);
  MESSAGE("MEASURE routes " << moved << " log-likelihood " << weighted.log_likelihood - exact.log_likelihood << " expected "
                            << weighted.log_likelihood_error << " | " << exact.message << " | " << weighted.message);
  for (std::size_t a = 0; a < exact.estimate.size(); ++a)
    MESSAGE("entry " << a << ": " << exact.estimate[a] << " and " << weighted.estimate[a] << ", standard error "
                     << exact.standard_error[a] << " and " << weighted.standard_error[a]);
  CHECK(moved < 0.5);
  CHECK(std::abs(weighted.log_likelihood - exact.log_likelihood) < 4.0 * weighted.log_likelihood_error);
}

TEST_CASE("fit_break_points: Poisson units" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  auto o = small();
  o.first_points = 512;
  o.last_points = o.max_points = 1024;
  const auto r = fit(jumps(false, 20), le::break_point_route::automatic, o);
  MESSAGE("MEASURE Poisson " << r.message << " position " << r.estimate[6] << " change " << r.estimate[5]);
  CHECK(r.converged);
  CHECK(std::abs(r.estimate[6] - 5.0) < 1.0);
  CHECK(std::abs(r.estimate[5] - 1.2) < 0.5);
}

TEST_CASE("fit_break_points: why a fit did not converge" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem good = jumps(true, 12);
  problem one = good;  // one start alone, where the maximum does not matter
  one.starts = {one.starts[1]};
  SUBCASE("the data do not determine a coefficient") {
    problem p = good;
    std::fill(p.terms[0].constants[2].value.begin(), p.terms[0].constants[2].value.end(), 0.0);
    const auto r = fit(p, histories, by_likelihood());
    CHECK_FALSE(r.converged);
    CHECK(r.undetermined == std::vector<int>{4});
    CHECK(says(r, "NOT converged. The data do not determine the entries 4"));
  }
  SUBCASE("a variance that goes to zero is a limit, not a failure") {
    const auto r = fit(jumps(true, 12, 0.0), histories, by_likelihood());
    MESSAGE("MEASURE limit " << r.message << " " << r.estimate[0]);
    CHECK(r.converged);
    CHECK(r.at_limit == std::vector<int>{0});
    CHECK(std::isnan(r.standard_error[0]));
    CHECK(says(r, "The entries 0 are at a limit"));
  }
  SUBCASE("the same by weighted points") {
    const auto r = fit(jumps(true, 12, 0.0), points, small());
    MESSAGE("MEASURE limit by points " << r.message << " " << r.estimate[0]);
    CHECK(r.converged);
    CHECK(r.at_limit == std::vector<int>{0});
  }
  SUBCASE("a limit set with few points is looked at again with many") {
    // With 128 points the log-likelihood levels off within a large error, long before it does with 4096.
    problem p = jumps(true, 12, 0.0);
    const auto exact = fit(p, histories, by_likelihood());
    p.starts = {p.starts[2]};
    auto o = small();
    o.search_points = 128;
    o.last_points = o.max_points = 4096;
    const auto r = fit(p, points, o);
    REQUIRE(r.at_limit == std::vector<int>{0});
    // The log-likelihood without error from points, `further` beyond the estimate of the entry at the limit.
    const le::row_model m = le::build_row_model(p.spec, 2, 4);
    le::break_point_subjects_options so;
    so.route = histories;
    le::break_point_subjects<distribs> c(m, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(3), so);
    using search = laplace::engine::detail_break_point_fit::search<distribs>;
    const auto at = [&](double further) {
      host_vector u = r.estimate;
      u[0] -= further;
      c.place_points(search::view(u));
      return -c.value(search::view(u));
    };
    const std::string before = "changes it by less than ";
    const std::size_t where = r.message.find(before);
    REQUIRE(where != std::string::npos);
    const double said = std::stod(r.message.substr(where + before.size()));
    MESSAGE("MEASURE early limit " << exact.log_likelihood - at(0.0) << " further " << at(4.0) - at(0.0) << " said " << said);
    CHECK(r.converged);
    CHECK(exact.log_likelihood - at(0.0) < 0.1);
    CHECK(at(4.0) - at(0.0) < said);
  }
  SUBCASE("too few rounds") {
    auto o = small();
    o.max_rounds = 1;
    o.tolerance = 1e-3;
    o.min_effective_points = 1e6;
    const auto r = fit(one, points, o);
    CHECK_FALSE(r.converged);
    CHECK(says(r, "NOT converged. The search did not settle"));
    CHECK(r.doubtful.size() == 12);
    CHECK(says(r, "Doubtful subjects: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 2 more."));
  }
  SUBCASE("too few points") {
    auto o = small();
    o.tolerance = 1e-4;
    const auto r = fit(one, points, o);
    CHECK_FALSE(r.converged);
    CHECK(r.numerical_error > o.tolerance);
    CHECK(r.n_points == o.max_points);  // no point left unused
    CHECK(says(r, "the numerical error is too large"));
  }
  SUBCASE("an impossible unit") {
    problem p = jumps(false, 4);
    p.spec.y[14] = -1.0;  // subject 1
    const auto r = fit(p, points, small());
    CHECK_FALSE(r.converged);
    CHECK(says(r, "Not started"));
    CHECK(says(r, "subjects 1:"));
  }
}

TEST_CASE("break_point_starts" * doctest::skip(on_device)) {
  le::break_point_term t;
  t.n_break_points = 2;
  t.z = {0.0, 6.0};
  t.constants = {{1, 4, {}}, {3, 5, {}}};
  const auto s = le::break_point_starts({t}, 1, host_vector(7, 9.0));
  CHECK(s.size() == 10);  // increasing pairs of 5 places
  CHECK(s.front() == host_vector{9.0, 9.0, 9.0, 9.0, 9.0, 1.0, 2.0});
  CHECK(s.back() == host_vector{9.0, 9.0, 9.0, 9.0, 9.0, 4.0, 5.0});
  CHECK_THROWS_AS(le::break_point_starts({t}, 1, host_vector(7, 9.0), 1), std::invalid_argument);
  CHECK_THROWS_AS(le::break_point_starts({t, t}, 1, host_vector(7, 9.0), 5, 50), std::invalid_argument);
  const problem p = jumps(true, 2);
  const le::row_model m = le::build_row_model(p.spec, 2, 4);
  le::break_point_subjects<distribs> c(m, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(3));
  CHECK_THROWS_AS(le::fit_break_points(c, {}), std::invalid_argument);
  CHECK_THROWS_AS(le::fit_break_points(c, {host_vector(3)}), std::invalid_argument);
}
