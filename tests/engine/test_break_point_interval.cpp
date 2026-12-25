// Profile intervals of the average level of a break-point: the limits, the open sides and what the message says.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/break_point_fit.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <doctest/doctest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {
namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

constexpr bool on_device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, le::row_model_view::mem>::accessible;
using host_vector = std::vector<double>;
using distribs = le::distrib_list<ld::gaussian1_distrib>;
using law = ld::mvgaussian1_distrib<lpd::diagonal_pdmat>;
using search = laplace::engine::detail_break_point_fit::search<distribs>;
constexpr auto histories = le::break_point_route::merged_histories;
constexpr auto points = le::break_point_route::weighted_points;

struct problem {
  le::row_model_spec spec;
  std::vector<le::break_point_term> terms;
  std::vector<le::penalty_term> laws;
  int n_hyperparameters = 4;
  host_vector start;
};

// G subjects of 18 Gaussian units: a level and a slope of the subject and one change of slope of mean `size` at a
// position 5 + w + 0.7 e. The model reads w + w_shift. Outer vector: log sd of the level, the slope, the change and
// the position (absent when `held`, the last sd being then 0.7); level, slope, coefficient of w, change, position,
// log sd of the units.
problem slopes(int seed, int G, double size, double w_shift = 0.0, bool held = false) {
  problem p;
  le::row_model_spec& s = p.spec;
  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  host_vector z, w, one;
  for (int g = 0; g < G; ++g) {
    const double x = uniform() - 0.5, b0 = 1.0 + 0.4 * normal(), b1 = 0.05 + 0.05 * normal(), d = size + 0.3 * normal(),
                 psi = 5.0 + x + 0.7 * normal();
    w.push_back(x + w_shift);
    for (int j = 0; j < 18; ++j) {
      z.push_back(10.0 * (j + uniform()) / 18.0);
      s.y.push_back(b0 + b1 * z.back() + (z.back() > psi ? d * (z.back() - psi) : 0.0) + 0.5 * normal());
      s.group.push_back(g);
      one.push_back(1.0);
    }
  }
  s.n_predictors = 2;
  s.n_global = 6;
  s.n_groups = G;
  s.group_width = 4;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_group_effect(s, 0, one, 0),
              le::design_group_effect(s, 0, z, 1), le::design_column(1, one, 5)};
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = 1;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = {0, 2};
  le::break_point_term t;
  t.z = z;
  t.group_effect = {2, 3};
  t.constants = {{0, 3, {}}, {1, 4, {}}, {1, 2, w}};
  p.terms = {t};
  std::vector<std::vector<int>> columns;
  for (int g = 0; g < G; ++g) columns.push_back({6 + 4 * g, 7 + 4 * g, 8 + 4 * g, 9 + 4 * g});
  auto term = le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(4))}, columns, {0, 1, 2, held ? -1 : 3});
  if (held) term.theta_value[3] = 0.7;
  p.laws = {term};
  p.n_hyperparameters = held ? 3 : 4;
  p.start = {std::log(0.5), std::log(0.1), std::log(0.5)};
  if (!held) p.start.push_back(std::log(0.5));
  for (const double v : {1.0, 0.0, 0.0, 0.0, 5.0, 0.0}) p.start.push_back(v);
  return p;
}

struct fitted {
  le::row_model model;
  le::break_point_subjects<distribs> c;
  le::break_point_fit_result r;
  fitted(const problem& p, le::break_point_route route, const le::break_point_fit_options& o = {})
      : model(le::build_row_model(p.spec, 2, 4)),
        c(model, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(static_cast<std::size_t>(p.n_hyperparameters)), options(route)),
        r(le::fit_break_points(c, {p.start}, o)) {}
  static le::break_point_subjects_options options(le::break_point_route route) {
    le::break_point_subjects_options o;
    o.route = route;
    return o;
  }
};

bool says(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }
}  // namespace

TEST_CASE("break-point level: a held level with two maxima, and the average over the subjects" * doctest::skip(on_device)) {
  // Below the estimate the log-likelihood has one maximum where the positions hardly vary and a higher one where they
  // do. A search from the estimates alone ends at the first and puts the lower limit at 4.317.
  fitted f(slopes(1023, 40, 0.35), histories);
  REQUIRE(f.r.converged);
  REQUIRE(f.r.levels.size() == 1);
  const auto& l = f.r.levels[0];
  MESSAGE("MEASURE two maxima: " << l.lower.value << " " << l.upper.value << " estimate " << l.estimate << " searches "
                                 << l.lower.searches << " " << l.upper.searches << " |" << f.r.message);
  CHECK(l.lower.two_starts);
  CHECK(l.upper.two_starts);
  CHECK(std::abs(l.lower.value - 4.2918) < 0.005);
  CHECK(std::abs(l.upper.value - 5.2062) < 0.005);
  CHECK(says(f.r.message, "average position over the subjects of these data"));
  CHECK(says(f.r.message, "It is not the coefficient of the level"));
}

TEST_CASE("break-point level: the zero of the explanatory variable does not matter" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  // In the second fit a limit of the hyperparameters is held that the data determine at the upper limit.
  fitted f(slopes(1023, 40, 0.35), histories), h(slopes(1023, 40, 0.35, 3.0), histories);
  REQUIRE(f.r.converged);
  REQUIRE(h.r.converged);
  const auto &l = f.r.levels[0], &m = h.r.levels[0];
  MESSAGE("MEASURE shifted: " << m.estimate - l.estimate << " " << m.lower.value - l.lower.value << " " << m.upper.value - l.upper.value
                              << " coefficients " << f.r.estimate[8] << " " << h.r.estimate[8]);
  CHECK(std::abs(f.r.estimate[8] - h.r.estimate[8]) > 1.0);
  CHECK(std::abs(m.estimate - l.estimate) < 0.01);
  CHECK(std::abs(m.lower.value - l.lower.value) < 0.01);
  CHECK(std::abs(m.upper.value - l.upper.value) < 0.01);
}

TEST_CASE("break-point level: a standard deviation, on request, and an end of the range" * doctest::skip(on_device)) {
  le::break_point_fit_options o;
  o.level_intervals = false;
  fitted f(slopes(1023, 40, 0.35), histories, o);
  REQUIRE(f.r.converged);
  REQUIRE(f.r.at_limit == std::vector<int>{3});  // the standard deviation of the position
  host_vector w(f.r.estimate.size(), 0.0);
  w[3] = 1.0;
  const auto sd = le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0);
  MESSAGE("MEASURE sd: " << sd.lower.value << " " << sd.upper.value << " |" << sd.message);
  CHECK(std::isnan(sd.standard_error));
  CHECK(sd.lower.open);
  CHECK(sd.upper.value > std::log(0.3));
  CHECK(sd.upper.value < std::log(2.0));
  CHECK(says(sd.message, "The data give no lower limit"));
  const auto a = le::break_point_level_weights(f.c.terms()[0], 0, f.c.n_hyperparameters(), f.c.n_outer());
  const auto level = le::break_point_profile_interval(f.c, f.r, a, 4.5, 10.0, o, 0, 0);
  CHECK(level.lower.open);
  CHECK(level.lower.two_starts);
  CHECK(std::isfinite(level.upper.value));
}

TEST_CASE("break-point level: a law that cannot be widened, and no intervals" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 40, 0.35, 0.0, true);
  fitted f(p, histories);
  MESSAGE("MEASURE held law: " << f.r.message);
  REQUIRE(f.r.converged);
  CHECK_FALSE(f.r.levels[0].lower.two_starts);
  CHECK(std::isfinite(f.r.levels[0].lower.value));
  CHECK(says(f.r.message, "The lower side was checked from one start only."));
  le::break_point_fit_options o;
  o.level_intervals = false;
  fitted g(p, histories, o);
  CHECK(g.r.converged);
  CHECK(g.r.levels.empty());
  CHECK_THROWS_AS(le::break_point_profile_interval(g.c, g.r, {1.0}, 0.0, 1.0), std::invalid_argument);
}

TEST_CASE("break-point level: two break-points, and no intervals" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  // Two changes of one size, the same for every subject, near 3 and 7; the laws of the positions are held.
  problem p = slopes(1002, 10, 0.0);
  std::mt19937_64 gen(77);
  const auto normal = [&]() { return laplace::math::Phi_inv((static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53); };
  const auto& z = p.terms[0].z;
  for (std::size_t i = 0, g = 0; g < 10; ++g) {
    const double b0 = 1.0 + 0.4 * normal(), one = 3.0 + 0.3 * normal(), two = 7.0 + 0.3 * normal();
    for (int j = 0; j < 18; ++j, ++i) p.spec.y[i] = b0 + std::max(z[i] - one, 0.0) + std::max(z[i] - two, 0.0) + 0.3 * normal();
  }
  auto& t = p.terms[0];
  t.n_break_points = 2;
  t.group_effect = {-1, 2, -1, 3};
  t.constants = {{0, 3, {}}, {1, 4, {}}, {2, 3, {}}, {3, 2, {}}};
  p.laws[0].theta_source = {0, 1, -1, -1};
  p.laws[0].theta_value[2] = p.laws[0].theta_value[3] = 0.3;
  p.n_hyperparameters = 2;
  p.start = {std::log(0.4), std::log(0.1), 1.0, 0.0, 7.0, 1.0, 3.0, std::log(0.3)};
  const fitted f(p, histories);
  MESSAGE("MEASURE two break-points: " << f.r.message);
  REQUIRE(f.r.converged);
  REQUIRE(f.r.levels.size() == 2);
  CHECK_FALSE(says(f.r.message, "were left out"));
  le::break_point_fit_options o;
  o.level_intervals = false;
  const fitted g(p, histories, o);
  REQUIRE(g.r.converged);
  CHECK(g.r.levels.empty());
  CHECK(says(g.r.message, "The intervals of the average positions were left out"));
  for (const auto& l : f.r.levels) {
    CHECK(l.lower.value < l.estimate);
    CHECK(l.upper.value > l.estimate);
  }
}

TEST_CASE("break-point level: weighted points against merged histories" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = slopes(1002, 8, 0.6);
  fitted f(p, histories);
  le::break_point_fit_options o;
  o.last_points = o.max_points = 1024;
  o.tolerance = 0.5;
  o.min_effective_points = 1.0;
  fitted g(p, points, o);
  REQUIRE(f.r.converged);
  REQUIRE(g.r.converged);
  const auto &a = f.r.levels[0], &b = g.r.levels[0];
  MESSAGE("MEASURE points: " << b.lower.value - a.lower.value << " " << b.upper.value - a.upper.value << " se " << a.standard_error << " |" << g.r.message);
  CHECK(std::abs(b.lower.value - a.lower.value) < 0.2 * a.standard_error);
  CHECK(std::abs(b.upper.value - a.upper.value) < 0.2 * a.standard_error);
}
