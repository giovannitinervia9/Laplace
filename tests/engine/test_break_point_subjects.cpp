// The marginal log-likelihood of a model with random break-points (break_point_subjects): the sum over the subjects
// against merged histories, the gradient against differences, and the models it refuses.

#include "break_point_subjects_models.hpp"

#include <laplace/engine/break_point_histories.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace break_point_subjects_test {

// The same log-likelihood of one subject by merged histories.
double by_histories(const fixture& f, le::break_point_kind kind, int K, int g, bool fixed_change) {
  const double* c = f.u.data() + f.hyper.size();
  std::vector<std::pair<double, double>> units;
  for (std::size_t i = 0; i < f.z.size(); ++i)
    if (f.spec.group[i] == g) units.emplace_back(f.z[i], f.spec.y[i]);
  std::sort(units.begin(), units.end());
  const int n = static_cast<int>(units.size()), D = 2 + 2 * K;
  host_vector z, y, mean{c[0], c[1]}, sd{0.7, 0.2}, cov;
  for (const auto& p : units) z.push_back(p.first), y.push_back(p.second);
  for (int k = 0; k < K; ++k) {
    mean.insert(mean.end(), {c[4 + 2 * k], c[5 + 2 * k] + (k == 0 ? c[3] * f.w[static_cast<std::size_t>(g)] : 0.0)});
    sd.insert(sd.end(), {fixed_change ? 0.0 : 0.5, 0.6});
  }
  for (int i = 0; i < D; ++i)
    for (int j = 0; j <= i; ++j) cov.push_back(i == j ? sd[i] * sd[i] : 0.0);
  const host_vector variance(z.size(), std::exp(2.0 * c[2]));
  le::break_point_subject b;
  b.kind = kind;
  b.n_break_points = K;
  b.n_rows = n;
  b.z0 = 0.0;
  b.z = z.data();
  b.y = y.data();
  b.variance = variance.data();
  b.mean = mean.data();
  b.covariance = cov.data();
  const double lo = mean[3] - 5.0, hi = mean[1 + 2 * K] + 5.0;
  const int q = le::break_point_node_count(z.data(), n, lo, hi, 0.2, 4);
  host_vector nx(static_cast<std::size_t>(q)), nl(nx);
  std::vector<int> ni(nx.size()), index(static_cast<std::size_t>(le::break_point_histories_index_size(q)));
  le::break_point_make_nodes(z.data(), n, lo, hi, 0.2, 4, nx.data(), nl.data(), ni.data());
  const int normals = K == 1 ? 1 : 64;  // with 8 the merging alone is off by up to 4.5e-4
  host_vector work(static_cast<std::size_t>(le::break_point_histories_work_size(kind, K, q, normals)));
  double v = le::break_point_histories_log_density(b, le::break_point_nodes{q, nx.data(), nl.data(), ni.data()}, normals,
                                                   work.data(), index.data());
  if (K == 2) v -= std::log(phi((mean[5] - mean[3]) / std::hypot(sd[3], sd[5])));
  return v;
}

// Two terms: a change of slope in the mean with gamma effects coupled to the level of the subject, and a jump in
// the logarithm of the standard deviation whose size is the same for every subject.
fixture two_terms() {
  fixture f = make_units(5, 4, 5, 2);
  le::row_model_spec& s = f.spec;
  const host_vector one(s.group.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, f.z, 1), le::design_column(1, one, 2),
              le::design_group_effect(s, 0, one, 2)};
  s.nodes = {log_link(1)};
  s.param_value = {0, 2};
  s.weight.assign(one.size(), 1.0);
  for (std::size_t i = 0; i < one.size(); ++i) s.weight[i] = 0.5 + 0.1 * static_cast<double>(i % 7);
  le::break_point_term slope, jump;
  slope.z = jump.z = f.z;
  slope.group_effect = {0, 3};
  jump.kind = le::break_point_kind::jump;
  jump.predictor = 1;
  jump.group_effect = {-1, 1};
  jump.constants = {{0, 3, f.w}, {0, 3, {}}, {1, 4, {}}};
  f.terms = {slope, jump};
  const lpen::normal_score_penalty<coupling, g1, ga, ga> law(coupling(lpd::ar1_pdmat(3)), g1{0, 1}, ga{1, 1}, ga{1, 1});
  const lpen::distrib_penalty<independent> position{independent(lpd::diagonal_pdmat(1))};
  f.laws = {le::make_penalty_term(law, replicates(s, {2, 0, 3}), {-1, 0, 1, 2, 3, 4, 5}, {0, 0, 0, 0, 0, 0, 0}),
            le::make_penalty_term(position, replicates(s, {1}), {6})};
  const le::penalty_hyperparameter free{}, positive{lb::scalar_bijector{lb::scalar_bijector_map::log}};
  f.hyper = {positive, positive, positive, positive, positive, free, free};
  f.u = {std::log(0.6), std::log(0.6), std::log(0.3), std::log(4.0), std::log(0.05), 0.4, std::log(0.8),
         1.0, 0.1, -0.1, 0.5, 5.5};
  return f;
}

double gradient_error(le::break_point_subjects<distribs>& c, const host_vector& u, double h = 1e-3) {
  const lo::optimizer_vector x = to_view(u), g("g", u.size());
  const double v = c.value(x);
  CHECK(c.value_gradient(x, g) == v);
  double worst = 0.0, scale = 1.0;
  for (std::size_t a = 0; a < u.size(); ++a) scale = std::max(scale, std::abs(g(a)));
  for (std::size_t a = 0; a < u.size(); ++a) {
    const auto at = [&](double t) {
      host_vector w = u;
      w[a] += t;
      return c.value(to_view(w));
    };
    const double d = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
    worst = std::max(worst, std::abs(d - g(a)) / scale);
  }
  return worst;
}

le::break_point_subjects<distribs> make(const le::row_model& m, const fixture& f, int n_points,
                                       le::break_point_route route = le::break_point_route::automatic) {
  le::break_point_subjects_options o;
  o.route = route;
  o.n_points = n_points;
  return {m, f.terms, f.laws, f.hyper, o};
}

std::string refusal(const fixture& f, int n_points = 64, le::break_point_route route = le::break_point_route::automatic) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  try {
    make(m, f, n_points, route);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace break_point_subjects_test

using namespace break_point_subjects_test;

TEST_CASE("break_point_subjects: Gaussian effects, the two routes and the histories of each subject" * doctest::skip(on_device)) {
  for (const int K : {1, 2})
    for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
      for (const bool fixed_change : {false, true}) {
        const fixture f = gaussian_model(kind, K, fixed_change);
        const le::row_model m = le::build_row_model(f.spec, 2, 4);
        auto c = make(m, f, 8192, le::break_point_route::weighted_points), h = make(m, f, 1, le::break_point_route::merged_histories);
        // Left to itself the class takes the histories.
        const auto left = make(m, f, 1);
        CHECK(left.route() == le::break_point_route::merged_histories);
        CHECK(left.no_histories().empty());
        const lo::optimizer_vector u = to_view(f.u);
        c.place_points(u);
        h.place_points(u);
        const double v = c.value(u), exact = h.value(u);
        double worst = 0.0, against_direct = 0.0;
        for (int g = 0; g < f.spec.n_groups; ++g) {
          const auto& r = c.reports()[static_cast<std::size_t>(g)];
          const double e = h.reports()[static_cast<std::size_t>(g)].log_density;
          against_direct = std::max(against_direct, std::abs(e - by_histories(f, kind, K, g, fixed_change)));
          worst = std::max(worst, std::abs(r.log_density - e));
          CHECK(r.effective_share > 0.3);
        }
        const lo::optimizer_vector gc("g", f.u.size()), gh("g", f.u.size());
        c.value_gradient(u, gc);
        h.value_gradient(u, gh);
        double gradient = 0.0;
        for (std::size_t a = 0; a < f.u.size(); ++a) gradient = std::max(gradient, std::abs(gc(a) - gh(a)));
        MESSAGE("MEASURE K " << K << " kind " << static_cast<int>(kind) << " fixed " << fixed_change << " sum " << v - exact << " worst subject "
                             << worst << " gradient " << gradient << " histories " << against_direct);
        CHECK(std::abs(v - exact) < 0.02);
        CHECK(worst < 0.011);
        CHECK(gradient < 0.35);
        CHECK(against_direct < 1.1e-4);
      }
}

TEST_CASE("break_point_subjects: correlated Gaussian effects, the two routes" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump}) {
    const fixture f = one_covariance(kind);
    const le::row_model m = le::build_row_model(f.spec, 2, 4);
    auto c = make(m, f, 8192, le::break_point_route::weighted_points), h = make(m, f, 1);
    REQUIRE(h.route() == le::break_point_route::merged_histories);
    const lo::optimizer_vector u = to_view(f.u);
    c.place_points(u);
    h.place_points(u);
    const double v = c.value(u), exact = h.value(u), e = gradient_error(h, f.u);
    double share = 1.0;
    for (const auto& r : c.reports()) share = std::min(share, r.effective_share);
    MESSAGE("MEASURE correlated " << v - exact << " gradient of the histories " << e << " share " << share);
    CHECK(std::abs(v - exact) < 0.02);
    CHECK(e < 1e-10);
    CHECK(share > 0.5);
  }
}

TEST_CASE("break_point_subjects: gradient against differences" * doctest::skip(on_device)) {
  struct job {
    fixture f;
    le::break_point_route route;
    double step = 1e-3;
  };
  const auto points = le::break_point_route::weighted_points, histories = le::break_point_route::merged_histories;
  // The positions of a slope may move the points: the value then has kinks, passed by a short step, and steps at the
  // edge of the order of the positions, so here no subject has them close.
  fixture apart = gaussian_model(le::break_point_kind::slope, 2);
  apart.u[4] = apart.u[5] = std::log(0.25);
  apart.u[11] = 2.0;
  apart.u[13] = 8.0;
  for (const job& j : {job{apart, points, 1e-5}, job{gaussian_model(le::break_point_kind::jump, 2, true), points},
                       job{two_terms(), points}, job{gaussian_model(le::break_point_kind::slope, 1), histories},
                       job{gaussian_model(le::break_point_kind::jump, 1, true), histories}}) {
    const fixture& f = j.f;
    const le::row_model m = le::build_row_model(f.spec, 2, 4);
    auto c = make(m, f, 256, j.route);
    REQUIRE(c.n_outer() == static_cast<int>(f.u.size()));
    const lo::optimizer_vector u = to_view(f.u);
    c.place_points(u);
    const double e = gradient_error(c, f.u, j.step);
    // The previous mixtures as the start, another seed: another set of points for the same function.
    const double before = c.value(u);
    c.place_points(u, true, 7);
    const double again = c.value(u);
    MESSAGE("MEASURE gradient " << e << " second set of points " << again - before);
    CHECK(e < 1e-9);
    CHECK((again != before) == (j.route == points));
    CHECK(std::abs(again - before) < 0.25);
  }
}

// The units say much more on a subject than the law of its effects. A common level left in the offset would move them
// away from the points; it moves the law instead, and the points stay good.
// A second position that hardly varies among the subjects and is close to the first: its constant part moves the points.
// The merged histories have no error from points, so they give the gradient and the second derivatives to compare with.
TEST_CASE("break_point_subjects: the constant part of an effect that hardly varies" * doctest::skip(on_device) * doctest::test_suite("slow")) {
  fixture f = gaussian_model(le::break_point_kind::slope, 2);
  f.u[5] = std::log(0.1);
  f.u.back() = 4.6;
  const std::size_t A = f.u.size();
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  auto c = make(m, f, 65536, le::break_point_route::weighted_points), e = make(m, f, 256, le::break_point_route::merged_histories);
  e.set_accuracy(256, 32);
  const lo::optimizer_vector u = to_view(f.u), g("g", A), exact("g", A);
  c.place_points(u);
  e.place_points(u);
  CHECK(c.carried()[5]);
  (void)c.value_gradient(u, g);
  (void)e.value_gradient(u, exact);
  double worst = 0.0, differences = 0.0;
  for (std::size_t a = 0; a < A; ++a) worst = std::max(worst, std::abs(g(a) - exact(a)));
  const auto slope = [&](std::size_t a, double h) {
    host_vector w = f.u;
    w[a] += h;
    const double up = c.value(to_view(w));
    w[a] -= 2.0 * h;
    return (up - c.value(to_view(w))) / (2.0 * h);
  };
  for (std::size_t a = f.hyper.size(); a < A; ++a) differences = std::max(differences, std::abs(slope(a, 0.02) - g(a)));
  MESSAGE("MEASURE against the histories: gradient " << worst << ", its differences " << differences);
  CHECK(worst < 0.1);
  CHECK(differences < 0.1);
  // The second derivative in the level of the second position, as a mean over several choices of the points: the bounds
  // are four standard errors of the mean, from the spread over 48 choices (0.215 and 0.157).
  fixture apart = f;
  apart.u[4] = std::log(0.25);
  apart.u[11] = 2.0;
  apart.u.back() = 8.0;
  struct job {
    const fixture* at;
    int points, seeds;
    double bound;
  };
  for (const job& j : {job{&f, 65536, 8, 0.31}, job{&apart, 4096, 16, 0.16}}) {
    auto by_points = make(m, *j.at, j.points, le::break_point_route::weighted_points);
    const auto second = [&](auto& model) {
      host_vector w = j.at->u;
      lo::optimizer_vector up("g", A), down("g", A);
      w[A - 1] += 1e-3;
      (void)model.value_gradient(to_view(w), up);
      w[A - 1] -= 2e-3;
      (void)model.value_gradient(to_view(w), down);
      return (up(A - 1) - down(A - 1)) / 2e-3;
    };
    e.place_points(to_view(j.at->u));
    const double size = second(e);
    double mean = 0.0;
    for (int k = 1; k <= j.seeds; ++k) {
      by_points.place_points(to_view(j.at->u), false, k);
      by_points.hold_points(true);
      mean += second(by_points) / j.seeds;
      by_points.hold_points(false);
    }
    MESSAGE("MEASURE second derivative, mean less that of the histories " << mean - size << " of " << size);
    CHECK(std::abs(mean - size) < j.bound);
  }
  // The position of a jump never moves the points: the rows have no derivative in it.
  fixture jump = gaussian_model(le::break_point_kind::jump, 2);
  jump.u[5] = std::log(0.1);
  const le::row_model mj = le::build_row_model(jump.spec, 2, 4);
  auto cj = make(mj, jump, 256, le::break_point_route::weighted_points);
  cj.place_points(to_view(jump.u));
  CHECK_FALSE(cj.carried()[5]);
}

TEST_CASE("break_point_subjects: the points stay good when a common level moves" * doctest::skip(on_device)) {
  fixture f = gaussian_model(le::break_point_kind::slope, 1);
  const std::size_t level = f.hyper.size();
  f.u[level + 2] = std::log(0.1);
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  auto c = make(m, f, 256, le::break_point_route::weighted_points);
  c.place_points(to_view(f.u));
  f.u[level] += 0.3;
  f.u[level + 1] += 0.1;
  (void)c.value(to_view(f.u));
  double least = 1.0;
  for (const auto& r : c.reports()) least = std::min(least, r.effective_share / r.placed_share);
  MESSAGE("MEASURE share kept " << least);
  CHECK(least > 0.5);
}

// The nodes of the histories are chosen for the laws at place_points(): where they no longer serve, the share says so.
TEST_CASE("break_point_subjects: nodes of the histories that no longer serve" * doctest::skip(on_device)) {
  const fixture f = gaussian_model(le::break_point_kind::slope, 1);
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  auto c = make(m, f, 256, le::break_point_route::merged_histories);
  const std::size_t level = f.hyper.size(), sd = level - 1, position = level + 5;
  for (const auto& [entry, h] : {std::pair{sd, -0.8}, {sd, -4.0}, {sd, 1.0}, {position, 0.5}, {position, 30.0}}) {
    host_vector u = f.u;
    u[entry] += h;
    c.place_points(to_view(f.u));
    const double kept = c.value(to_view(u));
    double share = 1.0;
    for (const auto& r : c.reports()) share = std::min(share, r.effective_share);
    c.place_points(to_view(u));
    const double again = c.value(to_view(u));
    MESSAGE("MEASURE nodes entry " << entry << " by " << h << " share " << share << " error " << kept - again);
    if (share > 0.0) CHECK(std::abs(kept - again) < 1e-6);
    CHECK((share > 0.0) == (std::abs(h) < 1.0));
  }
}

TEST_CASE("break_point_subjects: what it refuses") {
  const fixture good = two_terms();
  if constexpr (on_device) {
    CHECK(refusal(good).find("runs on the host only") != std::string::npos);
    return;
  }
  CHECK(refusal(good) == "");
  fixture f = good;
  f.terms[1].group_effect[1] = -1;
  CHECK(refusal(f).find("a position without an effect") != std::string::npos);
  f = good;
  f.laws.pop_back();
  f.hyper.pop_back();
  CHECK(refusal(f).find("without a law") != std::string::npos);
  f = good;
  f.terms[0].group_effect[0] = 2;
  CHECK(refusal(f).find("two roles") != std::string::npos);
  f = good;
  f.hyper.push_back({});
  CHECK(refusal(f).find("no penalty reads") != std::string::npos);
  CHECK(refusal(good, 1 << 30).find("memory_limit") != std::string::npos);
  CHECK(refusal(good, 64, le::break_point_route::merged_histories).find("more than one term") != std::string::npos);
  f = good;
  f.terms.pop_back();
  f.laws.pop_back();
  f.hyper.pop_back();
  CHECK(refusal(f).find("enters no predictor") != std::string::npos);
  const le::row_model m = le::build_row_model(good.spec, 2, 4);
  auto c = make(m, good, 64);
  CHECK_THROWS_AS(c.value(to_view(good.u)), std::invalid_argument);
}
