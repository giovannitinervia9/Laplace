// Mean and covariance matrix of the effects of a subject given its response (break_point_subjects::effect_moments):
// both routes against values computed from the definition, and a subject without rows.
#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;

constexpr bool on_device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, le::row_model_view::mem>::accessible;
using host_vector = std::vector<double>;
using subjects = le::break_point_subjects<le::distrib_list<ld::gaussian1_distrib>>;
constexpr auto histories = le::break_point_route::merged_histories;
constexpr auto points = le::break_point_route::weighted_points;

struct reference {
  std::string name;
  le::break_point_kind kind;
  int K, n;
  double sd, log_density, log_order;
  host_vector m, S, z, y, mean, covariance;
};

std::size_t at(int i, int j) { return static_cast<std::size_t>(std::max(i, j) * (std::max(i, j) + 1) / 2 + std::min(i, j)); }

std::vector<reference> references() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_moments.csv");
  REQUIRE(in.good());
  std::vector<reference> out;
  std::string line, field;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::stringstream s(line);
    const auto next = [&]() { return std::getline(s, field, ',') ? field : std::string("nan"); };
    const auto number = [&]() { return std::strtod(next().c_str(), nullptr); };
    const auto many = [&](int k) {
      host_vector v;
      for (int i = 0; i < k; ++i) v.push_back(number());
      return v;
    };
    reference r;
    r.name = next();
    r.kind = std::stoi(next()) == 0 ? le::break_point_kind::slope : le::break_point_kind::jump;
    r.K = std::stoi(next());
    r.n = std::stoi(next());
    const int D = 1 + 2 * r.K, P = D * (D + 1) / 2;
    r.sd = number();
    r.m = many(D), r.S = many(P), r.z = many(r.n), r.y = many(r.n);
    r.log_density = number(), r.log_order = number();
    r.mean = many(D), r.covariance = many(P);
    out.push_back(r);
  }
  return out;
}

// Subject 0 has the rows of the reference; the others have none. With `common` the first change is the same for every subject.
struct problem {
  std::unique_ptr<le::row_model> model;  // `s` points to it
  subjects s;
  laplace::optimizers::optimizer_vector u;
};
problem make(const reference& r, le::break_point_route route, int G, bool common = false) {
  const int D = 1 + 2 * r.K, W = D - common;
  le::row_model_spec spec;
  const host_vector one(static_cast<std::size_t>(r.n), 1.0);
  spec.y = r.y;
  spec.group.assign(one.size(), 0);
  spec.n_groups = G;
  spec.group_width = W;
  spec.n_global = D + 1;
  spec.n_predictors = 2;
  spec.design = {le::design_column(0, one, 0), le::design_column(1, one, D), le::design_group_effect(spec, 0, one, 0)};
  le::pointwise_node log_sd;
  log_sd.kind = le::pointwise_node_kind::link;
  log_sd.input[0] = 1;
  log_sd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  spec.nodes = {log_sd};
  spec.param_value = {0, 2};
  le::break_point_term t;
  t.kind = r.kind;
  t.n_break_points = r.K;
  t.z = r.z;
  std::vector<int> kept{0};  // the effects that have a law
  for (int e = 1; e < D; ++e) {
    const bool fixed = common && e == 1;
    t.group_effect.push_back(fixed ? -1 : static_cast<int>(kept.size()));
    t.constants.push_back({e - 1, e, {}});
    if (!fixed) kept.push_back(e);
  }
  host_vector S;
  for (int i = 0; i < W; ++i)
    for (int j = 0; j <= i; ++j) S.push_back(r.S[at(kept[static_cast<std::size_t>(i)], kept[static_cast<std::size_t>(j)])]);
  using structure = lpd::unstructured_pdmat<lb::log_cholesky_bijector>;
  structure c;
  c.dim = W;
  c.b = lb::log_cholesky_bijector{W};
  host_vector u(S.size());
  c.params_from_matrix(S.data(), u.data());
  std::vector<int> source;
  for (std::size_t k = 0; k < S.size(); ++k) source.push_back(static_cast<int>(k));
  std::vector<std::vector<int>> blocks;
  for (int g = 0; g < G; ++g) {
    blocks.emplace_back();
    for (int e = 0; e < W; ++e) blocks.back().push_back(spec.n_global + g * W + e);
  }
  using law = ld::mvgaussian1_distrib<structure>;
  const auto effects = le::make_penalty_term(laplace::penalty::distrib_penalty<law>{law(c)}, blocks, source);
  u.insert(u.end(), r.m.begin(), r.m.end());
  u.push_back(std::log(r.sd));
  laplace::optimizers::optimizer_vector x("u", u.size());
  std::copy(u.begin(), u.end(), x.data());
  le::break_point_subjects_options o;
  o.route = route;
  o.n_points = 4096;
  auto model = std::make_unique<le::row_model>(le::build_row_model(spec, 2, 4));
  subjects s(*model, {t}, {effects}, std::vector<le::penalty_hyperparameter>(S.size()), o);
  return {std::move(model), std::move(s), x};
}

double value(problem& p) {
  p.s.place_points(p.u);
  return p.s.value(p.u);
}

struct errors {
  double mean = 0.0, covariance = 0.0;  // in standard deviations, and of the correlations
};
errors compare(const host_vector& mean, const host_vector& covariance, const host_vector& m, const host_vector& C) {
  errors e;
  const int D = static_cast<int>(m.size());
  for (int i = 0; i < D; ++i) {
    e.mean = std::max(e.mean, std::abs(mean[static_cast<std::size_t>(i)] - m[static_cast<std::size_t>(i)]) / std::sqrt(C[at(i, i)]));
    for (int j = 0; j <= i; ++j) e.covariance = std::max(e.covariance, std::abs(covariance[at(i, j)] - C[at(i, j)]) / std::sqrt(C[at(i, i)] * C[at(j, j)]));
  }
  return e;
}

// Smallest pivot of the Cholesky factor of the matrix scaled to unit diagonal; not positive when it is not positive definite.
double smallest_pivot(const host_vector& C) {
  int D = 0;
  while (D * (D + 1) / 2 < static_cast<int>(C.size())) ++D;
  host_vector L(C.size());
  double least = 1.0;
  for (int i = 0; i < D; ++i)
    for (int j = 0; j <= i; ++j) {
      double v = C[at(i, j)] / std::sqrt(C[at(i, i)] * C[at(j, j)]);
      for (int k = 0; k < j; ++k) v -= L[at(i, k)] * L[at(j, k)];
      if (i == j) least = std::min(least, v);
      L[at(i, j)] = i == j ? std::sqrt(v) : v / L[at(j, j)];
    }
  return least;
}

// The Gaussian law of the effects restricted to psi_1 <= psi_2: the difference d of the positions is a normal
// truncated at 0, and the effects are linear in d with a remainder that does not depend on it.
void restrict_to_order(const reference& r, host_vector& mean, host_vector& covariance) {
  mean = r.m, covariance = r.S;
  if (r.K == 1) return;
  const double s2 = r.S[at(2, 2)] + r.S[at(4, 4)] - 2.0 * r.S[at(2, 4)], a = (r.m[4] - r.m[2]) / std::sqrt(s2);
  const double l = std::exp(-0.5 * a * a - 0.918938533204672742) / laplace::math::Phi(a);
  const auto with_d = [&](int i) { return (r.S[at(i, 4)] - r.S[at(i, 2)]) / std::sqrt(s2); };
  for (int i = 0; i < 5; ++i) {
    mean[static_cast<std::size_t>(i)] += with_d(i) * l;
    for (int j = 0; j <= i; ++j) covariance[at(i, j)] -= with_d(i) * with_d(j) * l * (l + a);
  }
}
}  // namespace

TEST_CASE("break_point_subjects: the moments of the effects given the response" * doctest::skip(on_device)) {
  for (const reference& r : references())
    for (const auto route : {histories, points}) {
      CAPTURE(r.name);
      CAPTURE(static_cast<int>(route));
      problem p = make(r, route, 1);
      const double v = value(p);
      const auto o = p.s.effect_moments(p.u);
      REQUIRE(o.size() == 1);
      const errors e = compare(o[0].mean, o[0].covariance, r.mean, r.covariance);
      MESSAGE(r.name << std::string(route == points ? " points" : " histories") << ": log-density " << -v - r.log_density << ", mean " << e.mean
                     << ", covariance " << e.covariance << ", smallest pivot " << smallest_pivot(o[0].covariance) << " of "
                     << smallest_pivot(r.covariance) << ", share " << o[0].effective_share);
      const bool merged = route == histories && r.K == 2;
      CHECK(e.mean < (route == points ? 0.03 : merged ? 0.03 : 1e-7));
      CHECK(e.covariance < (route == points ? 0.06 : merged ? 0.04 : 1e-7));
      CHECK(smallest_pivot(o[0].covariance) > 0.0);
      CHECK(o[0].constant == r.m);
      CHECK(o[0].effective_share == p.s.reports()[0].effective_share);
      if (r.K == 2) {
        // The derivative of the whole log-likelihood has also that of the probability of the order, and gives a mean
        // moved by the restriction of the law: far from the right one.
        CHECK(std::exp(r.log_order) < 0.7);
        host_vector restricted, covariance, wrong = r.mean;
        restrict_to_order(r, restricted, covariance);
        for (std::size_t i = 0; i < wrong.size(); ++i) wrong[i] -= restricted[i] - r.m[i];
        MESSAGE("the whole log-likelihood would move the mean by " << compare(wrong, r.covariance, r.mean, r.covariance).mean);
        CHECK(compare(wrong, r.covariance, r.mean, r.covariance).mean > 0.3);
      }
    }
}

TEST_CASE("break_point_subjects: a subject without rows" * doctest::skip(on_device)) {
  for (const reference& r : references())
    for (const auto route : {histories, points}) {
      if (r.name.find("precise") != std::string::npos) continue;
      CAPTURE(r.name);
      CAPTURE(static_cast<int>(route));
      problem alone = make(r, route, 1), p = make(r, route, 3);
      const std::size_t A = p.u.size();
      const laplace::optimizers::optimizer_vector g1("g", A), g3("g", A);
      CHECK(value(p) == value(alone));
      CHECK(p.s.value_gradient(p.u, g3) == alone.s.value_gradient(alone.u, g1));
      for (std::size_t a = 0; a < A; ++a) CHECK(g3(a) == g1(a));
      const auto o = p.s.effect_moments(p.u);
      host_vector mean, covariance;
      restrict_to_order(r, mean, covariance);
      mean[0] -= r.m[0];  // without rows nothing says that the shared level enters through this effect
      for (int g : {1, 2}) {
        const auto& q = o[static_cast<std::size_t>(g)];
        CHECK(p.s.reports()[static_cast<std::size_t>(g)].log_density == 0.0);
        CHECK(p.s.reports()[static_cast<std::size_t>(g)].effective_share == 1.0);
        CHECK(q.constant[0] == 0.0);
        const errors e = compare(q.mean, q.covariance, mean, covariance);
        MESSAGE(r.name << std::string(route == points ? " points" : " histories") << ": without rows, mean " << e.mean << ", covariance " << e.covariance);
        CHECK(e.mean < (route == points ? 0.03 : r.K == 2 ? 0.005 : 1e-12));
        CHECK(e.covariance < (route == points ? 0.05 : r.K == 2 ? 0.005 : 1e-11));
      }
    }
}

TEST_CASE("break_point_subjects: moments with a change that is the same for every subject" * doctest::skip(on_device)) {
  const reference r = references()[0];
  problem a = make(r, histories, 1, true), b = make(r, points, 1, true);
  value(a), value(b);
  const auto x = a.s.effect_moments(a.u)[0], y = b.s.effect_moments(b.u)[0];
  for (const auto* q : {&x, &y}) {
    CHECK(q->mean[1] == r.m[1]);
    CHECK(q->covariance[at(0, 1)] == 0.0);
    CHECK(q->covariance[at(1, 1)] == 0.0);
    CHECK(q->covariance[at(1, 2)] == 0.0);
  }
  for (int i : {0, 2}) {
    const double sd = std::sqrt(x.covariance[at(i, i)]);
    CHECK(std::abs(x.mean[static_cast<std::size_t>(i)] - y.mean[static_cast<std::size_t>(i)]) < 0.02 * sd);
    CHECK(std::abs(y.covariance[at(i, i)] - x.covariance[at(i, i)]) < 0.05 * sd * sd);
  }
  const auto places = a.s.effects();
  REQUIRE(places.size() == 3);
  CHECK((places[0].column == 0 && places[0].term == -1 && places[0].effect == -1));
  CHECK((places[1].column == -1 && places[1].term == 0 && places[1].effect == 0));
  CHECK((places[2].column == 1 && places[2].term == 0 && places[2].effect == 1));
}

TEST_CASE("break_point_subjects: rows too precise for the nodes of the histories" * doctest::skip(on_device)) {
  reference r = references()[0];
  for (const double sd : {0.02, 1e-4}) {
    r.sd = sd;
    problem p = make(r, histories, 1);
    value(p);
    CHECK(p.s.reports()[0].effective_share == (sd > 1e-3 ? 1.0 : 0.0));
  }
  // Nodes chosen for less precise rows.
  r.sd = 0.5;
  problem p = make(r, histories, 1);
  value(p);
  p.u(p.u.size() - 1) = std::log(0.01);
  (void)p.s.value(p.u);
  CHECK(p.s.reports()[0].effective_share == 0.0);
}
