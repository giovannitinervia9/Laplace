// Weighted points of one subject with random break-points: the mixture as a density, the value against merged
// histories (Gaussian effects) and against mpmath (gamma and normal effects, one
// or two predictors, tools/reference/engine_break_point_effects.py),
// the gradient at fixed points against differences.

#include <laplace/bijector/coupled.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/break_point_weighted_points.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

namespace weighted_points_test {

using host_vector = std::vector<double>;
using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using g1 = ld::gaussian1_distrib;
using ga = ld::gamma1_distrib;
// Level, slope, then (difference, position) for each break-point.
using law_normal = lpen::normal_score_penalty<coupling, g1, g1, g1, g1>;
using law_normal4 = lpen::normal_score_penalty<coupling, g1, g1, g1, g1, g1, g1, g1, g1, g1, g1>;
using law_mixed = lpen::normal_score_penalty<coupling, g1, g1, ga, ga, ga, ga>;

struct poisson_rows {
  const double* y;
  LAPLACE_HD double operator()(int j, const double* eta, double* d) const {
    const double mu = Kokkos::exp(eta[0]);
    if (d != nullptr) {
      d[0] = y[j] - mu;
      d[1] = -mu;
    }
    return ld::poisson_distrib{mu}.logpmf(y[j]);
  }
};

struct gaussian_rows {
  const double* y;
  double variance;
  LAPLACE_HD double operator()(int j, const double* eta, double* d) const {
    const double r = y[j] - eta[0];
    if (d != nullptr) {
      d[0] = r / variance;
      d[1] = -1.0 / variance;
    }
    return -0.5 * (r * r / variance + Kokkos::log(2.0 * Kokkos::numbers::pi * variance));
  }
};

// Predictors: the mean and the logarithm of the standard deviation.
struct gaussian_scale_rows {
  const double* y;
  LAPLACE_HD double operator()(int j, const double* eta, double* d) const {
    const double r = y[j] - eta[0], e = Kokkos::exp(-2.0 * eta[1]);
    if (d != nullptr) {
      d[0] = r * e;
      d[1] = r * r * e - 1.0;
      d[2] = -e;
      d[3] = -2.0 * r * e;
      d[4] = -2.0 * r * r * e;
    }
    return -0.5 * (r * r * e + Kokkos::log(2.0 * Kokkos::numbers::pi)) - eta[1];
  }
};

struct subject {
  le::break_point_design s;
  std::vector<le::break_point_set> sets;
  std::vector<int> effect_predictor;
  host_vector z, x, offset, shift, y;
  void link() {
    s.n_rows = static_cast<int>(z.size());
    for (auto& t : sets) t.z = z.data();
    s.n_sets = static_cast<int>(sets.size());
    s.sets = sets.data();
    s.effect_predictor = effect_predictor.empty() ? nullptr : effect_predictor.data();
    s.x = x.data();
    s.offset = offset.data();
    s.shift = shift.data();
  }
};

subject make_subject(le::break_point_kind kind, int K, int n, int seed = 0) {
  subject c;
  c.sets = {{kind, K, 0, nullptr}};
  c.s.n_effects = 2;
  std::mt19937_64 gen(17 + K + 100 * seed);
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  for (int j = 0; j < n; ++j) c.z.push_back(3.0 * (K + 1) * uniform());
  std::sort(c.z.begin(), c.z.end());
  for (int j = 0; j < n; ++j) {
    const double t = c.z[j] - 1.5 * (K + 1);
    c.x.push_back(1.0);
    c.x.push_back(t);
    c.offset.push_back(0.3);
    double eta = 1.0 + 0.1 * t;
    for (int k = 0; k < K; ++k) eta += 0.6 * std::max(c.z[j] - 3.0 * (k + 1), 0.0);
    c.y.push_back(std::floor(std::exp(std::min(eta, 3.0)) * (0.5 + uniform())));
  }
  c.shift.assign(static_cast<std::size_t>(2 + 2 * K), 0.0);
  c.link();
  return c;
}

double predictor(const le::break_point_design& s, const host_vector& u, int j) {
  double eta = 0.0;
  le::break_point_predictors(s, u.data(), j, &eta);
  return eta;
}

struct placed {
  host_vector u, log_g;
  le::weighted_points_fit_result fit;
};

template <class Rows, class P>
placed place(const subject& c, const Rows& rows, const P& law, const host_vector& theta, const bool* positive,
             const host_vector& centre, const host_vector& sd, int n_points, std::uint64_t seed) {
  const int D = c.s.dim(), K = c.s.n_positions();
  le::weighted_points_options o;
  o.n_draws = 256;
  host_vector state(static_cast<std::size_t>(law.state_size() + law.scratch_size()));
  const auto st = law.theta_state(theta.data(), state.data());
  host_vector mixture(static_cast<std::size_t>(le::weighted_points_mixture_capacity(o) *
                                               le::weighted_points_component_size(K)));
  const std::size_t n_work = le::break_point_place_work_size(c.s, law, o);
  host_vector work(n_work + 8, 12345.0);
  placed p;
  p.u.resize(static_cast<std::size_t>(n_points) * D);
  p.log_g.resize(static_cast<std::size_t>(n_points));
  p.fit = le::break_point_place_points(c.s, rows, law, st, positive, centre.data(), sd.data(), o, seed, 0,
                                       mixture.data(), n_points, p.u.data(), p.log_g.data(), work.data());
  for (int i = 0; i < 8; ++i) CHECK(work[n_work + static_cast<std::size_t>(i)] == 12345.0);
  return p;
}

template <class Rows, class P>
le::break_point_points_result evaluate(const subject& c, const Rows& rows, const P& law, const host_vector& theta,
                                       const placed& p, double* d_offset, double* d_shift, double* d_theta) {
  host_vector state(static_cast<std::size_t>(law.state_size() + law.scratch_size()));
  const auto st = law.theta_state(theta.data(), state.data());
  const int N = static_cast<int>(p.log_g.size());
  host_vector work(le::break_point_points_work_size(c.s, law, N));
  return le::break_point_points_log_density(c.s, rows, law, st, N, p.u.data(), p.log_g.data(), d_offset, d_shift,
                                            d_theta, work.data());
}

// Largest difference between the gradient and the differences of the value, relative to the largest derivative.
template <class Rows, class P>
double gradient_error(subject& c, const Rows& rows, const P& law, host_vector theta, const placed& p) {
  host_vector go(c.offset.size()), gs(static_cast<std::size_t>(c.s.dim())), gt(theta.size());
  const auto v = evaluate(c, rows, law, theta, p, go.data(), gs.data(), gt.data());
  CHECK(v.log_density == evaluate(c, rows, law, theta, p, nullptr, nullptr, nullptr).log_density);
  double w = 0.0;
  const auto compare = [&](host_vector& q, const host_vector& g, double h) {
    double top = 0.0;
    for (const double a : g) top = std::max(top, std::abs(a));
    for (std::size_t i = 0; i < q.size(); ++i) {
      const double keep = q[i];
      const auto at = [&](double t) {
        q[i] = keep + t;
        return evaluate(c, rows, law, theta, p, nullptr, nullptr, nullptr).log_density;
      };
      const double d = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
      q[i] = keep;
      w = std::max(w, std::abs(d - g[i]) / top);
    }
  };
  compare(c.offset, go, 1e-3);
  compare(c.shift, gs, 1e-4);
  compare(theta, gt, 1e-4);
  return w;
}

struct reference_case {
  std::string name;
  subject c;
  host_vector theta;
  double log_density = 0.0;
};

std::vector<reference_case> read_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_effects.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<reference_case> out;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f;
    std::vector<std::string> cols;
    while (std::getline(ss, f, ',')) cols.push_back(f);
    reference_case r;
    r.name = cols.at(0);
    r.c.sets = {{static_cast<le::break_point_kind>(std::stoi(cols.at(1))), std::stoi(cols.at(2)), 0, nullptr}};
    const int n = std::stoi(cols.at(3)), nt = std::stoi(cols.at(4));
    REQUIRE(cols.size() == static_cast<std::size_t>(7 + 2 * n + nt));
    std::size_t at = 5;
    const auto next = [&]() { return std::strtod(cols[at++].c_str(), nullptr); };
    for (int j = 0; j < n; ++j) r.c.z.push_back(next());
    for (int j = 0; j < n; ++j) r.c.y.push_back(next());
    const double offset = next();
    if (r.name == "level_and_scale_slope") {
      r.c.s.n_effects = 1;
      r.c.x.assign(static_cast<std::size_t>(n), 1.0);
      r.c.effect_predictor = {0};
      r.c.sets[0].predictor = 1;
    } else if (r.name == "jump_and_scale_slope") {
      r.c.sets.push_back({le::break_point_kind::slope, 1, 1, nullptr});
    }
    r.c.s.n_predictors = r.name.find("scale") == std::string::npos ? 1 : 2;
    r.c.offset.assign(static_cast<std::size_t>(n * r.c.s.n_predictors), offset);
    for (int j = 0; j < nt; ++j) r.theta.push_back(next());
    r.log_density = next();
    r.c.link();
    r.c.shift.assign(static_cast<std::size_t>(r.c.s.dim()), 0.0);
    out.push_back(r);
  }
  REQUIRE(out.size() == 6);
  return out;
}

struct errors {
  double value = 0.0, gradient = 0.0;
};

// Gamma effects on the logarithmic scale.
template <class Rows, class P>
errors against_reference(reference_case r, const P& law, const bool* positive) {
  r.c.link();
  REQUIRE(law.theta_size() == static_cast<int>(r.theta.size()));
  const Rows rows{r.c.y.data()};
  host_vector centre, sd;
  for (int i = 0; i < r.c.s.dim(); ++i) {
    const double m = r.theta[static_cast<std::size_t>(2 * i)], v = r.theta[static_cast<std::size_t>(2 * i + 1)];
    centre.push_back(positive[i] ? std::log(m) : m);
    sd.push_back(1.3 * (positive[i] ? std::sqrt(v) : v));
  }
  const placed p = place(r.c, rows, law, r.theta, positive, centre, sd, 1 << 15, 21);
  const auto v = evaluate(r.c, rows, law, r.theta, p, nullptr, nullptr, nullptr);
  const placed few = place(r.c, rows, law, r.theta, positive, centre, sd, 256, 22);
  errors e{std::abs(v.log_density - r.log_density), gradient_error(r.c, rows, law, r.theta, few)};
  MESSAGE("MEASURE reference " << r.name << " points - exact " << v.log_density - r.log_density << " share "
                               << v.effective_share << " gradient " << e.gradient);
  return e;
}

// Difference between the points and the merged histories, Gaussian effects and rows, K break-points.
template <class P>
double against_histories(const P& law, le::break_point_kind kind, int K, int n, int n_points, int n_normals, bool simulated) {
  subject c = make_subject(kind, K, n);
  const int D = c.s.dim();
  host_vector theta{0.0, 0.7, 0.0, 0.2}, sd{0.8, 0.25};
  c.shift = {1.0, 0.1};
  for (int k = 0; k < K; ++k) {
    theta.insert(theta.end(), {0.0, 0.5, 0.0, 0.6});
    sd.insert(sd.end(), {0.6, 0.7});
    c.shift.insert(c.shift.end(), {k % 2 == 0 ? 0.8 : -0.8, 3.0 * (k + 1) + 0.2});
  }
  theta.push_back(0.4);
  c.link();
  if (simulated) {  // rows near the predictor at effects close to the centre of their law
    std::mt19937_64 gen(5);
    const auto normal = [&]() { return laplace::math::Phi_inv((static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53); };
    host_vector u = c.shift;
    for (int i = 0; i < D; ++i) u[static_cast<std::size_t>(i)] += 0.7 * theta[static_cast<std::size_t>(2 * i + 1)] * normal();
    for (int j = 0; j < n; ++j)
      c.y[static_cast<std::size_t>(j)] = predictor(c.s, u, j) + std::sqrt(1.5) * normal();
  }
  REQUIRE(law.theta_size() == static_cast<int>(theta.size()));
  const bool positive[10] = {};
  const gaussian_rows rows{c.y.data(), 1.5};
  const placed p = place(c, rows, law, theta, positive, c.shift, sd, n_points, 3);
  const auto v = evaluate(c, rows, law, theta, p, nullptr, nullptr, nullptr);
  // The covariance of the effects from the law itself: the inverse of the second derivatives of the penalty.
  host_vector state(static_cast<std::size_t>(law.state_size() + 2 * law.scratch_size()));
  const auto st = law.theta_state(theta.data(), state.data());
  host_vector w(static_cast<std::size_t>(law.scratch_size())), h(static_cast<std::size_t>(D * (D + 1) / 2)), zero(static_cast<std::size_t>(D), 0.0);
  REQUIRE(law.template value_dbeta_dk<2, 0>(st, zero.data(), nullptr, h.data(), w.data()));
  std::vector<host_vector> a(static_cast<std::size_t>(D), host_vector(static_cast<std::size_t>(2 * D), 0.0));
  for (int i = 0; i < D; ++i) {
    for (int j = 0; j < D; ++j) a[i][j] = h[static_cast<std::size_t>(std::max(i, j) * (std::max(i, j) + 1) / 2 + std::min(i, j))];
    a[i][D + i] = 1.0;
  }
  for (int i = 0; i < D; ++i) {
    const double d = a[i][i];
    for (double& q : a[i]) q /= d;
    for (int k = 0; k < D; ++k) {
      if (k == i) continue;
      const double f = a[k][i];
      for (int j = 0; j < 2 * D; ++j) a[k][j] -= f * a[i][j];
    }
  }
  host_vector cov;
  for (int i = 0; i < D; ++i)
    for (int j = 0; j <= i; ++j) cov.push_back(a[i][D + j]);
  host_vector variance(c.z.size(), 1.5), y = c.y;
  for (double& q : y) q -= 0.3;
  le::break_point_subject b;
  b.kind = kind;
  b.n_break_points = K;
  b.n_rows = c.s.n_rows;
  b.z0 = 1.5 * (K + 1);
  b.z = c.z.data();
  b.y = y.data();
  b.variance = variance.data();
  b.mean = c.shift.data();
  b.covariance = cov.data();
  const double lo = 3.2 - 7.0 * 0.6, hi = 3.0 * K + 0.2 + 7.0 * 0.6, width = K == 1 ? 0.1 : 0.5;
  const int m = K == 1 ? 6 : 4;
  const int q = le::break_point_node_count(c.z.data(), b.n_rows, lo, hi, width, m);
  host_vector nx(static_cast<std::size_t>(q)), nl(static_cast<std::size_t>(q));
  std::vector<int> ni(static_cast<std::size_t>(q));
  le::break_point_make_nodes(c.z.data(), b.n_rows, lo, hi, width, m, nx.data(), nl.data(), ni.data());
  const le::break_point_nodes nodes{q, nx.data(), nl.data(), ni.data()};
  host_vector hw(le::break_point_histories_work_size(kind, K, q, n_normals));
  std::vector<int> index(le::break_point_histories_index_size(q));
  const double exact = le::break_point_histories_log_density(b, nodes, n_normals, hw.data(), index.data());
  MESSAGE("MEASURE K " << K << " kind " << static_cast<int>(kind) << " nodes " << q << " histories " << exact << " points - histories "
                       << v.log_density - exact << " share " << v.effective_share << " rounds " << p.fit.rounds);
  return std::abs(v.log_density - exact);
}

}  // namespace weighted_points_test

using namespace weighted_points_test;

TEST_CASE("break_point_weighted_points: the draws have the density that is returned") {
  // The mean of f / g over the points is the integral of f, here a normal density in three dimensions.
  const le::weighted_points_options o;
  constexpr int D = 3;
  const double mean[D] = {0.5, -1.0, 2.0}, sd[D] = {2.0, 2.0, 2.0};
  host_vector start(static_cast<std::size_t>(le::weighted_points_component_size(D)));
  le::weighted_points_start(D, mean, sd, o.dof, start.data());
  const auto log_f = [](const double* x) {
    const double a = x[0] - 1.0, b = (x[1] - 0.8 * a) / 0.6, c = x[2] / 0.5;
    return -0.5 * (a * a + b * b + c * c) - std::log(0.3) - 1.5 * std::log(2.0 * Kokkos::numbers::pi);
  };
  host_vector mixture(static_cast<std::size_t>(le::weighted_points_mixture_capacity(o)) * start.size());
  host_vector work(le::weighted_points_fit_work_size(o, D));
  const auto fit = le::weighted_points_fit(o, D, log_f, start.data(), 5, 0, mixture.data(), work.data());
  CHECK(fit.power == 1.0);
  constexpr int N = 1 << 16;
  host_vector x(static_cast<std::size_t>(N) * D), lg(N), e(D);
  double share = 0.0, worst = 0.0;
  for (const int n_components : {0, fit.n_components}) {
    le::weighted_points_draw(o, D, start.data(), mixture.data(), n_components, 9, N, x.data(), lg.data(), e.data());
    double s = 0.0, m = 0.0, s2 = 0.0;
    for (int r = 0; r < N; ++r) {
      const double w = std::exp(log_f(&x[static_cast<std::size_t>(r) * D]) - lg[r]);
      s += w;
      s2 += w * w;
      m += w * x[static_cast<std::size_t>(r) * D + 1];
    }
    share = s * s / (N * s2);
    worst = std::max({worst, std::abs(s / N - 1.0), std::abs(m / N)});
    MESSAGE("MEASURE components " << n_components << " integral - 1 " << s / N - 1.0 << " mean " << m / N << " share "
                                  << s * s / (N * s2));
  }
  CHECK(worst < 2.5e-2);
  CHECK(share > 0.8);
}

TEST_CASE("break_point_weighted_points: normal effects and Gaussian rows against merged histories") {
  const g1 g{0, 1};
  const law_normal law(coupling(lpd::ar1_pdmat(4)), g, g, g, g);
  const law_normal4 law4(coupling(lpd::ar1_pdmat(10)), g, g, g, g, g, g, g, g, g, g);
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump}) {
    CHECK(against_histories(law, kind, 1, 8, 1 << 15, 1, false) < 6e-3);
    // Four break-points: the merging of the histories has an error of its own.
    CHECK(against_histories(law4, kind, 4, 20, 1 << 13, 8, true) < 6e-3);
  }
}

TEST_CASE("break_point_weighted_points: gamma and normal effects against mpmath, and the gradient") {
  const auto cases = read_reference();
  const bool both[3] = {true, false, true}, all[4] = {true, true, true, true};
  const lpen::normal_score_penalty<coupling, ga, ga> law1(coupling(lpd::ar1_pdmat(2)), ga{1, 1}, ga{1, 1});
  const lpen::normal_score_penalty<coupling, ga, g1, ga> law3(coupling(lpd::ar1_pdmat(3)), ga{1, 1}, g1{0, 1}, ga{1, 1});
  const lpen::normal_score_penalty<coupling, ga, ga, ga, ga> law2(coupling(lpd::ar1_pdmat(4)), ga{1, 1}, ga{1, 1},
                                                                 ga{1, 1}, ga{1, 1});
  const lpen::normal_score_penalty<coupling, g1, ga, ga> level(coupling(lpd::ar1_pdmat(3)), g1{0, 1}, ga{1, 1}, ga{1, 1});
  const bool all_but_first[3] = {false, true, true};
  for (const errors e : {against_reference<poisson_rows>(cases[0], law1, all),
                         against_reference<poisson_rows>(cases[1], law1, all),
                         against_reference<poisson_rows>(cases[2], law3, both),
                         against_reference<poisson_rows>(cases[3], law2, all),
                         against_reference<gaussian_scale_rows>(cases[4], level, all_but_first),
                         against_reference<gaussian_scale_rows>(cases[5], law2, all)}) {
    // 7.5e-3 to 1.1e-2 when the positions and the other effects are drawn from separate recurrences.
    CHECK(e.value < 4e-3);
    CHECK(e.gradient < 1e-10);
  }
}

TEST_CASE("break_point_weighted_points: gradient with a level and a slope of the subject, two break-points") {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump}) {
    subject c = make_subject(kind, 2, 12);
    c.link();
    const law_mixed law(coupling(lpd::ar1_pdmat(6)), g1{0, 1}, g1{0, 1}, ga{1, 1}, ga{1, 1}, ga{1, 1}, ga{1, 1});
    const host_vector theta{1.0, 0.5, 0.1, 0.1, 0.6, 0.3, 3.0, 0.05, 0.6, 0.3, 6.0, 0.02, 0.4};
    const bool positive[6] = {false, false, true, true, true, true};
    const poisson_rows rows{c.y.data()};
    const host_vector centre{1.0, 0.1, std::log(0.6), std::log(3.0), std::log(0.6), std::log(6.0)};
    const host_vector sd{0.8, 0.2, 0.8, 0.4, 0.8, 0.3};
    const placed p = place(c, rows, law, theta, positive, centre, sd, 512, 11);
    CHECK(p.fit.power == 1.0);
    const double e = gradient_error(c, rows, law, theta, p);
    MESSAGE("MEASURE gradient K 2 kind " << static_cast<int>(kind) << " " << e);
    CHECK(e < 2e-9);
  }
}
