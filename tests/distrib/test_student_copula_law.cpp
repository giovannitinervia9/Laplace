// Law-level tests of the Student t copula: the multivariate Student t and the Gaussian copula as special
// cases, derivatives in y, support, starting values, simulation, and what the law does not have.
#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace student_copula_law_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using corr = lp::unstructured_corr_pdmat;
using t_part = ld::mvstudent_t1_distrib<corr>;
using t_copula = ld::elliptical_copula_distrib<t_part, ld::gaussian1_distrib, ld::gamma1_distrib>;
using gauss_copula =
    ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, ld::gamma1_distrib>;

static_assert(ld::multivariate_distrib<t_copula>);
static_assert(!ld::mv_unit_has_triples<t_copula>);
static_assert(!ld::mv_unit_admits_missing<t_copula>);
static_assert(!ld::mv_unit_has_expected_info<t_copula>);

struct outputs {
  double value;
  std::vector<double> d1, d2, c3, C, n;
};

template <class Law>
outputs evaluate(const Law& law, const std::vector<double>& y, const std::vector<double>& par,
                 const std::vector<double>& M, const std::vector<double>& xi, int A) {
  const ld::mv_unit_kernel<Law> kern(law);
  const int P = kern.param_size();
  outputs o{0.0, std::vector<double>(P), std::vector<double>(P * P), std::vector<double>(P),
            std::vector<double>(A * P * P), std::vector<double>(A * (A + 1) / 2)};
  std::vector<double> w(kern.scratch_size(4, A));
  auto u = kern.prepare(y.data(), par.data(), 4, A, w.data());
  o.value = kern.value(u);
  kern.d1(u, o.d1.data());
  kern.d2(u, o.d2.data());
  kern.set_directions(u, xi.data());
  kern.d3_contracted(u, M.data(), o.c3.data(), o.C.data());
  kern.d4_contracted(u, M.data(), o.n.data());
  return o;
}

// largest |a - b| over the largest |b|
double difference(const std::vector<double>& a, const std::vector<double>& b) {
  double e = 0.0, s = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    e = std::fmax(e, std::fabs(a[i] - b[i]));
    s = std::fmax(s, std::fabs(b[i]));
  }
  return e / s;
}

// K b' : rows of J (m x P) times a symmetric matrix over m
std::vector<double> pull(const std::vector<double>& J, const std::vector<double>& H, int m, int P) {
  std::vector<double> r(m * m, 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      for (int p = 0; p < P; ++p)
        for (int q = 0; q < P; ++q) r[i * m + j] += J[i * P + p] * H[p * P + q] * J[j * P + q];
  return r;
}

template <class Law>
void simulate(const Law& law, const std::vector<double>& par, int n, std::uint64_t seed, std::vector<double>& y) {
  const int d = law.dim(), ws = law.rng_scratch_size();
  Kokkos::View<double*, Kokkos::LayoutRight> p("par", par.size());
  Kokkos::View<double**, Kokkos::LayoutRight> yv("y", n, d), w("w", n, ws);
  auto hp = Kokkos::create_mirror_view(p);
  for (std::size_t i = 0; i < par.size(); ++i) hp(i) = par[i];
  Kokkos::deep_copy(p, hp);
  Kokkos::parallel_for(
      "student_copula_rng", n, KOKKOS_LAMBDA(int i) {
        law.rng(p.data(), seed, static_cast<std::uint64_t>(i), &yv(i, 0), &w(i, 0));
      });
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yv);
  y.assign(static_cast<std::size_t>(n) * d, 0.0);
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < d; ++k) y[static_cast<std::size_t>(i) * d + k] = h(i, k);
}

}  // namespace student_copula_law_test

using namespace student_copula_law_test;

TEST_CASE("Student copula law: Student t components with the same nu are the multivariate Student t") {
  using law_t = ld::elliptical_copula_distrib<t_part, ld::student_t1_distrib>;
  using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  constexpr int d = 3, m = 4;  // the directions in common: the locations and nu
  const corr s(d);
  const law_t law(s, {0, 0, 0});
  const ld::mvstudent_t1_distrib<log_chol> ref(log_chol{d});
  const std::vector<double> mu = {0.4, -1.1, 2.0}, sigma = {0.8, 1.7, 0.5}, eta = {0.6, -0.4, 0.9};
  const double nu = 3.7;
  std::vector<double> par;
  for (int k = 0; k < d; ++k) par.insert(par.end(), {mu[k], sigma[k], nu});
  par.insert(par.end(), eta.begin(), eta.end());
  par.push_back(nu);

  // log-Cholesky coordinates of D R D: rows of the factor of R times sigma
  const lp::log_cholesky_map<corr> map{s};
  std::vector<double> lam(map.table_size(0)), w(map.scratch_size(0));
  map.fill(eta.data(), 0, lam.data(), w.data());
  std::vector<double> ref_par = mu;
  for (int i = 0; i < d; ++i)
    for (int j = 0; j <= i; ++j) {
      const double v = lam[lp::packed_index(i, j)];
      ref_par.push_back(i == j ? v + std::log(sigma[i]) : v * sigma[i]);
    }
  ref_par.push_back(nu);

  const int P = static_cast<int>(par.size()), R = static_cast<int>(ref_par.size());
  std::vector<double> J(m * P, 0.0), Jr(m * R, 0.0);
  for (int k = 0; k < d; ++k) J[k * P + 3 * k] = J[d * P + 3 * k + 2] = Jr[k * R + k] = 1.0;
  J[d * P + P - 1] = Jr[d * R + R - 1] = 1.0;
  const std::vector<double> Mm = {1.0, 0.3, -0.2, 0.1, 0.3, 2.0, 0.5, -0.4, -0.2, 0.5, 1.5, 0.2, 0.1, -0.4, 0.2, 0.7};
  const auto push = [&](const std::vector<double>& B, int n) {
    std::vector<double> r(n * n, 0.0);
    for (int p = 0; p < n; ++p)
      for (int q = 0; q < n; ++q)
        for (int i = 0; i < m; ++i)
          for (int j = 0; j < m; ++j) r[p * n + q] += B[i * n + p] * Mm[i * m + j] * B[j * n + q];
    return r;
  };
  for (const std::vector<double>& y : {std::vector<double>{0.1, 0.5, 2.6}, std::vector<double>{9.0, -20.0, 2.1}}) {
    const outputs a = evaluate(law, y, par, push(J, P), J, m), b = evaluate(ref, y, ref_par, push(Jr, R), Jr, m);
    std::vector<double> ga(m, 0.0), gb(m, 0.0), ca(m, 0.0), cb(m, 0.0), Ca, Cb;
    for (int i = 0; i < m; ++i) {
      for (int p = 0; p < P; ++p) ga[i] += J[i * P + p] * a.d1[p], ca[i] += J[i * P + p] * a.c3[p];
      for (int p = 0; p < R; ++p) gb[i] += Jr[i * R + p] * b.d1[p], cb[i] += Jr[i * R + p] * b.c3[p];
      const auto pa = pull(J, std::vector<double>(&a.C[i * P * P], &a.C[i * P * P] + P * P), m, P);
      const auto pb = pull(Jr, std::vector<double>(&b.C[i * R * R], &b.C[i * R * R] + R * R), m, R);
      Ca.insert(Ca.end(), pa.begin(), pa.end());
      Cb.insert(Cb.end(), pb.begin(), pb.end());
    }
    const double e[6] = {std::fabs(a.value - b.value) / std::fabs(b.value), difference(ga, gb),
                         difference(pull(J, a.d2, m, P), pull(Jr, b.d2, m, R)), difference(ca, cb),
                         difference(Ca, Cb), difference(a.n, b.n)};
    const double bound[6] = {1e-15, 1e-14, 1e-14, 1e-12, 6e-13, 3e-12};
    for (int i = 0; i < 6; ++i) {
      INFO("output ", i, ": ", e[i]);
      CHECK(e[i] <= bound[i]);
    }
    MESSAGE("against the multivariate Student t: ", e[0], " ", e[1], " ", e[2], " ", e[3], " ", e[4], " ", e[5]);
  }
}

TEST_CASE("Student copula law: value and derivatives approach the Gaussian copula as 1/nu") {
  const corr s(3);
  const t_copula law(s, {0, 1, 0});
  const gauss_copula ref(s, {0, 1, 0});
  const std::vector<double> y = {0.9, 0.7, 3.1}, par = {0.2, 1.3, 1.8, 0.45, 2.0, 0.9, 0.35, -0.4, 0.25};
  const int R = static_cast<int>(par.size()), P = R + 1, A = 2;
  std::mt19937_64 gen(2026122501ULL);
  std::uniform_real_distribution<double> unif(-1.0, 1.0);
  std::vector<double> xr(A * R), xt(A * P, 0.0), Mr(R * R), Mt(P * P, 0.0);
  for (int p = 0; p < R; ++p) {
    for (int a = 0; a < A; ++a) xt[a * P + p] = xr[a * R + p] = unif(gen);
    for (int q = 0; q <= p; ++q) Mt[p * P + q] = Mt[q * P + p] = Mr[p * R + q] = Mr[q * R + p] = unif(gen);
  }
  const outputs g = evaluate(ref, y, par, Mr, xr, A);
  double e[2][6];
  for (int i = 0; i < 2; ++i) {
    std::vector<double> pt = par;
    pt.push_back(i == 0 ? 1e4 : 1e6);
    const outputs t = evaluate(law, y, pt, Mt, xt, A);
    // the entries without nu
    const auto cut = [&](const std::vector<double>& H, int blocks) {
      std::vector<double> r;
      for (int b = 0; b < blocks; ++b)
        for (int p = 0; p < R; ++p)
          for (int q = 0; q < R; ++q) r.push_back(H[(b * P + p) * P + q]);
      return r;
    };
    e[i][0] = std::fabs(t.value - g.value) / std::fabs(g.value);
    e[i][1] = difference(std::vector<double>(t.d1.begin(), t.d1.end() - 1), g.d1);
    e[i][2] = difference(cut(t.d2, 1), g.d2);
    e[i][3] = difference(std::vector<double>(t.c3.begin(), t.c3.end() - 1), g.c3);
    e[i][4] = difference(cut(t.C, A), g.C);
    e[i][5] = difference(t.n, g.n);
  }
  for (int k = 0; k < 6; ++k) {
    MESSAGE("output ", k, ", relative distance from the Gaussian copula: ", e[0][k], " at nu = 1e4, ", e[1][k],
            " at nu = 1e6");
    CHECK(e[1][k] <= 1e-4);
    CHECK(e[0][k] / e[1][k] == doctest::Approx(100.0).epsilon(0.02));
  }
}

TEST_CASE("Student copula law: derivatives in y, support, invalid nu") {
  const t_copula law(corr(2), {0, 1});
  std::vector<double> sw(law.state_size()), w(law.scratch_size()), g(law.param_size(0)), dy(2);
  const auto st = law.theta_state(nullptr, sw.data());
  const std::vector<double> y = {0.9, 0.7};
  std::vector<double> par = {0.2, 1.3, 1.8, 0.45, 0.6, 4.5};
  REQUIRE(law.param_size(0) == 6);
  CHECK(law.logpdf_dy_dk<1, 0>(st, y.data(), par.data(), nullptr, dy.data(), w.data()));
  for (int k = 0; k < 2; ++k) {
    double v[4];
    for (int i = 0; i < 4; ++i) {
      std::vector<double> x = y;
      x[k] += (i % 2 == 0 ? 1.0 : -1.0) * (i < 2 ? 1e-3 : 5e-4);
      v[i] = law.logpdf(st, x.data(), par.data());
    }
    const double fd = (4.0 * (v[2] - v[3]) / 1e-3 - (v[0] - v[1]) / 2e-3) / 3.0;
    CHECK(std::fabs(dy[k] - fd) <= 1e-9 * std::fmax(1.0, std::fabs(fd)));
  }
  // scores beyond the double range: finite value and derivatives, in y too
  par[5] = 0.5;
  const double far[2] = {0.2 - 37.3 * 1.3, 500.0};
  CHECK(std::isfinite(law.logpdf(st, far, par.data())));
  CHECK(!std::isfinite(ld::distrib_student_score(ld::gaussian1_distrib{0.2, 1.3}, far[0], 0.5)));
  law.logpdf_dy_dk<1, 0>(st, far, par.data(), nullptr, dy.data(), w.data());
  const double yp = far[0] + 1e-3, ym = far[0] - 1e-3;
  const double up[2] = {yp, far[1]}, um[2] = {ym, far[1]};
  const double fd = (law.logpdf(st, up, par.data()) - law.logpdf(st, um, par.data())) / 2e-3;
  CHECK(std::fabs(dy[0] - fd) <= 1e-6 * std::fabs(fd));
  // outside the support, and nu outside (0, infinity)
  const double outside[2] = {0.5, -1.0};
  CHECK(law.logpdf(st, outside, par.data()) == -ld::distrib_infinity);
  CHECK(law.logpdf_dk<0, 1>(st, outside, par.data(), nullptr, g.data(), w.data()));
  for (double v : g) CHECK(std::isnan(v));
  par[5] = -1.0;
  CHECK(law.logpdf(st, y.data(), par.data()) == -ld::distrib_infinity);
}

TEST_CASE("Student copula law: start and simulation") {
  const t_copula law(corr(2), {0, 1});
  const std::vector<double> par = {0.2, 1.3, 1.8, 0.45, 0.7, 4.0};
  const int n = 200000;
  std::vector<double> y;
  simulate(law, par, n, 2026122502ULL, y);

  std::vector<double> start(6);
  law.start_value(y.data(), 1000, start.data());
  CHECK(start[4] == 0.0);
  CHECK(start[5] == 5.0);

  // each component has its own law: mean of F and of F^2; Kendall's tau is 2 / pi asin(rho) for any nu; both
  // values below their 1 per cent quantiles: the lower tail, against the integral of the t density of the scores
  const ld::gaussian1_distrib a{0.2, 1.3};
  const ld::gamma1_distrib b{1.8, 0.45};
  double u1 = 0.0, u2 = 0.0, v1 = 0.0, v2 = 0.0, tau = 0.0, low = 0.0;
  for (int i = 0; i < n; ++i) {
    const double u = std::exp(ld::distrib_log_cdf(a, y[2 * i])), v = std::exp(ld::distrib_log_cdf(b, y[2 * i + 1]));
    u1 += u, u2 += u * u, v1 += v, v2 += v * v;
    low += u < 0.01 && v < 0.01;
    if (i % 2 == 1) tau += (y[2 * i] - y[2 * i - 2]) * (y[2 * i + 1] - y[2 * i - 1]) > 0.0 ? 1.0 : -1.0;
  }
  const double se = std::sqrt(1.0 / 12.0 / n), se2 = std::sqrt(4.0 / 45.0 / n);
  CHECK(std::fabs(u1 / n - 0.5) <= 4.0 * se);
  CHECK(std::fabs(v1 / n - 0.5) <= 4.0 * se);
  CHECK(std::fabs(u2 / n - 1.0 / 3.0) <= 4.0 * se2);
  CHECK(std::fabs(v2 / n - 1.0 / 3.0) <= 4.0 * se2);
  const double tau_ref = 2.0 / std::acos(-1.0) * std::asin(std::tanh(0.7));
  CHECK(std::fabs(tau / (n / 2) - tau_ref) <= 4.0 / std::sqrt(n / 2.0));
  const double low_ref = 0.00353163335925;  // P(T_1 < q, T_2 < q), q = T_4^-1(0.01), rho = tanh(0.7)
  CHECK(std::fabs(low / n - low_ref) <= 4.0 * std::sqrt(low_ref / n));
}
