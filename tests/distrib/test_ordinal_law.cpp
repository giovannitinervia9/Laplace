// Tests of ordinal_distrib: mpmath references (distrib_ordinal.csv),
// binomial and sequential identities, start_value, reverse and order
// symmetries, outside-domain behavior, rng, and adjacent-logit vs multinomial.
#include <doctest/doctest.h>

#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/ordinal.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace ordinal_law_test {

namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lo = laplace::distrib::detail_ordinal;
using bmap = lb::scalar_bijector_map;
using comp_t = ld::ordinal_comparison;

static_assert(ld::multivariate_distrib<ld::ordinal_distrib>);
static_assert(ld::ordinal_distrib::kind == ld::distrib_kind::discrete);

constexpr const char* comp_names[3] = {"cumulative", "adjacent", "sequential"};
constexpr comp_t comp_vals[3] = {comp_t::cumulative, comp_t::adjacent, comp_t::sequential};
constexpr const char* link_names[5] = {"logit", "probit", "cauchit", "cloglog", "loglog"};
constexpr bmap link_vals[5] = {bmap::logit, bmap::probit, bmap::cauchit, bmap::cloglog, bmap::loglog};

// Bounds in units of 2^-52 by comparison (0..2) and output (logp, prob, cum, info).
constexpr double bound_law[3][4] = {
    {3.0, 4.0, 7.0, 10.0},
    {3.0, 5.0, 6.0, 7.0},
    {3.0, 4.0, 7.0, 10.0},
};

struct RefCase {
  int comp_idx = 0;
  int link_idx = 0;
  bool reverse = false;
  int K = 0;
  std::vector<double> eta;
  std::vector<double> logp;
  std::vector<double> lower;
  std::vector<double> upper;
  std::vector<double> info;
};

inline std::vector<double> hex_list(const std::string& s) {
  std::vector<double> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ';')) out.push_back(std::strtod(tok.c_str(), nullptr));
  return out;
}

inline int find_in(const char* const* arr, int n, const std::string& s) {
  for (int i = 0; i < n; ++i) {
    if (s == arr[i]) return i;
  }
  return -1;
}

inline std::vector<RefCase> read_ref_cases(const std::string& path) {
  std::ifstream in(path);
  REQUIRE(in.good());
  std::string line;
  std::vector<RefCase> out;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    REQUIRE(f.size() == 7);

    std::vector<std::string> fp;
    std::stringstream fs(f[0]);
    while (std::getline(fs, tok, ':')) fp.push_back(tok);
    REQUIRE(fp.size() == 3);

    RefCase rc;
    rc.comp_idx = find_in(comp_names, 3, fp[0]);
    rc.link_idx = find_in(link_names, 5, fp[1]);
    rc.reverse = std::atoi(fp[2].c_str()) != 0;
    REQUIRE(rc.comp_idx >= 0);
    REQUIRE(rc.link_idx >= 0);
    rc.K = std::atoi(f[1].c_str());
    rc.eta = hex_list(f[2]);
    rc.logp = hex_list(f[3]);
    rc.lower = hex_list(f[4]);
    rc.upper = hex_list(f[5]);
    rc.info = hex_list(f[6]);
    out.push_back(std::move(rc));
  }
  return out;
}

void eval_ref_cases(const std::vector<RefCase>& cases, std::vector<std::vector<double>>& got_logp,
                    std::vector<std::vector<double>>& got_prob, std::vector<std::vector<double>>& got_lower,
                    std::vector<std::vector<double>>& got_upper, std::vector<std::vector<double>>& got_info) {
  const int m = int(cases.size());
  int max_K = 2;
  for (const auto& c : cases) {
    if (c.K > max_K) max_K = c.K;
  }
  const int max_P = max_K - 1;
  const int max_info = max_P * (max_P + 1) / 2;
  const int max_ws = ld::ordinal_distrib(max_K, comp_t::adjacent, bmap::logit, false, 1.0).scratch_size();

  Kokkos::View<int* [4], Kokkos::LayoutRight> meta("meta", m);
  Kokkos::View<double**, Kokkos::LayoutRight> eta_v("eta", m, max_P);
  Kokkos::View<double**, Kokkos::LayoutRight> logp_v("logp", m, max_K);
  Kokkos::View<double**, Kokkos::LayoutRight> prob_v("prob", m, max_K);
  Kokkos::View<double**, Kokkos::LayoutRight> lo_v("lower", m, max_P);
  Kokkos::View<double**, Kokkos::LayoutRight> up_v("upper", m, max_P);
  Kokkos::View<double**, Kokkos::LayoutRight> info_v("info", m, max_info);
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", m, max_ws);

  auto hm = Kokkos::create_mirror_view(meta);
  auto he = Kokkos::create_mirror_view(eta_v);
  for (int i = 0; i < m; ++i) {
    hm(i, 0) = cases[i].comp_idx;
    hm(i, 1) = cases[i].link_idx;
    hm(i, 2) = cases[i].reverse ? 1 : 0;
    hm(i, 3) = cases[i].K;
    for (int k = 0; k < cases[i].K - 1; ++k) he(i, k) = cases[i].eta[k];
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(eta_v, he);

  Kokkos::parallel_for(
      "ordinal_law_ref", m, KOKKOS_LAMBDA(int i) {
        const int ci = meta(i, 0);
        const int li = meta(i, 1);
        const bool rev = meta(i, 2) != 0;
        const int K = meta(i, 3);
        const comp_t comp = ci == 0 ? comp_t::cumulative : ci == 1 ? comp_t::adjacent : comp_t::sequential;
        const bmap link = li == 0 ? bmap::logit : li == 1 ? bmap::probit : li == 2 ? bmap::cauchit
                          : li == 3 ? bmap::cloglog : bmap::loglog;
        const ld::ordinal_distrib law(K, comp, link, rev, 1.0);
        const auto core = law.core();
        const double* x = &eta_v(i, 0);
        for (int j = 0; j < K; ++j) logp_v(i, j) = core.log_probability(x, j);
        law.probabilities(x, &prob_v(i, 0));
        for (int k = 1; k < K; ++k) {
          double lo_val = 0.0, up_val = 0.0;
          law.cumulative_probabilities(x, k, lo_val, up_val);
          lo_v(i, k - 1) = lo_val;
          up_v(i, k - 1) = up_val;
        }
        const auto st = law.theta_state(nullptr, nullptr);
        law.template expected_info_dk<0, 0>(st, 0, 0, nullptr, x, nullptr, &info_v(i, 0), &work(i, 0));
      });
  Kokkos::fence();

  auto hlp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), logp_v);
  auto hpr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), prob_v);
  auto hlo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lo_v);
  auto hup = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), up_v);
  auto hif = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), info_v);

  got_logp.resize(m);
  got_prob.resize(m);
  got_lower.resize(m);
  got_upper.resize(m);
  got_info.resize(m);
  for (int i = 0; i < m; ++i) {
    const int K = cases[i].K;
    const int P = K - 1;
    const int ni = P * (P + 1) / 2;
    got_logp[i].resize(K);
    got_prob[i].resize(K);
    got_lower[i].resize(P);
    got_upper[i].resize(P);
    got_info[i].resize(ni);
    for (int j = 0; j < K; ++j) {
      got_logp[i][j] = hlp(i, j);
      got_prob[i][j] = hpr(i, j);
    }
    for (int k = 0; k < P; ++k) {
      got_lower[i][k] = hlo(i, k);
      got_upper[i][k] = hup(i, k);
    }
    for (int q = 0; q < ni; ++q) got_info[i][q] = hif(i, q);
  }
}

void draw_rng_batch(const ld::ordinal_distrib& law, const std::vector<double>& eta, int n_draws, std::uint64_t seed,
                    std::vector<double>& draws_flat) {
  const int K = law.categories;
  const int P = K - 1;
  Kokkos::View<double*, Kokkos::LayoutRight> eta_v("eta", P);
  Kokkos::View<double**, Kokkos::LayoutRight> y_v("y", n_draws, K);
  auto he = Kokkos::create_mirror_view(eta_v);
  for (int k = 0; k < P; ++k) he(k) = eta[k];
  Kokkos::deep_copy(eta_v, he);

  Kokkos::parallel_for(
      "ordinal_rng_batch", n_draws, KOKKOS_LAMBDA(int i) {
        const auto st = law.theta_state(nullptr, nullptr);
        law.rng(st, eta_v.data(), seed, static_cast<std::uint64_t>(i), &y_v(i, 0));
      });
  Kokkos::fence();

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_v);
  draws_flat.resize(std::size_t(n_draws) * K);
  for (int i = 0; i < n_draws; ++i) {
    for (int j = 0; j < K; ++j) draws_flat[std::size_t(i) * K + j] = hy(i, j);
  }
}

inline double normwise_ulp(const double* got, const double* ref, int count) {
  constexpr double eps = 0x1p-52;
  double max_ref = 0.0;
  double max_diff = 0.0;
  for (int i = 0; i < count; ++i) {
    const double r = std::fabs(ref[i]);
    const double d = std::fabs(got[i] - ref[i]);
    if (!(d >= 0.0)) return INFINITY;
    if (r > max_ref) max_ref = r;
    if (d > max_diff) max_diff = d;
  }
  const double sc = max_ref > 0.0 ? max_ref : 1.0;
  return (max_diff / sc) / eps;
}

inline bmap mirrored_link(bmap l) {
  if (l == bmap::cloglog) return bmap::loglog;
  if (l == bmap::loglog) return bmap::cloglog;
  return l;
}

}  // namespace ordinal_law_test

TEST_CASE("ordinal law: against mpmath") {
  using namespace ordinal_law_test;
  const auto cases = read_ref_cases(std::string(LAPLACE_REFERENCE_DIR) + "/distrib_ordinal.csv");
  REQUIRE(!cases.empty());

  std::vector<std::vector<double>> got_logp, got_prob, got_lower, got_upper, got_info;
  eval_ref_cases(cases, got_logp, got_prob, got_lower, got_upper, got_info);

  double worst[3][4] = {};
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const RefCase& rc = cases[i];
    const int K = rc.K;
    const int P = K - 1;
    std::vector<double> ref_prob(K);
    for (int j = 0; j < K; ++j) ref_prob[j] = std::exp(rc.logp[j]);

    worst[rc.comp_idx][0] = std::fmax(worst[rc.comp_idx][0], normwise_ulp(got_logp[i].data(), rc.logp.data(), K));
    worst[rc.comp_idx][1] = std::fmax(worst[rc.comp_idx][1], normwise_ulp(got_prob[i].data(), ref_prob.data(), K));
    const double e_lo = normwise_ulp(got_lower[i].data(), rc.lower.data(), P);
    const double e_up = normwise_ulp(got_upper[i].data(), rc.upper.data(), P);
    worst[rc.comp_idx][2] = std::fmax(worst[rc.comp_idx][2], std::fmax(e_lo, e_up));
    worst[rc.comp_idx][3] =
        std::fmax(worst[rc.comp_idx][3], normwise_ulp(got_info[i].data(), rc.info.data(), P * (P + 1) / 2));
  }

  const char* oname[4] = {"logp", "prob", "cum", "info"};
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    for (int ci = 0; ci < 3; ++ci) {
      std::printf("%-12s | %8.3g %8.3g %8.3g %8.3g\n", comp_names[ci], worst[ci][0], worst[ci][1], worst[ci][2],
                  worst[ci][3]);
    }
  }
  for (int ci = 0; ci < 3; ++ci) {
    for (int k = 0; k < 4; ++k) {
      CHECK_MESSAGE(worst[ci][k] <= bound_law[ci][k],
                    std::string(comp_names[ci]) << " " << std::string(oname[k]) << ": " << worst[ci][k] << " ulp");
    }
  }
}

TEST_CASE("ordinal law: K=2 equals binomial") {
  using namespace ordinal_law_test;
  const double etas[3] = {-1.7, 0.0, 0.85};
  const int sizes[2] = {1, 9};
  for (int ci = 0; ci < 3; ++ci) {
    for (int li = 0; li < 5; ++li) {
      for (bool rev : {false, true}) {
        for (double eta : etas) {
          double g = 0.0, h = 0.0;
          lo::terms<0>(link_vals[li], rev, eta, &g, &h);
          const double p = std::exp(g);
          for (int N : sizes) {
            const ld::ordinal_distrib ord(2, comp_vals[ci], link_vals[li], rev, double(N));
            const ld::binomial_distrib bin{p, double(N)};
            for (int s = 0; s <= N; ++s) {
              const double y[2] = {double(s), double(N - s)};
              const double vo = ord.logpmf({}, y, &eta);
              const double vb = bin.logpmf(double(s));
              const double sc = std::fmax(1.0, std::fabs(vb));
              CHECK_MESSAGE(std::fabs(vo - vb) <= 1e-12 * sc,
                            std::string(comp_names[ci]) << ":" << std::string(link_names[li]) << " rev=" << rev
                                                        << " N=" << N << " s=" << s << " diff=" << std::fabs(vo - vb));
            }
          }
        }
      }
    }
  }
}

TEST_CASE("ordinal law: sequential equals sum of conditional binomials") {
  using namespace ordinal_law_test;
  const double eta[3] = {-0.7, 0.3, 1.1};
  const double ys[2][4] = {{3.0, 2.0, 4.0, 1.0}, {2.0, 0.0, 5.0, 3.0}};
  for (int li = 0; li < 5; ++li) {
    for (bool rev : {false, true}) {
      const ld::ordinal_distrib ord(4, comp_t::sequential, link_vals[li], rev, 0.0);
      for (const auto& y : ys) {
        const double vo = ord.logpmf({}, y, eta);
        double vb = 0.0;
        double rem = y[0] + y[1] + y[2] + y[3];
        for (int k = 0; k < 3; ++k) {
          double g = 0.0, h = 0.0;
          lo::terms<0>(link_vals[li], rev, eta[k], &g, &h);
          const double pk = std::exp(g);
          vb += ld::binomial_distrib{pk, rem}.logpmf(y[k]);
          rem -= y[k];
        }
        const double sc = std::fmax(1.0, std::fabs(vb));
        CHECK_MESSAGE(std::fabs(vo - vb) <= 1e-11 * sc,
                      std::string(link_names[li]) << " rev=" << rev << " diff=" << std::fabs(vo - vb));
      }
    }
  }
}

TEST_CASE("ordinal law: start_value") {
  using namespace ordinal_law_test;
  ld::distrib_mv_sample_summary s;
  s.count = 100;
  s.mean = {0.15, 0.35, 0.30, 0.20};
  const double y_tot[4] = {15.0, 35.0, 30.0, 20.0};

  ld::distrib_mv_sample_summary s_empty;
  s_empty.count = 50;
  s_empty.mean = {0.0, 0.4, 0.0, 0.6};

  for (int ci = 0; ci < 3; ++ci) {
    for (int li = 0; li < 5; ++li) {
      for (bool rev : {false, true}) {
        const ld::ordinal_distrib law(4, comp_vals[ci], link_vals[li], rev, 0.0);
        double x[3] = {};
        law.start_value(s, nullptr, x);
        std::vector<double> w(std::size_t(law.scratch_size()));
        double grad[3] = {};
        const bool ok = law.template logpmf_dk<0, 1>({}, y_tot, x, nullptr, grad, w.data());
        REQUIRE(ok);
        for (int p = 0; p < 3; ++p) {
          CHECK_MESSAGE(std::fabs(grad[p]) <= 1e-9 * 100.0,
                        std::string(comp_names[ci]) << ":" << std::string(link_names[li]) << " rev=" << rev
                                                    << " p=" << p << " grad=" << grad[p]);
        }

        double xe[3] = {};
        law.start_value(s_empty, nullptr, xe);
        for (int p = 0; p < 3; ++p) CHECK(std::isfinite(xe[p]));
        CHECK(law.core().in_domain(xe));
      }
    }
  }
}

TEST_CASE("ordinal law: reverse and order symmetries") {
  using namespace ordinal_law_test;
  const double y[4] = {2.0, 3.0, 1.0, 4.0};
  const double y_rev[4] = {4.0, 1.0, 3.0, 2.0};
  const double eta_inc[3] = {-1.1, 0.2, 1.4};
  const double eta_dec[3] = {1.4, 0.2, -1.1};
  const double neg_inc[3] = {1.1, -0.2, -1.4};
  const double neg_dec[3] = {-1.4, -0.2, 1.1};

  for (int ci = 0; ci < 3; ++ci) {
    for (int li = 0; li < 5; ++li) {
      const bmap l = link_vals[li];
      const bmap lm = mirrored_link(l);
      // reverse with link at eta == !reverse with mirrored link at -eta
      const double* eta = (comp_vals[ci] == comp_t::cumulative) ? eta_dec : eta_inc;
      const double* neg_eta = (comp_vals[ci] == comp_t::cumulative) ? neg_dec : neg_inc;
      const ld::ordinal_distrib l_rev(4, comp_vals[ci], l, true, 0.0);
      const ld::ordinal_distrib l_mir(4, comp_vals[ci], lm, false, 0.0);
      const double v1 = l_rev.logpmf({}, y, eta);
      const double v2 = l_mir.logpmf({}, y, neg_eta);
      CHECK_MESSAGE(std::fabs(v1 - v2) <= 1e-12 * std::fmax(1.0, std::fabs(v1)),
                    std::string(comp_names[ci]) << ":" << std::string(link_names[li]) << " mirror diff="
                                                << std::fabs(v1 - v2));

      // Opposite order of categories and predictors for cumulative and adjacent when reverse is exchanged.
      if (comp_vals[ci] != comp_t::sequential) {
        const ld::ordinal_distrib l_fwd(4, comp_vals[ci], l, false, 0.0);
        const ld::ordinal_distrib l_bwd(4, comp_vals[ci], l, true, 0.0);
        const double vf = l_fwd.logpmf({}, y, eta_inc);
        const double vb = l_bwd.logpmf({}, y_rev, eta_dec);
        CHECK_MESSAGE(std::fabs(vf - vb) <= 1e-12 * std::fmax(1.0, std::fabs(vf)),
                      std::string(comp_names[ci]) << ":" << std::string(link_names[li]) << " reverse-order diff="
                                                  << std::fabs(vf - vb));
      }
    }
  }
}

TEST_CASE("ordinal law: outside domain") {
  using namespace ordinal_law_test;
  const ld::ordinal_distrib law(4, comp_t::cumulative, bmap::logit, false, 0.0);
  const double y[4] = {0.0, 0.0, 1.0, 0.0};
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double bad_etas[3][3] = {
      {0.5, 0.5, 1.2},    // zero gap
      {0.8, 0.2, 1.5},    // negative gap at unobserved category
      {0.1, qnan, 1.5},   // NaN
  };
  std::vector<double> w(std::size_t(law.scratch_size()));
  for (const auto& eta : bad_etas) {
    CHECK(law.logpmf({}, y, eta) == -ld::distrib_infinity);
    double g[3] = {1.0, 1.0, 1.0};
    double h[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    CHECK(law.template logpmf_dk<0, 1>({}, y, eta, nullptr, g, w.data()));
    CHECK(law.template logpmf_dk<0, 2>({}, y, eta, nullptr, h, w.data()));
    for (double v : g) CHECK(v == 0.0);
    for (double v : h) CHECK(v == 0.0);
  }

  // a predictor that is not finite puts the unit outside for every comparison, also at a category that was not observed
  const double y_first[4] = {1.0, 0.0, 0.0, 0.0};
  for (int ci = 0; ci < 3; ++ci) {
    const ld::ordinal_distrib each(4, comp_vals[ci], bmap::logit, false, 0.0);
    for (double bad : {ld::distrib_infinity, qnan}) {
      const double eta[3] = {0.1, 0.2, bad};
      double g[3] = {1.0, 1.0, 1.0};
      CHECK(each.logpmf({}, y_first, eta) == -ld::distrib_infinity);
      CHECK(each.template logpmf_dk<0, 1>({}, y_first, eta, nullptr, g, w.data()));
      for (double v : g) CHECK(v == 0.0);
    }
  }
}

TEST_CASE("ordinal law: rng") {
  using namespace ordinal_law_test;
  constexpr int n_draws = 20000;
  const std::vector<double> eta = {-0.8, 0.2, 1.1};
  for (int ci = 0; ci < 3; ++ci) {
    const ld::ordinal_distrib law(4, comp_vals[ci], bmap::logit, false, 3.0);
    std::vector<double> draws;
    draw_rng_batch(law, eta, n_draws, 2026122601ULL + std::uint64_t(ci), draws);

    double mean_ref[4] = {};
    double cov_ref[10] = {};
    double ws[4] = {};
    law.mean(nullptr, eta.data(), mean_ref);
    law.covariance(nullptr, eta.data(), cov_ref, ws);

    double sample_mean[4] = {};
    for (int i = 0; i < n_draws; ++i) {
      double row_sum = 0.0;
      for (int j = 0; j < 4; ++j) {
        const double v = draws[std::size_t(i) * 4 + j];
        sample_mean[j] += v;
        row_sum += v;
      }
      REQUIRE(row_sum == 3.0);
    }
    for (int j = 0; j < 4; ++j) {
      sample_mean[j] /= double(n_draws);
      const double se = std::sqrt(cov_ref[j * (j + 1) / 2 + j] / double(n_draws));
      CHECK_MESSAGE(std::fabs(sample_mean[j] - mean_ref[j]) <= 5.0 * se,
                    std::string(comp_names[ci]) << " j=" << j << " mean=" << sample_mean[j]
                                                << " ref=" << mean_ref[j] << " se=" << se);
    }
  }

  // K = 100 runs and counts sum to size
  const int K100 = 100;
  const ld::ordinal_distrib law100(K100, comp_t::cumulative, bmap::logit, false, 10.0);
  std::vector<double> eta100(K100 - 1);
  for (int k = 0; k < K100 - 1; ++k) eta100[k] = -2.0 + 4.0 * double(k) / double(K100 - 2);
  std::vector<double> draws100;
  draw_rng_batch(law100, eta100, 16, 2026122699ULL, draws100);
  for (int i = 0; i < 16; ++i) {
    double s = 0.0;
    for (int j = 0; j < K100; ++j) {
      const double v = draws100[std::size_t(i) * K100 + j];
      CHECK(v >= 0.0);
      CHECK(v == std::floor(v));
      s += v;
    }
    CHECK(s == 10.0);
  }
}

TEST_CASE("ordinal law: adjacent logit equals multinomial") {
  using namespace ordinal_law_test;
  const double eta[3] = {0.4, -0.9, 1.2};
  const double theta[3] = {eta[0] + eta[1] + eta[2], eta[1] + eta[2], eta[2]};
  const double y[4] = {2.0, 1.0, 3.0, 1.0};
  const ld::ordinal_distrib ord(4, comp_t::adjacent, bmap::logit, false, 7.0);
  const ld::multinomial_distrib mul(4, 7.0);
  const double vo = ord.logpmf({}, y, eta);
  const double vm = mul.logpmf({}, y, theta);
  CHECK_MESSAGE(std::fabs(vo - vm) <= 1e-12 * std::fmax(1.0, std::fabs(vm)),
                "adjacent logit vs multinomial diff=" << std::fabs(vo - vm));
}
