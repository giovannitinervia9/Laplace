// Tests for the scaled score u = K^{-d} dl/deta_G of recursive row models:
// mpmath reference (t, gamma, poisson), d = 0 equivalence to the scaled route at d = 1e-300,
// finite differences, expected-information host twin, inner fit, scratch vs stack route,
// refusals, and generic expected information (skewnormal).
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

template <class List>
le::row_assembly run_list(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  return nt;
}

struct score_forced_scratch {
  score_forced_scratch() { le::detail_scratch::force_scratch_route = true; }
  ~score_forced_scratch() { le::detail_scratch::force_scratch_route = false; }
  score_forced_scratch(const score_forced_scratch&) = delete;
  score_forced_scratch& operator=(const score_forced_scratch&) = delete;
};

int score_n_params(const std::string& model) { return model == "poisson" ? 1 : 2; }

double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

}  // namespace

TEST_CASE("engine: recursion scaled score against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::map<std::tuple<std::string, std::string, std::string, int, int>, double> ref;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    if (c[2] != "x0") ref[{c[0], c[1], c[2], std::stoi(c[3]), std::stoi(c[4])}] = v;
  }

  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double bound = 5e-14;  // worst measured 1.23e-14 (poisson, d = -0.5, observed)
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}, {"-0.5", -0.5}};

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    const std::vector<double> x0 = read_score_x0(mname);
    const int N = static_cast<int>(x0.size());
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      double worst_ev = 0.0, worst_eg = 0.0, worst_eh = 0.0;
      for (const int rows_per_block : {3, 16}) {
        const le::row_model m = le::build_row_model(score_reference_spec(mname, dval), score_n_params(mname), rows_per_block);
        const auto v = run_list<score_distribs>(m, x0, le::row_quantity::value);
        const auto g = run_list<score_distribs>(m, x0, le::row_quantity::gradient);
        const auto H = run_list<score_distribs>(m, x0, le::row_quantity::observed_information);

        const double rv = ref.at({mname, dstr, "value", -1, -1});
        const double ev = std::fabs(v.value - rv) / std::max(1.0, std::fabs(rv));

        double eg = 0.0;
        for (int i = 0; i < N; ++i) {
          const double r = ref.at({mname, dstr, "grad", i, -1});
          eg = std::max(eg, std::fabs(g.gradient[i] - r) / std::max(1.0, std::fabs(r)));
        }

        const std::vector<double> Hd = dense_information(m, H);
        double eh = 0.0;
        for (int i = 0; i < N; ++i)
          for (int j = i; j < N; ++j) {
            const double r = ref.at({mname, dstr, "hess", i, j});
            eh = std::max(eh, std::fabs(Hd[static_cast<std::size_t>(i) * N + j] - r) / std::max(1.0, std::fabs(r)));
          }

        worst_ev = std::max(worst_ev, ev);
        worst_eg = std::max(worst_eg, eg);
        worst_eh = std::max(worst_eh, eh);

        CHECK(ev <= bound);
        CHECK(eg <= bound);
        CHECK(eh <= bound);
      }
      if (print_errors) {
        MESSAGE(mname, " d=", dstr, ": value ", worst_ev, ", gradient ", worst_eg, ", observed information ", worst_eh);
      }
    }
  }
}

TEST_CASE("engine: recursion scaled score at d = 0 equals the unscaled route") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double bound = 1e-13;

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    const std::vector<double> x0 = read_score_x0(mname);
    const le::row_model m0 = le::build_row_model(score_reference_spec(mname, 0.0), score_n_params(mname), 16);
    const le::row_model m1 = le::build_row_model(score_reference_spec(mname, 1e-300), score_n_params(mname), 16);

    const auto v0 = run_list<score_distribs>(m0, x0, le::row_quantity::value);
    const auto v1 = run_list<score_distribs>(m1, x0, le::row_quantity::value);
    const double ev = std::fabs(v1.value - v0.value) / std::max(1.0, std::fabs(v0.value));
    CHECK(ev <= bound);

    const auto g0 = run_list<score_distribs>(m0, x0, le::row_quantity::gradient);
    const auto g1 = run_list<score_distribs>(m1, x0, le::row_quantity::gradient);
    const double eg = worst_relative_diff(g1.gradient, g0.gradient);
    CHECK(eg <= bound);

    const std::vector<double> ho0 = dense_information(m0, run_list<score_distribs>(m0, x0, le::row_quantity::observed_information));
    const std::vector<double> ho1 = dense_information(m1, run_list<score_distribs>(m1, x0, le::row_quantity::observed_information));
    const double eho = worst_relative_diff(ho1, ho0);
    CHECK(eho <= bound);

    const std::vector<double> he0 = dense_information(m0, run_list<score_distribs>(m0, x0, le::row_quantity::expected_information));
    const std::vector<double> he1 = dense_information(m1, run_list<score_distribs>(m1, x0, le::row_quantity::expected_information));
    const double ehe = worst_relative_diff(he1, he0);
    CHECK(ehe <= bound);

    if (print_errors) {
      MESSAGE(mname, " d=0 vs 1e-300: value ", ev, ", gradient ", eg, ", observed ", eho, ", expected ", ehe);
    }
  }
}

TEST_CASE("engine: recursion scaled score gradient against differences") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double h = 1e-5;

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    for (const double d : {1.0, 0.37, -0.5}) {
      std::vector<double> truth;
      const le::row_model_spec s = score_simulated_spec(mname, 6, 40, d, 31, &truth);
      const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
      const int N = m.n_coordinates();
      const std::vector<double> x = perturbed_point(truth);

      const auto g = run_list<score_distribs>(m, x, le::row_quantity::gradient);
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[k] += h;
        xm[k] -= h;
        const double fp = run_list<score_distribs>(m, xp, le::row_quantity::value).value;
        const double fm = run_list<score_distribs>(m, xm, le::row_quantity::value).value;
        const double fd = (fp - fm) / (2.0 * h);
        worst = std::max(worst, std::fabs(g.gradient[k] - fd));
        scale = std::max(scale, std::fabs(g.gradient[k]));
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= 1e-7);  // worst measured 2.6e-8 at d = -0.5, the differences' O(h^2) error (4.0 times at 2h)
      if (print_errors) {
        MESSAGE(mname, " d=", d, ": gradient fd rel ", worst / scale);
      }
    }
  }
}

TEST_CASE("engine: recursion scaled score observed information against differences") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double h = 1e-5;

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    for (const double d : {1.0, 0.37, -0.5}) {
      std::vector<double> truth;
      const le::row_model_spec s = score_simulated_spec(mname, 6, 40, d, 31, &truth);
      const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
      const int N = m.n_coordinates();
      const std::vector<double> x = perturbed_point(truth);

      const auto H_asm = run_list<score_distribs>(m, x, le::row_quantity::observed_information);
      const std::vector<double> H = dense_information(m, H_asm);

      for (int r = 0; r < N; ++r)
        for (int c = r + 1; c < N; ++c)
          CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);

      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[k] += h;
        xm[k] -= h;
        const auto gp = run_list<score_distribs>(m, xp, le::row_quantity::gradient);
        const auto gm = run_list<score_distribs>(m, xm, le::row_quantity::gradient);
        for (int r = 0; r < N; ++r) {
          const double fd = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
          const double entry = H[static_cast<std::size_t>(r) * N + k];
          worst = std::max(worst, std::fabs(entry - fd));
          scale = std::max(scale, std::fabs(entry));
        }
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= 1e-6);
      if (print_errors) {
        MESSAGE(mname, " d=", d, ": observed info fd rel ", worst / scale);
      }
    }
  }
}

TEST_CASE("engine: recursion scaled score expected information against a host twin") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double h = 1e-6;

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    for (const double d : {1.0, 0.37, -0.5}) {
      std::vector<double> truth;
      const le::row_model_spec s = score_simulated_spec(mname, 6, 40, d, 31, &truth);
      const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
      const int N = m.n_coordinates();
      const int n = static_cast<int>(s.y.size());
      const int R = s.n_predictors;
      const int NQ = R + 1;
      const std::vector<double> x = perturbed_point(truth);

      const auto E_asm = run_list<score_distribs>(m, x, le::row_quantity::expected_information);
      const std::vector<double> E = dense_information(m, E_asm);

      const std::vector<double> z0 = le::recursion_path<score_distribs>(m, x);
      std::vector<double> Z(static_cast<std::size_t>(n) * N, 0.0);
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[k] += h;
        xm[k] -= h;
        const std::vector<double> zp = le::recursion_path<score_distribs>(m, xp);
        const std::vector<double> zm = le::recursion_path<score_distribs>(m, xm);
        for (int t = 0; t < n; ++t) Z[static_cast<std::size_t>(t) * N + k] = (zp[t] - zm[t]) / (2.0 * h);
      }

      std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
      std::vector<double> K(static_cast<std::size_t>(NQ) * N, 0.0);
      std::vector<double> tmp(N, 0.0);
      for (int t = 0; t < n; ++t) {
        std::fill(K.begin(), K.end(), 0.0);
        for (const auto& dc : s.design)
          for (int j = 0; j < dc.width; ++j) {
            const int c = dc.coefficient[static_cast<std::size_t>(t) * dc.width + j];
            if (c >= 0) K[static_cast<std::size_t>(dc.predictor) * N + c] += dc.value[static_cast<std::size_t>(t) * dc.width + j];
          }
        for (int k = 0; k < N; ++k) K[static_cast<std::size_t>(R) * N + k] = Z[static_cast<std::size_t>(t) * N + k];

        double eta[5] = {};
        for (int r = 0; r < R; ++r)
          for (int k = 0; k < N; ++k) eta[r] += K[static_cast<std::size_t>(r) * N + k] * x[k];

        double Imat[2][2] = {};
        double J[2][5] = {};
        int P = 0;
        if (mname == "t") {
          P = 2;
          const double mu = eta[0] + z0[t];
          const double sigma = std::exp(eta[1]);
          const held_student dist =
              ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
          const auto I = ld::distrib_expected_info<0>(dist);
          Imat[0][0] = I.v[0], Imat[0][1] = I.v[1], Imat[1][0] = I.v[1], Imat[1][1] = I.v[2];
          J[0][0] = 1.0, J[0][R] = 1.0, J[1][1] = sigma;
        } else if (mname == "gamma") {
          P = 2;
          const double mu = std::exp(eta[0] + z0[t]);
          const double phi = std::exp(eta[1]);
          const ld::gamma1_distrib dist{mu, phi};
          const auto I = ld::distrib_expected_info<0>(dist);
          Imat[0][0] = I.v[0], Imat[0][1] = I.v[1], Imat[1][0] = I.v[1], Imat[1][1] = I.v[2];
          J[0][0] = mu, J[0][R] = mu, J[1][1] = phi;
        } else {
          P = 1;
          const double mu = std::exp(eta[0] + z0[t]);
          const ld::poisson_distrib dist{mu};
          const auto I = ld::distrib_expected_info<0>(dist);
          Imat[0][0] = I.v[0];
          J[0][0] = mu, J[0][R] = mu;
        }

        double Mt[5][5] = {};
        for (int p = 0; p < NQ; ++p)
          for (int q = 0; q < NQ; ++q) {
            double v = 0.0;
            for (int a = 0; a < P; ++a)
              for (int b = 0; b < P; ++b) v += J[a][p] * Imat[a][b] * J[b][q];
            Mt[p][q] = v;
          }

        for (int p = 0; p < NQ; ++p) {
          for (int k = 0; k < N; ++k) {
            double v = 0.0;
            for (int q = 0; q < NQ; ++q) v += Mt[p][q] * K[static_cast<std::size_t>(q) * N + k];
            tmp[k] = v;
          }
          for (int r = 0; r < N; ++r) {
            const double kr = K[static_cast<std::size_t>(p) * N + r];
            if (kr == 0.0) continue;
            for (int c = 0; c < N; ++c) twin[static_cast<std::size_t>(r) * N + c] += kr * tmp[c];
          }
        }
      }

      double worst = 0.0, scale = 0.0;
      for (std::size_t idx = 0; idx < E.size(); ++idx) {
        worst = std::max(worst, std::fabs(E[idx] - twin[idx]));
        scale = std::max(scale, std::fabs(E[idx]));
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= 1e-7);
      if (print_errors) {
        MESSAGE(mname, " d=", d, ": expected info twin rel ", worst / scale);
      }
    }
  }
}

TEST_CASE("engine: recursion scaled score inner fit") {
  constexpr double h = 1e-5;
  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec(mname, 6, 40, 1.0, 12, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
    const int N = m.n_coordinates();

    le::row_model_objective<score_distribs, lo::dense_curvature_matrix> obj(m, {});
    const auto rep = le::fit_inner(obj, point(truth), tight());
    REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));

    std::vector<double> xhat(N);
    for (int k = 0; k < N; ++k) xhat[k] = rep.optimizer.point(k);

    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = xhat, xm = xhat;
      xp[k] += h;
      xm[k] -= h;
      const double fp = run_list<score_distribs>(m, xp, le::row_quantity::value).value;
      const double fm = run_list<score_distribs>(m, xm, le::row_quantity::value).value;
      const double fd = (fp - fm) / (2.0 * h);
      CHECK(std::fabs(fd) < 5e-6);  // worst measured 1.84e-6 (xi on the atanh chart, h = 1e-5)
    }
  }
}

TEST_CASE("engine: recursion scaled score scratch route equals stack route") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  struct quantity_case {
    le::row_quantity q;
    const char* name;
  };
  const quantity_case cases[] = {
      {le::row_quantity::value, "value"},
      {le::row_quantity::gradient, "gradient"},
      {le::row_quantity::observed_information, "observed_information"},
      {le::row_quantity::expected_information, "expected_information"},
  };

  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec(mname, 3, 150, 1.0, 29, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params(mname), 4);
    for (const auto& c : cases) {
      const auto stack = run_list<score_distribs>(m, truth, c.q);
      le::row_assembly scratch;
      {
        score_forced_scratch g;
        scratch = run_list<score_distribs>(m, truth, c.q);
      }

      const double dv = std::fabs(scratch.value - stack.value);
      const double sv = std::max(1.0, std::fabs(stack.value));
      CHECK(dv <= 1e-13 * sv);
      if (c.q == le::row_quantity::value) {
        if (print_errors) MESSAGE(mname, " ", std::string(c.name), ": max relative ", dv / sv);
        continue;
      }

      REQUIRE(scratch.gradient.size() == stack.gradient.size());
      double wg = 0.0, sg = 0.0;
      for (std::size_t i = 0; i < stack.gradient.size(); ++i) {
        wg = std::max(wg, std::fabs(scratch.gradient[i] - stack.gradient[i]));
        sg = std::max(sg, std::fabs(stack.gradient[i]));
      }
      REQUIRE(sg > 0.0);
      CHECK(wg <= 1e-13 * sg);
      if (c.q == le::row_quantity::gradient) {
        if (print_errors) MESSAGE(mname, " ", std::string(c.name), ": max relative ", wg / sg);
        continue;
      }

      const std::vector<double> hs = dense_information(m, stack);
      const std::vector<double> hr = dense_information(m, scratch);
      REQUIRE(hr.size() == hs.size());
      double wh = 0.0, sh = 0.0;
      for (std::size_t i = 0; i < hs.size(); ++i) {
        wh = std::max(wh, std::fabs(hr[i] - hs[i]));
        sh = std::max(sh, std::fabs(hs[i]));
      }
      REQUIRE(sh > 0.0);
      CHECK(wh <= 1e-13 * sh);
      if (print_errors) MESSAGE(mname, " ", std::string(c.name), ": max relative ", wh / sh);
    }
  }
}

TEST_CASE("engine: recursion scaled score refusals") {
  {
    auto s = score_reference_spec("t", std::numeric_limits<double>::quiet_NaN());
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = score_reference_spec("t", std::numeric_limits<double>::infinity());
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
    std::vector<double> x = read_score_x0("t");
    x[2] = 800.0;
    const auto v = run_list<score_distribs>(m, x, le::row_quantity::value);
    CHECK(std::isinf(v.value));
    CHECK(v.value > 0.0);
  }
}

TEST_CASE("engine: recursion scaled score generic information") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  const le::row_model_spec s = score_generic_spec(1.0);
  const le::row_model m = le::build_row_model(s, held_skewnormal::n_params, 16);
  const int N = m.n_coordinates();
  const std::vector<double> x = {0.3, -0.4, -0.2, 0.25, 0.6, 0.7};
  constexpr double h = 1e-5;

  const auto g = run_list<generic_score_distribs>(m, x, le::row_quantity::gradient);
  double worst_g = 0.0, scale_g = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const double fp = run_list<generic_score_distribs>(m, xp, le::row_quantity::value).value;
    const double fm = run_list<generic_score_distribs>(m, xm, le::row_quantity::value).value;
    const double fd = (fp - fm) / (2.0 * h);
    worst_g = std::max(worst_g, std::fabs(g.gradient[k] - fd));
    scale_g = std::max(scale_g, std::fabs(g.gradient[k]));
  }
  REQUIRE(scale_g > 0.0);
  CHECK(worst_g / scale_g <= 1e-7);

  const auto H_asm = run_list<generic_score_distribs>(m, x, le::row_quantity::observed_information);
  const std::vector<double> H = dense_information(m, H_asm);
  double worst_h = 0.0, scale_h = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const auto gp = run_list<generic_score_distribs>(m, xp, le::row_quantity::gradient);
    const auto gm = run_list<generic_score_distribs>(m, xm, le::row_quantity::gradient);
    for (int r = 0; r < N; ++r) {
      const double fd = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
      const double entry = H[static_cast<std::size_t>(r) * N + k];
      worst_h = std::max(worst_h, std::fabs(entry - fd));
      scale_h = std::max(scale_h, std::fabs(entry));
    }
  }
  REQUIRE(scale_h > 0.0);
  CHECK(worst_h / scale_h <= 1e-5);
  if (print_errors) {
    MESSAGE("skewnormal d=1: gradient fd rel ", worst_g / scale_g, ", observed info fd rel ", worst_h / scale_h);
  }
}
