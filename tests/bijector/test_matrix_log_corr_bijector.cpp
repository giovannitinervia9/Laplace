// Tests for matrix_log_corr_bijector (include/laplace/bijector/matrix_log_corr.hpp).
#include <doctest/doctest.h>

#include <laplace/bijector/matrix_log_corr.hpp>

#include "../pdmat/correlation_reference.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

namespace lb = laplace::bijector;

static_assert(sizeof(lb::matrix_log_corr_bijector) == sizeof(int));

template <int K>
KOKKOS_INLINE_FUNCTION double eval_inv_logjac_k(const lb::matrix_log_corr_bijector& b, const int* tup, const double* u,
                                                double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = tup[k];
  return b.template inverse_log_jacobian_dk<K>(u, idx, w);
}

KOKKOS_INLINE_FUNCTION double eval_inv_logjac(const lb::matrix_log_corr_bijector& b, int K, const int* tup,
                                              const double* u, double* w) {
  switch (K) {
    case 0: return b.inverse_log_jacobian(u, w);
    case 1: return eval_inv_logjac_k<1>(b, tup, u, w);
    case 2: return eval_inv_logjac_k<2>(b, tup, u, w);
    case 3: return eval_inv_logjac_k<3>(b, tup, u, w);
    case 4: return eval_inv_logjac_k<4>(b, tup, u, w);
    case 5: return eval_inv_logjac_k<5>(b, tup, u, w);
    default: return eval_inv_logjac_k<6>(b, tup, u, w);
  }
}

template <int K>
double eval_fwd_logjac_k(const lb::matrix_log_corr_bijector& b, const int* tup, const double* v, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = tup[k];
  return b.template forward_log_jacobian_dk<K>(v, idx, w);
}

double eval_fwd_logjac(const lb::matrix_log_corr_bijector& b, int K, const int* tup, const double* v, double* w) {
  switch (K) {
    case 0: return b.forward_log_jacobian(v, w);
    case 1: return eval_fwd_logjac_k<1>(b, tup, v, w);
    case 2: return eval_fwd_logjac_k<2>(b, tup, v, w);
    case 3: return eval_fwd_logjac_k<3>(b, tup, v, w);
    case 4: return eval_fwd_logjac_k<4>(b, tup, v, w);
    case 5: return eval_fwd_logjac_k<5>(b, tup, v, w);
    default: return eval_fwd_logjac_k<6>(b, tup, v, w);
  }
}

template <int K>
void eval_fwd_k(const lb::matrix_log_corr_bijector& b, const int* tup, const double* v, double* out, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = tup[k];
  b.template forward_dk<K>(v, idx, out, w);
}

void eval_fwd(const lb::matrix_log_corr_bijector& b, int K, const int* tup, const double* v, double* out, double* w) {
  switch (K) {
    case 0: b.forward(v, out, w); break;
    case 1: eval_fwd_k<1>(b, tup, v, out, w); break;
    case 2: eval_fwd_k<2>(b, tup, v, out, w); break;
    case 3: eval_fwd_k<3>(b, tup, v, out, w); break;
    case 4: eval_fwd_k<4>(b, tup, v, out, w); break;
    case 5: eval_fwd_k<5>(b, tup, v, out, w); break;
    default: eval_fwd_k<6>(b, tup, v, out, w); break;
  }
}

std::vector<std::vector<int>> test_tuples(int n, int K) {
  std::vector<std::vector<int>> out;
  out.push_back(std::vector<int>(K, 0));
  if (n > 1) {
    out.push_back(std::vector<int>(K, n - 1));
    if (K >= 2) {
      std::vector<int> mixed(K, 0);
      mixed[K - 1] = n - 1;
      out.push_back(mixed);
      if (n >= 3 && K >= 3) {
        std::vector<int> m2(K, 0);
        m2[1] = 1;
        m2[K - 1] = n - 1;
        out.push_back(m2);
      }
    }
  }
  return out;
}

}  // namespace

void check_logjac_csv_case(const char* case_name, int p) {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/pdmat_correlation.csv";
  const auto all_rows = laplace_test_corr::read_correlation_csv(path);
  const auto thetas = laplace_test_corr::case_thetas(all_rows, case_name);
  REQUIRE_MESSAGE(!thetas.empty(), (std::string("no theta rows for ") + std::string(case_name)));

  std::vector<const laplace_test_corr::CorrRow*> rows;
  for (const auto& r : all_rows)
    if (r.case_name == case_name && r.quantity == "logjac") rows.push_back(&r);
  REQUIRE_MESSAGE(!rows.empty(), (std::string("no logjac rows for ") + std::string(case_name)));

  const lb::matrix_log_corr_bijector b(p);
  const int nr = int(rows.size());
  const int npar = std::max(1, b.free_size());
  const int sw = std::max(1, b.scratch_size());

  Kokkos::View<int**, Kokkos::LayoutRight> meta("lj_meta", nr, 7);
  Kokkos::View<double**, Kokkos::LayoutRight> uu("lj_u", nr, npar);
  auto hm = Kokkos::create_mirror_view(meta);
  auto hu = Kokkos::create_mirror_view(uu);
  for (int i = 0; i < nr; ++i) {
    const auto& r = *rows[i];
    hm(i, 0) = r.order;
    for (int k = 0; k < 6; ++k) hm(i, 1 + k) = r.idx[k];
    const auto& tv = thetas.at(r.point);
    for (int k = 0; k < npar; ++k) hu(i, k) = k < int(tv.size()) ? tv[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(uu, hu);

  Kokkos::View<double*, Kokkos::LayoutRight> y("lj_y", nr);
  const int chunk = std::min(nr, 64);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("lj_scratch", chunk, sw);

  for (int i0 = 0; i0 < nr; i0 += chunk) {
    const int i1 = std::min(nr, i0 + chunk);
    Kokkos::parallel_for(
      "matrix_log_corr_logjac_csv", Kokkos::RangePolicy<>(i0, i1), KOKKOS_LAMBDA(int i) {
        const int K = meta(i, 0);
        int tup[6];
        for (int k = 0; k < 6; ++k) tup[k] = meta(i, 1 + k);
        y(i) = eval_inv_logjac(b, K, tup, &uu(i, 0), &scratch(i - i0, 0));
      });
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);

  std::map<int, double> q0_max;
  for (const auto* rp : rows)
    if (rp->order == 0) q0_max[rp->point] = std::fabs(rp->values[0]);

  double worst[3] = {};
  int count[3] = {};
  const double eps = std::ldexp(1.0, -52);
  for (int i = 0; i < nr; ++i) {
    const auto& r = *rows[i];
    const int K = r.order;
    if (K > 2) continue;
    ++count[K];
    const double ref = r.values[0];
    double scale = std::fmax(q0_max[r.point], std::fabs(ref));
    if (scale == 0.0) scale = 1.0;
    const double e = std::fabs(hy(i) - ref);
    const double ulp = (std::isfinite(e) ? e : INFINITY) / (scale * eps);
    if (!(ulp <= worst[K])) worst[K] = ulp;
  }
  for (int K = 0; K <= 2; ++K) {
    if (count[K] == 0) continue;
    MESSAGE(std::string(case_name) << " logjac K=" << K << " worst=" << worst[K] << " ulp");
    CHECK_MESSAGE(worst[K] <= (K == 0 ? 100.0 : 13.0), std::string(case_name) << " logjac K=" << K << " worst=" << worst[K]);
  }
}

TEST_CASE("correlation structures: matrix_log_corr_bijector round-trip and log-Jacobian sign") {
  const std::vector<std::pair<int, std::vector<double>>> cases = {
    {3, {0.2, -0.15, 0.25}},
    {3, {0.7, -0.6, 0.8}},
    {3, {2.2, -1.8, 2.5}},
    {4, {0.2, -0.18, 0.15, -0.22, 0.25, -0.12}},
    {4, {0.7, -0.6, 0.8, -0.5, 0.65, -0.75}},
  };
  for (const auto& [p, u] : cases) {
    const lb::matrix_log_corr_bijector b(p);
    std::vector<double> R(b.value_size()), u_back(b.free_size()), w(b.scratch_size());
    b.inverse(u.data(), R.data(), w.data());
    b.forward(R.data(), u_back.data(), w.data());
    for (int k = 0; k < b.free_size(); ++k) CHECK(std::fabs(u_back[k] - u[k]) < 1e-12);
    const double lj_inv = b.inverse_log_jacobian(u.data(), w.data());
    const double lj_fwd = b.forward_log_jacobian(R.data(), w.data());
    CHECK(std::fabs(lj_fwd + lj_inv) < 1e-12);
  }
}

TEST_CASE("correlation structures: matrix_log_corr_bijector inverse_log_jacobian against csv") {
  check_logjac_csv_case("log3", 3);
  check_logjac_csv_case("log4", 4);
}

TEST_CASE("correlation structures: matrix_log_corr_bijector forward_dK against differences") {
  const double h = 1e-5;
  const double tol = 1e-5;
  const std::vector<std::pair<int, std::vector<double>>> cases = {
    {3, {0.35, -0.25, 0.4}},
    {4, {0.3, -0.2, 0.25, -0.15, 0.35, -0.1}},
  };
  for (const auto& [p, u] : cases) {
    const lb::matrix_log_corr_bijector b(p);
    const int n = b.free_size();
    std::vector<double> R(b.value_size()), w(b.scratch_size());
    b.inverse(u.data(), R.data(), w.data());
    const int kmax = p == 3 ? 6 : 4;
    for (int K = 1; K <= kmax; ++K) {
      for (const auto& tup : test_tuples(n, K)) {
        std::vector<double> val(n), lo(n), fp(n), fm(n);
        eval_fwd(b, K, tup.data(), R.data(), val.data(), w.data());
        eval_fwd(b, K - 1, tup.data(), R.data(), lo.data(), w.data());
        int a, c;
        lb::detail_coupled::unstrict(tup[K - 1], a, c);
        const int pos = lb::detail_coupled::packed(a, c);
        std::vector<double> Rp = R, Rm = R;
        Rp[pos] += h;
        Rm[pos] -= h;
        eval_fwd(b, K - 1, tup.data(), Rp.data(), fp.data(), w.data());
        eval_fwd(b, K - 1, tup.data(), Rm.data(), fm.data(), w.data());
        double scale = 0.0, lscale = 0.0;
        for (int k = 0; k < n; ++k) {
          scale = std::fmax(scale, std::fabs(val[k]));
          lscale = std::fmax(lscale, std::fabs(lo[k]));
        }
        const double denom = tol * (scale + lscale + 1.0);
        for (int k = 0; k < n; ++k) {
          const double fd = (fp[k] - fm[k]) / (2.0 * h);
          CHECK_MESSAGE(std::fabs(fd - val[k]) <= denom,
                        std::string("forward_dK p=") << p << " K=" << K << " k=" << k << " diff=" << std::fabs(fd - val[k]));
        }
      }
    }
  }
}

TEST_CASE("correlation structures: matrix_log_corr_bijector log-Jacobian derivatives against differences") {
  const double h = 1e-5;
  const double tol = 1e-5;
  const std::vector<std::pair<int, std::vector<double>>> cases = {
    {3, {0.35, -0.25, 0.4}},
    {4, {0.3, -0.2, 0.25, -0.15, 0.35, -0.1}},
  };
  for (const auto& [p, u] : cases) {
    const lb::matrix_log_corr_bijector b(p);
    const int n = b.free_size();
    std::vector<double> R(b.value_size()), w(b.scratch_size());
    b.inverse(u.data(), R.data(), w.data());
    const int kmax = p == 3 ? 6 : 4;

    // inverse_log_jacobian orders 3..kmax against central differences of order K-1.
    for (int K = 3; K <= kmax; ++K) {
      for (const auto& tup : test_tuples(n, K)) {
        const double val = eval_inv_logjac(b, K, tup.data(), u.data(), w.data());
        const double lo = eval_inv_logjac(b, K - 1, tup.data(), u.data(), w.data());
        const int v = tup[K - 1];
        std::vector<double> up = u, um = u;
        up[v] += h;
        um[v] -= h;
        const double fp = eval_inv_logjac(b, K - 1, tup.data(), up.data(), w.data());
        const double fm = eval_inv_logjac(b, K - 1, tup.data(), um.data(), w.data());
        const double fd = (fp - fm) / (2.0 * h);
        const double denom = tol * (std::fabs(val) + std::fabs(lo) + 1.0);
        CHECK_MESSAGE(std::fabs(fd - val) <= denom,
                      std::string("inv_logjac p=") << p << " K=" << K << " diff=" << std::fabs(fd - val));
      }
    }

    // forward_log_jacobian orders 1..kmax against central differences of order K-1.
    for (int K = 1; K <= kmax; ++K) {
      for (const auto& tup : test_tuples(n, K)) {
        const double val = eval_fwd_logjac(b, K, tup.data(), R.data(), w.data());
        const double lo = eval_fwd_logjac(b, K - 1, tup.data(), R.data(), w.data());
        int a, c;
        lb::detail_coupled::unstrict(tup[K - 1], a, c);
        const int pos = lb::detail_coupled::packed(a, c);
        std::vector<double> Rp = R, Rm = R;
        Rp[pos] += h;
        Rm[pos] -= h;
        const double fp = eval_fwd_logjac(b, K - 1, tup.data(), Rp.data(), w.data());
        const double fm = eval_fwd_logjac(b, K - 1, tup.data(), Rm.data(), w.data());
        const double fd = (fp - fm) / (2.0 * h);
        const double denom = tol * (std::fabs(val) + std::fabs(lo) + 1.0);
        CHECK_MESSAGE(std::fabs(fd - val) <= denom,
                      std::string("fwd_logjac p=") << p << " K=" << K << " diff=" << std::fabs(fd - val));
      }
    }
  }
}

TEST_CASE("correlation structures: matrix_log_corr_bijector finds the diagonal for large u") {
  for (int p : {2, 5, 10, 20}) {
    const lb::matrix_log_corr_bijector b(p);
    std::vector<double> u(b.free_size()), v(b.value_size()), w(b.scratch_size());
    for (double scale : {1.0, 10.0, 100.0}) {
      std::mt19937 gen(7);
      std::uniform_real_distribution<double> unif(-2.0, 2.0);
      for (int draw = 0; draw < 20; ++draw) {
        for (double& x : u) x = scale * unif(gen);
        b.inverse(u.data(), v.data(), w.data());
        double largest = 0.0;
        for (double x : v) largest = std::isfinite(x) ? std::fmax(largest, std::fabs(x)) : INFINITY;
        CHECK(largest <= 1.0 + 1e-12);
      }
    }
  }
}
