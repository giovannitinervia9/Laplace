// Checks of the kernels of units with missing components (mv_unit_incomplete_kernel, mv_unit_incomplete_triples and
// mv_unit_incomplete_expected_info), shared by the Gaussian and the Student t.
#pragma once

#include "mv_unit_common.hpp"
#include "mv_unit_triples_common.hpp"

#include <laplace/distrib/multivariate_unit_missing.hpp>

#include <limits>

namespace mv_unit_missing_test {

namespace ld = laplace::distrib;
using mv_unit_test::Case;
using mv_unit_test::log_chol;
using mv_unit_test::normwise_ulp;
using mv_unit_test::Outputs;

template <class D>
struct missing_triples : ld::mv_unit_incomplete_triples<D> {
  LAPLACE_HD explicit missing_triples(const D& law) : ld::mv_unit_incomplete_triples<D>(law, true) {}
};

inline void worst_errors(const Outputs& out, std::size_t i, const Case& c, int P, double w[6]) {
  const int A = c.A, np = P * (P + 1) / 2;
  const auto d2 = mv_unit_test::unpack_sym(c.d2, P);
  std::vector<double> C;
  for (int a = 0; a < A; ++a) {
    const auto full = mv_unit_test::unpack_sym({c.C.begin() + a * np, c.C.begin() + (a + 1) * np}, P);
    C.insert(C.end(), full.begin(), full.end());
  }
  w[0] = std::fmax(w[0], normwise_ulp(&out.value[i], &c.value, 1));
  w[1] = std::fmax(w[1], normwise_ulp(out.d1[i].data(), c.d1.data(), P));
  w[2] = std::fmax(w[2], normwise_ulp(out.d2[i].data(), d2.data(), P * P));
  w[3] = std::fmax(w[3], normwise_ulp(out.c3[i].data(), c.c3.data(), P));
  w[4] = std::fmax(w[4], normwise_ulp(out.C[i].data(), C.data(), A * P * P));
  w[5] = std::fmax(w[5], normwise_ulp(out.n[i].data(), c.n.data(), A * (A + 1) / 2));
}

// Orders 0 to 4 against the references of `file`; with `direct`, through the kernel of the observed components even
// where the response is complete.
template <class D>
void check_kernel(const char* file, const char* law, const char* form, const char* label, bool direct,
                  const double bound[6]) {
  std::map<int, std::vector<Case>> by_d;
  for (const Case& c : mv_unit_test::read_cases(std::string(LAPLACE_REFERENCE_DIR) + file, law, form))
    by_d[c.d].push_back(c);
  REQUIRE(!by_d.empty());
  double w[6] = {};
  for (const auto& [d, cs] : by_d) {
    const D dist{log_chol(d)};
    Outputs out;
    bool guard = false;
    int P = 0;
    if (direct) {
      const typename ld::mv_unit_missing_rule<D>::kernel k(d);
      P = k.param_size();
      mv_unit_test::evaluate_cases(k, cs, d, cs[0].A, out, guard);
    } else {
      const ld::mv_unit_incomplete_kernel<D> k(dist, true);
      P = k.param_size();
      mv_unit_test::evaluate_cases(k, cs, d, cs[0].A, out, guard);
    }
    CHECK(guard);
    for (std::size_t i = 0; i < cs.size(); ++i) worst_errors(out, i, cs[i], P, w);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("%s value %.3g d1 %.3g d2 %.3g c3 %.3g C %.3g n %.3g\n", label, w[0], w[1], w[2], w[3], w[4], w[5]);
  for (int k = 0; k < 6; ++k) CHECK_MESSAGE(w[k] <= bound[k], std::string(label) << " output " << k << ": " << w[k]);
}

template <class D>
void check_triples(const char* law, const char* form, const char* label, double bound_d4, double bound_d5) {
  mv_unit_triples_test::run_triples_check<D, missing_triples<D>>(
      law, form, label, bound_d4, bound_d5, [](int d, int) { return D{log_chol(d)}; }, "/mv_unit_triples_missing.csv");
}

// A unit without observed components: the value and every derivative are exactly 0.
template <class D>
void check_nothing_observed(bool has_shape) {
  std::mt19937_64 rng(20261224);
  auto cs = mv_unit_test::make_elliptical_cases(3, 2, 2, has_shape, rng);
  for (auto& c : cs)
    for (double& y : c.y) y = std::numeric_limits<double>::quiet_NaN();
  const D dist{log_chol(3)};
  Outputs out;
  bool guard = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_incomplete_kernel<D>(dist, true), cs, 3, 2, out, guard);
  CHECK(guard);
  double big = 0.0;
  auto add = [&](const std::vector<double>& v) {
    for (double t : v) big = std::fmax(big, t == t ? std::fabs(t) : INFINITY);
  };
  add(out.value);
  for (std::size_t i = 0; i < cs.size(); ++i) add(out.d1[i]), add(out.d2[i]), add(out.c3[i]), add(out.C[i]), add(out.n[i]);
  CHECK(big == 0.0);
}

struct info_errors {
  double complete = 0.0, integral = 0.0;
};

// The expected information of the observed components: with a complete response against mv_unit_expected_info(), with
// missing components against the integral of minus the Hessian over the observed ones, by the trapezoidal rule in t,
// y = mu + s sinh(t).
template <class D>
info_errors expected_info_errors(bool has_shape, double t_max, double step) {
  std::mt19937_64 rng(20261225);
  const int d = 3;
  const Case c = mv_unit_test::make_elliptical_cases(d, 0, 1, has_shape, rng)[0];
  const D law{log_chol(d)};
  const ld::mv_unit_incomplete_kernel<D> kernel(law, true);
  const int P = kernel.param_size();
  const double nan = std::numeric_limits<double>::quiet_NaN();

  const int ws = std::max(ld::mv_unit_incomplete_expected_info_scratch_size(law),
                          ld::mv_unit_expected_info_scratch_size(law));
  auto info = [&](const std::vector<double>& y, bool complete_law) {
    Kokkos::View<double*> yv("y", d), par("par", P), I("I", P * P), w("w", ws);
    auto hy = Kokkos::create_mirror_view(yv);
    auto hp = Kokkos::create_mirror_view(par);
    for (int j = 0; j < d; ++j) hy(j) = y[j];
    for (int j = 0; j < P; ++j) hp(j) = c.par[j];
    Kokkos::deep_copy(yv, hy);
    Kokkos::deep_copy(par, hp);
    Kokkos::parallel_for(
        "mv_unit_missing_info", 1, KOKKOS_LAMBDA(int) {
          if (complete_law) ld::mv_unit_expected_info(law, par.data(), I.data(), w.data());
          else ld::mv_unit_incomplete_expected_info(law, yv.data(), par.data(), I.data(), w.data());
        });
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), I);
    return std::vector<double>(h.data(), h.data() + P * P);
  };

  info_errors e;
  e.complete = normwise_ulp(info(c.y, false).data(), info(c.y, true).data(), P * P);

  for (const std::vector<int>& obs : {std::vector<int>{1}, std::vector<int>{2}, std::vector<int>{0, 2}}) {
    std::vector<double> y(d, nan);
    for (int j : obs) y[j] = 0.0;
    const auto I = info(y, false);
    const int m = static_cast<int>(std::lround(2 * t_max / step)) + 1;
    const int n = obs.size() == 1 ? m : m * m;
    const int j0 = obs[0], j1 = obs.back();
    Kokkos::View<double*> par("par", P), sum("sum", P * P);
    auto hp = Kokkos::create_mirror_view(par);
    for (int j = 0; j < P; ++j) hp(j) = c.par[j];
    Kokkos::deep_copy(par, hp);
    const int kws = kernel.scratch_size(2, 0);
    Kokkos::View<double**, Kokkos::LayoutRight> work("work", n, d + P * P + kws);
    Kokkos::parallel_for(
        "mv_unit_missing_integral", n, KOKKOS_LAMBDA(int q) {
          double* const yq = &work(q, 0);
          double* const H = yq + d;
          for (int j = 0; j < d; ++j) yq[j] = nan;
          const double t0 = -t_max + step * (q % m), t1 = -t_max + step * (q / m);
          yq[j0] = par(j0) + Kokkos::sinh(t0);
          double jac = step * Kokkos::cosh(t0);
          if (j1 != j0) {
            yq[j1] = par(j1) + Kokkos::sinh(t1);
            jac *= step * Kokkos::cosh(t1);
          }
          const auto u = kernel.prepare(yq, par.data(), 2, 0, H + P * P);
          kernel.d2(u, H);
          const double f = jac * Kokkos::exp(kernel.value(u));
          for (int k = 0; k < P * P; ++k) Kokkos::atomic_add(&sum(k), -f * H[k]);
        });
    auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sum);
    double big = 0.0, diff = 0.0;
    for (int k = 0; k < P * P; ++k) {
      big = std::fmax(big, std::fabs(I[k]));
      diff = std::fmax(diff, std::fabs(I[k] - hs(k)));
    }
    e.integral = std::fmax(e.integral, diff / big);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("expected information: complete %.3g ulp, integral %.3g\n", e.complete, e.integral);
  return e;
}

}  // namespace mv_unit_missing_test
