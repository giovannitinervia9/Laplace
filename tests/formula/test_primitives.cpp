// Formula primitives and power derivatives (include/laplace/formula/primitives.hpp)
// against the mpmath references (tools/reference/formula_reference.py), evaluated in
// a Kokkos kernel on the default execution space.
#include <doctest/doctest.h>

#include "measure.hpp"

#include <laplace/formula/primitives.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

const std::string refdir = LAPLACE_REFERENCE_DIR;
namespace lf = laplace::formula;

constexpr const char* primitive_names[9] = {
    "plogis", "pnorm", "pgumbel", "pcloglog", "tanh",
    "softplus", "lgamma", "exprel", "reciprocal_gamma",
};

struct EvalPrimitive {
  KOKKOS_INLINE_FUNCTION double operator()(double code, double u) const {
    return lf::evaluate_primitive(static_cast<int>(code), u);
  }
};

struct EvalPowerDerivative {
  KOKKOS_INLINE_FUNCTION double operator()(double code, double t, double p) const {
    const int c = static_cast<int>(code);
    return lf::power_derivative(c / 8, c % 8, t, p);
  }
};

double power_scale(int j, int k, double t, double p) {
  // Coefficients c_0..c_j of prod_{m < j} (p - m + e) in powers of e, then q_i = i! * c_i.
  double c[7] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int m = 0; m < j; ++m) {
    const double pm = p - static_cast<double>(m);
    for (int d = m + 1; d >= 1; --d) c[d] = c[d] * pm + c[d - 1];
    c[0] *= pm;
  }
  const int imax = std::min(j, k);
  const double logt = std::log(t);
  const double tpj = std::pow(t, p - static_cast<double>(j));
  double sum = 0.0;
  double fact = 1.0;
  double binom = 1.0;
  for (int i = 0; i <= imax; ++i) {
    if (i > 0) {
      fact *= static_cast<double>(i);
      binom = binom * static_cast<double>(k - i + 1) / static_cast<double>(i);
    }
    const double qi = fact * c[i];
    const double lpow = (k - i == 0) ? 1.0 : std::pow(logt, k - i);
    sum += std::fabs(binom * qi * lpow) * tpj;
  }
  return sum;
}

}  // namespace

struct SpecialPrimitiveResults {
  double p_0_0_0_2p5 = 0.0;
  double p_0_k_0_2p5[6] = {};
  double p_0_k_0_0p3[6] = {};
  double p_1_0_0_1 = 0.0;
  double p_2_0_0_2 = 0.0;
  double p_3_0_0_2 = 0.0;
  double p_0_0_0_0 = 0.0;
  double p_0_0_0_m1 = 0.0;
  double p_0_1_0_m1 = 0.0;
  double p_1_0_0_0p5 = 0.0;
  double p_1_1_0_1 = 0.0;
  double p_3_1_0_2 = 0.0;
  double p_0_0_m2_0p5 = 0.0;
  double rg_0 = 0.0;
  double rg_d1_0 = 0.0;
  double rg_1 = 0.0;
  double rg_2 = 0.0;
  double rg_m0p5 = 0.0;
  double rg_200 = 0.0;
  double exprel_0 = 0.0;
  double exprel_d1_0 = 0.0;
  double rg_direct_1p3[7] = {};
  double rg_eval_1p3[7] = {};
};

SpecialPrimitiveResults evaluate_special_primitives_kernel() {
  const int exprel_c0 =
      laplace::formula::primitive_code(laplace::formula::formula_primitive::exprel, 0);
  const int exprel_c1 =
      laplace::formula::primitive_code(laplace::formula::formula_primitive::exprel, 1);
  Kokkos::Array<int, 7> rg_codes;
  for (int k = 0; k <= 6; ++k) {
    rg_codes[k] =
        laplace::formula::primitive_code(laplace::formula::formula_primitive::reciprocal_gamma, k);
  }

  Kokkos::View<SpecialPrimitiveResults*, bench::Exec::memory_space> d_res("special_prim", 1);
  Kokkos::parallel_for(
      "special_primitives", Kokkos::RangePolicy<bench::Exec>(0, 1), KOKKOS_LAMBDA(const int) {
        SpecialPrimitiveResults r;
        r.p_0_0_0_2p5 = laplace::formula::power_derivative(0, 0, 0.0, 2.5);
        for (int k = 1; k <= 6; ++k) {
          r.p_0_k_0_2p5[k - 1] = laplace::formula::power_derivative(0, k, 0.0, 2.5);
          r.p_0_k_0_0p3[k - 1] = laplace::formula::power_derivative(0, k, 0.0, 0.3);
        }
        r.p_1_0_0_1 = laplace::formula::power_derivative(1, 0, 0.0, 1.0);
        r.p_2_0_0_2 = laplace::formula::power_derivative(2, 0, 0.0, 2.0);
        r.p_3_0_0_2 = laplace::formula::power_derivative(3, 0, 0.0, 2.0);
        r.p_0_0_0_0 = laplace::formula::power_derivative(0, 0, 0.0, 0.0);
        r.p_0_0_0_m1 = laplace::formula::power_derivative(0, 0, 0.0, -1.0);
        r.p_0_1_0_m1 = laplace::formula::power_derivative(0, 1, 0.0, -1.0);
        r.p_1_0_0_0p5 = laplace::formula::power_derivative(1, 0, 0.0, 0.5);
        r.p_1_1_0_1 = laplace::formula::power_derivative(1, 1, 0.0, 1.0);
        r.p_3_1_0_2 = laplace::formula::power_derivative(3, 1, 0.0, 2.0);
        r.p_0_0_m2_0p5 = laplace::formula::power_derivative(0, 0, -2.0, 0.5);

        r.rg_0 = laplace::formula::reciprocal_gamma(0.0);
        r.rg_d1_0 = laplace::formula::reciprocal_gamma_d1(0.0);
        r.rg_1 = laplace::formula::reciprocal_gamma(1.0);
        r.rg_2 = laplace::formula::reciprocal_gamma(2.0);
        r.rg_m0p5 = laplace::formula::reciprocal_gamma(-0.5);
        r.rg_200 = laplace::formula::reciprocal_gamma(200.0);

        r.exprel_0 = laplace::formula::evaluate_primitive(exprel_c0, 0.0);
        r.exprel_d1_0 = laplace::formula::evaluate_primitive(exprel_c1, 0.0);

        const double a = 1.3;
        r.rg_direct_1p3[0] = laplace::formula::reciprocal_gamma(a);
        r.rg_direct_1p3[1] = laplace::formula::reciprocal_gamma_d1(a);
        r.rg_direct_1p3[2] = laplace::formula::reciprocal_gamma_d2(a);
        r.rg_direct_1p3[3] = laplace::formula::reciprocal_gamma_d3(a);
        r.rg_direct_1p3[4] = laplace::formula::reciprocal_gamma_d4(a);
        r.rg_direct_1p3[5] = laplace::formula::reciprocal_gamma_d5(a);
        r.rg_direct_1p3[6] = laplace::formula::reciprocal_gamma_d6(a);
        for (int k = 0; k <= 6; ++k) {
          r.rg_eval_1p3[k] = laplace::formula::evaluate_primitive(rg_codes[k], a);
        }
        d_res(0) = r;
      });
  auto h_res = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_res);
  return h_res(0);
}

TEST_CASE("formula primitives against mpmath") {
  // 1.5 times the errors measured with gcc
  constexpr double bound[9][7] = {
      {2.0, 2.3, 3.7, 6.3, 5.8, 14.0, 9.9},  // plogis
      {2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0},  // pnorm
      {2.0, 2.0, 8.2, 8.4, 7.1, 6.6, 150.0},  // pgumbel
      {2.4, 7.1, 8.2, 8.4, 7.1, 6.6, 97.0},  // pcloglog
      {2.1, 2.0, 2.6, 2.0, 2.7, 2.0, 11.0},  // tanh
      {2.0, 2.0, 2.4, 3.6, 6.3, 3.5, 14.0},  // softplus
      {2.0, 2.0, 2.0, 2.0, 2.0, 3.4, 6.3},  // lgamma
      {2.1, 3.0, 2.8, 4.0, 4.2, 3.4, 4.5},  // exprel
      {8.6, 5.6, 3.1, 7.2, 8.7, 11.0, 41.0},  // reciprocal_gamma
  };

  const auto r = bench::read_ref(refdir + "/formula_primitives.csv");
  const auto y = bench::eval_kernel(r.x, EvalPrimitive{});

  std::map<std::pair<int, double>, std::array<double, 7>> abs_hi;
  for (std::size_t i = 0; i < r.x.size(); ++i) {
    const int c = static_cast<int>(r.x[i][0]);
    const int p = c / 8;
    const int k = c % 8;
    const double u = r.x[i][1];
    auto& arr = abs_hi[{p, u}];
    arr[k] = std::max(arr[k], std::fabs(r.hi[i]));
  }

  double max_err[9][7] = {};
  double worst_u[9][7] = {};
  std::size_t n_bad[9][7] = {};
  std::size_t count[9][7] = {};

  for (std::size_t i = 0; i < r.x.size(); ++i) {
    const int c = static_cast<int>(r.x[i][0]);
    const int p = c / 8;
    const int k = c % 8;
    const double u = r.x[i][1];
    ++count[p][k];

    if (std::isfinite(r.hi[i]) && !std::isfinite(y[i])) {
      ++n_bad[p][k];
      continue;
    }
    const auto& h = abs_hi[{p, u}];
    double scale = h[k];
    if (k > 0) scale = std::max(scale, h[k - 1]);
    if (k < 6) scale = std::max(scale, h[k + 1]);
    const double e = std::fabs((y[i] - r.hi[i]) - r.lo[i]) / bench::ulp_of(scale);
    if (e > max_err[p][k]) {
      max_err[p][k] = e;
      worst_u[p][k] = u;
    }
  }

  const bool print_err = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int p = 0; p < 9; ++p) {
    for (int k = 0; k <= 6; ++k) {
      if (count[p][k] == 0) continue;
      INFO(std::string(primitive_names[p]), " order ", k, ": max ", max_err[p][k], " ulp at u = ", worst_u[p][k]);
      if (print_err) {
        std::printf("%s[%d]: max %.3g ulp at u = %.9g\n", primitive_names[p], k, max_err[p][k], worst_u[p][k]);
      }
      CHECK(n_bad[p][k] == 0);
      CHECK(max_err[p][k] <= bound[p][k]);
    }
  }
}

TEST_CASE("formula power derivatives against mpmath") {
  // 1.5 times the errors measured with gcc
  constexpr double bound[7] = {4.1, 13.0, 23.0, 38.0, 47.0, 50.0, 47.0};

  const auto r = bench::read_ref(refdir + "/formula_power.csv");
  const auto y = bench::eval_kernel(r.x, EvalPowerDerivative{});

  double max_err[7] = {};
  double worst_t[7] = {};
  double worst_p[7] = {};
  std::size_t n_bad[7] = {};

  for (std::size_t i = 0; i < r.x.size(); ++i) {
    const int c = static_cast<int>(r.x[i][0]);
    const int j = c / 8;
    const int k = c % 8;
    const int ord = j + k;
    const double t = r.x[i][1];
    const double p = r.x[i][2];

    const double scale = power_scale(j, k, t, p);
    if (scale == 0.0) {
      if (y[i] != 0.0) ++n_bad[ord];
      continue;
    }
    if (std::isfinite(r.hi[i]) && !std::isfinite(y[i])) {
      ++n_bad[ord];
      continue;
    }
    const double e = std::fabs((y[i] - r.hi[i]) - r.lo[i]) / bench::ulp_of(scale);
    if (e > max_err[ord]) {
      max_err[ord] = e;
      worst_t[ord] = t;
      worst_p[ord] = p;
    }
  }

  const bool print_err = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int ord = 0; ord <= 6; ++ord) {
    INFO("power order ", ord, ": max ", max_err[ord], " ulp at t = ", worst_t[ord], ", p = ", worst_p[ord]);
    if (print_err) {
      std::printf("power[%d]: max %.3g ulp at t = %.9g, p = %.9g\n", ord, max_err[ord], worst_t[ord], worst_p[ord]);
    }
    CHECK(n_bad[ord] == 0);
    CHECK(max_err[ord] <= bound[ord]);
  }
}

TEST_CASE("formula primitives special arguments") {
  const auto r = evaluate_special_primitives_kernel();
  constexpr double eps = std::numeric_limits<double>::epsilon();

  CHECK(r.p_0_0_0_2p5 == 0.0);
  for (int k = 1; k <= 6; ++k) {
    CHECK(r.p_0_k_0_2p5[k - 1] == 0.0);
    CHECK(r.p_0_k_0_0p3[k - 1] == 0.0);
  }
  CHECK(r.p_1_0_0_1 == 1.0);
  CHECK(r.p_2_0_0_2 == 2.0);
  CHECK(r.p_3_0_0_2 == 0.0);
  CHECK(r.p_0_0_0_0 == 1.0);
  CHECK((std::isinf(r.p_0_0_0_m1) && r.p_0_0_0_m1 > 0.0));
  CHECK((std::isinf(r.p_0_1_0_m1) && r.p_0_1_0_m1 < 0.0));
  CHECK((std::isinf(r.p_1_0_0_0p5) && r.p_1_0_0_0p5 > 0.0));
  CHECK((std::isinf(r.p_1_1_0_1) && r.p_1_1_0_1 < 0.0));
  CHECK((std::isinf(r.p_3_1_0_2) && r.p_3_1_0_2 > 0.0));
  CHECK(std::isnan(r.p_0_0_m2_0p5));

  CHECK(r.rg_0 == 0.0);
  CHECK(r.rg_d1_0 == 1.0);
  CHECK(std::fabs(r.rg_1 - 1.0) <= 4.0 * eps);
  CHECK(std::fabs(r.rg_2 - 1.0) <= 4.0 * eps);
  CHECK(std::isnan(r.rg_m0p5));
  CHECK((std::isfinite(r.rg_200) && (r.rg_200 == 0.0 || std::fabs(r.rg_200) < 1e-300)));

  CHECK(r.exprel_0 == 1.0);
  CHECK(r.exprel_d1_0 == 0.5);
  for (int k = 0; k <= 6; ++k) {
    CHECK(r.rg_direct_1p3[k] == r.rg_eval_1p3[k]);
  }
}
