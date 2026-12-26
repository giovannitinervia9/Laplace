// Unit-level derivatives of mvpowerexp1_distrib over
// unstructured_pdmat<log_cholesky_bijector>.
#include "mv_unit_powerexp_common.hpp"

namespace {

namespace ld = laplace::distrib;
using Distrib = ld::mvpowerexp1_distrib<mv_unit_test::log_chol>;
using Gauss = ld::mvgaussian1_distrib<mv_unit_test::log_chol>;

constexpr double bound_kernel[6] = {5.0, 6.0, 7.0, 63.0, 170.0, 690.0};
constexpr double bound_blocks[6] = {6.0, 35.0, 27.0, 51.0, 150.0, 310.0};
constexpr double bound_random[6] = {14.0, 15.0, 16.0, 47.0, 18.0, 120.0};
constexpr double bound_gaussian[6] = {4.0, 4.0, 4.0, 4.0, 4.0, 4.0};

}  // namespace

TEST_CASE("mv_unit mvpowerexp1: against mpmath") {
  mv_unit_powerexp_test::check_mpmath<Distrib>("cov", "mvpowerexp1", bound_kernel, bound_blocks);
}

TEST_CASE("mv_unit mvpowerexp1: against the blocks") {
  mv_unit_powerexp_test::check_random<Distrib>(
      "mvpowerexp1", {1, 2, 4, 5}, 2026122601ULL, bound_random,
      [](int d) { return mv_unit_test::log_chol(d); });
}

TEST_CASE("mv_unit mvpowerexp1: at shape 1 against the Gaussian") {
  std::mt19937_64 rng(2026122601ULL);
  constexpr int A = 2;
  constexpr int nAB = A * (A + 1) / 2;
  double worst[6] = {};

  for (int d : {1, 3}) {
    const auto gcases = mv_unit_test::make_elliptical_cases(d, A, 6, false, rng);
    const int Pg = d + d * (d + 1) / 2;
    const int Pp = Pg + 1;

    std::vector<mv_unit_test::Case> pcases;
    pcases.reserve(gcases.size());
    for (const mv_unit_test::Case& gc : gcases) {
      mv_unit_test::Case pc;
      pc.d = d;
      pc.A = A;
      pc.y = gc.y;
      pc.par = gc.par;
      pc.par.push_back(1.0);
      pc.M.assign(static_cast<std::size_t>(Pp) * Pp, 0.0);
      for (int p = 0; p < Pg; ++p) {
        for (int q = 0; q < Pg; ++q) {
          pc.M[static_cast<std::size_t>(p) * Pp + q] = gc.M[static_cast<std::size_t>(p) * Pg + q];
        }
      }
      pc.xi.assign(static_cast<std::size_t>(A) * Pp, 0.0);
      for (int a = 0; a < A; ++a) {
        for (int p = 0; p < Pg; ++p) {
          pc.xi[static_cast<std::size_t>(a) * Pp + p] = gc.xi[static_cast<std::size_t>(a) * Pg + p];
        }
      }
      pcases.push_back(std::move(pc));
    }

    const ld::mv_unit_kernel<Gauss> gkern{Gauss{mv_unit_test::log_chol(d)}};
    const ld::mv_unit_kernel<Distrib> pkern{Distrib{mv_unit_test::log_chol(d)}};
    mv_unit_test::Outputs og, op;
    bool guard_g = false, guard_p = false;
    mv_unit_test::evaluate_cases(gkern, gcases, d, A, og, guard_g);
    mv_unit_test::evaluate_cases(pkern, pcases, d, A, op, guard_p);
    CHECK_MESSAGE(guard_g, "mvpowerexp1 gaussian d=" << d << " guard overwritten");
    CHECK_MESSAGE(guard_p, "mvpowerexp1 powerexp d=" << d << " guard overwritten");

    std::vector<double> d2_sub(static_cast<std::size_t>(Pg) * Pg);
    std::vector<double> C_sub(static_cast<std::size_t>(A) * Pg * Pg);
    for (std::size_t i = 0; i < gcases.size(); ++i) {
      for (int p = 0; p < Pg; ++p) {
        for (int q = 0; q < Pg; ++q) {
          d2_sub[static_cast<std::size_t>(p) * Pg + q] = op.d2[i][static_cast<std::size_t>(p) * Pp + q];
        }
      }
      for (int a = 0; a < A; ++a) {
        for (int p = 0; p < Pg; ++p) {
          for (int q = 0; q < Pg; ++q) {
            C_sub[(static_cast<std::size_t>(a) * Pg + p) * Pg + q] =
                op.C[i][(static_cast<std::size_t>(a) * Pp + p) * Pp + q];
          }
        }
      }
      worst[0] = std::fmax(worst[0], mv_unit_test::normwise_ulp(&op.value[i], &og.value[i], 1));
      worst[1] = std::fmax(worst[1], mv_unit_test::normwise_ulp(op.d1[i].data(), og.d1[i].data(), Pg));
      worst[2] = std::fmax(worst[2], mv_unit_test::normwise_ulp(d2_sub.data(), og.d2[i].data(), Pg * Pg));
      worst[3] = std::fmax(worst[3], mv_unit_test::normwise_ulp(op.c3[i].data(), og.c3[i].data(), Pg));
      worst[4] = std::fmax(worst[4], mv_unit_test::normwise_ulp(C_sub.data(), og.C[i].data(), A * Pg * Pg));
      worst[5] = std::fmax(worst[5], mv_unit_test::normwise_ulp(op.n[i].data(), og.n[i].data(), nAB));
    }
  }

  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("%-18s %-7s | %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g\n", "mvpowerexp1", "gauss",
                worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
  }
  for (int k = 0; k < 6; ++k) {
    CHECK_MESSAGE(worst[k] <= bound_gaussian[k],
                  "mvpowerexp1 gauss " << std::string(oname[k]) << ": " << worst[k] << " ulp");
  }
}
