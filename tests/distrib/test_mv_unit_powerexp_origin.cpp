// Unit kernels and triples of mvpowerexp1_distrib and mvpowerexp2_distrib at
// the radial kink y == mu.
#include "mv_unit_powerexp_common.hpp"
#include "mv_unit_triples_common.hpp"

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;

bool same_or_nonfinite(double a, double b) { return a == b || (!std::isfinite(a) && !std::isfinite(b)); }

int count_nonfinite(const std::vector<double>& v) {
  int n = 0;
  for (double x : v) {
    if (!std::isfinite(x)) ++n;
  }
  return n;
}

void check_finite_close(const double* got, const double* ref, int count, const char* label, double b,
                        const char* what) {
  double max_ref = 0.0;
  for (int i = 0; i < count; ++i) {
    if (std::isfinite(ref[i])) max_ref = std::fmax(max_ref, std::fabs(ref[i]));
  }
  const double scale = max_ref > 0.0 ? max_ref : 1.0;
  for (int i = 0; i < count; ++i) {
    if (!std::isfinite(ref[i])) continue;
    CHECK_MESSAGE(std::isfinite(got[i]), std::string(label) << " b=" << b << " " << std::string(what) << "[" << i
                                                            << "] not finite");
    CHECK_MESSAGE(std::fabs(got[i] - ref[i]) <= 1e-13 * scale,
                  std::string(label) << " b=" << b << " " << std::string(what) << "[" << i << "] diff="
                                     << std::fabs(got[i] - ref[i]) / scale);
  }
}

template <class Distrib>
void check_origin_log_chol(const char* label, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  constexpr int A = 2;
  const double shapes[] = {0.4, 0.5, 0.8, 1.0, 1.2, 2.0, 2.7};
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;

  for (int d : {1, 2, 3}) {
    const Distrib law{mv_unit_test::log_chol(d)};
    const ld::mv_unit_kernel<Distrib> kern{law};
    const ld::mv_unit_block_kernel<Distrib> blk{law};
    const int P = kern.param_size();
    const int nAB = A * (A + 1) / 2;

    for (double b : shapes) {
      auto cases = mv_unit_test::make_elliptical_cases(d, A, 1, true, rng);
      for (int k = 0; k < d; ++k) cases[0].y[k] = cases[0].par[k];
      cases[0].par.back() = b;

      mv_unit_test::Outputs ok, ob;
      bool guard_k = false, guard_b = false;
      mv_unit_test::evaluate_cases(kern, cases, d, A, ok, guard_k);
      mv_unit_test::evaluate_cases(blk, cases, d, A, ob, guard_b);
      CHECK_MESSAGE(guard_k, std::string(label) << " d=" << d << " b=" << b << " kernel guard overwritten");
      CHECK_MESSAGE(guard_b, std::string(label) << " d=" << d << " b=" << b << " block guard overwritten");

      CHECK_MESSAGE(same_or_nonfinite(ok.value[0], ob.value[0]),
                    std::string(label) << " d=" << d << " b=" << b << " value mismatch");
      for (int p = 0; p < P; ++p) {
        CHECK_MESSAGE(same_or_nonfinite(ok.d1[0][p], ob.d1[0][p]),
                      std::string(label) << " d=" << d << " b=" << b << " d1[" << p << "] mismatch");
        CHECK_MESSAGE(same_or_nonfinite(ok.c3[0][p], ob.c3[0][p]),
                      std::string(label) << " d=" << d << " b=" << b << " c3[" << p << "] mismatch");
      }
      for (int i = 0; i < P * P; ++i) {
        CHECK_MESSAGE(same_or_nonfinite(ok.d2[0][i], ob.d2[0][i]),
                      std::string(label) << " d=" << d << " b=" << b << " d2[" << i << "] mismatch");
      }
      for (int i = 0; i < A * P * P; ++i) {
        CHECK_MESSAGE(same_or_nonfinite(ok.C[0][i], ob.C[0][i]),
                      std::string(label) << " d=" << d << " b=" << b << " C[" << i << "] mismatch");
      }
      for (int i = 0; i < nAB; ++i) {
        CHECK_MESSAGE(same_or_nonfinite(ok.n[0][i], ob.n[0][i]),
                      std::string(label) << " d=" << d << " b=" << b << " n[" << i << "] mismatch");
      }

      CHECK_MESSAGE(std::isfinite(ok.value[0]), std::string(label) << " d=" << d << " b=" << b << " value not finite");
      for (int k = 0; k < d; ++k) {
        if (2.0 * b > 1.0) {
          CHECK_MESSAGE(ok.d1[0][k] == 0.0,
                        std::string(label) << " d=" << d << " b=" << b << " d1[" << k << "] expected 0");
        } else {
          CHECK_MESSAGE(!std::isfinite(ok.d1[0][k]),
                        std::string(label) << " d=" << d << " b=" << b << " d1[" << k << "] expected non-finite");
        }
        CHECK_MESSAGE(std::isfinite(ok.d2[0][k * P + k]) == (b >= 1.0),
                      std::string(label) << " d=" << d << " b=" << b << " d2[" << k << "," << k << "] finiteness");
      }
      for (int p = d; p < P; ++p) {
        CHECK_MESSAGE(std::isfinite(ok.d1[0][p]),
                      std::string(label) << " d=" << d << " b=" << b << " d1[" << p << "] not finite");
      }
      if (b == 2.7) {
        CHECK(count_nonfinite(ok.d1[0]) == 0);
        CHECK(count_nonfinite(ok.d2[0]) == 0);
        CHECK(count_nonfinite(ok.c3[0]) == 0);
        CHECK(count_nonfinite(ok.C[0]) == 0);
        CHECK(count_nonfinite(ok.n[0]) == 0);
      }
      if (print_errors) {
        std::printf("%-14s d=%d b=%3.1f | nonfinite c3=%d C=%d n=%d\n", label, d, b, count_nonfinite(ok.c3[0]),
                    count_nonfinite(ok.C[0]), count_nonfinite(ok.n[0]));
      }
    }
  }
}

template <class Distrib>
void check_origin_scaled(const char* label, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  constexpr int d = 2;
  constexpr int A = 2;
  constexpr int nAB = A * (A + 1) / 2;
  const Distrib law{sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d))};
  const ld::mv_unit_kernel<Distrib> kern{law};
  const ld::mv_unit_block_kernel<Distrib> blk{law};
  const int P = kern.param_size();

  for (double b : {1.0, 2.7}) {
    auto cases = sut::make_cases(d, P, A, 1, true, rng);
    for (int k = 0; k < d; ++k) cases[0].y[k] = cases[0].par[k];
    cases[0].par.back() = b;

    mv_unit_test::Outputs ok, ob;
    bool guard_k = false, guard_b = false;
    mv_unit_test::evaluate_cases(kern, cases, d, A, ok, guard_k);
    mv_unit_test::evaluate_cases(blk, cases, d, A, ob, guard_b);
    CHECK_MESSAGE(guard_k, std::string(label) << " b=" << b << " kernel guard overwritten");
    CHECK_MESSAGE(guard_b, std::string(label) << " b=" << b << " block guard overwritten");

    check_finite_close(&ok.value[0], &ob.value[0], 1, label, b, "value");
    check_finite_close(ok.d1[0].data(), ob.d1[0].data(), P, label, b, "d1");
    if (b == 2.7) {
      check_finite_close(ok.d2[0].data(), ob.d2[0].data(), P * P, label, b, "d2");
      check_finite_close(ok.c3[0].data(), ob.c3[0].data(), P, label, b, "c3");
      check_finite_close(ok.C[0].data(), ob.C[0].data(), A * P * P, label, b, "C");
      check_finite_close(ok.n[0].data(), ob.n[0].data(), nAB, label, b, "n");
    }
  }
}

template <class Distrib>
void check_origin_triples(const char* label, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr int d = 2;
  constexpr int T = 2;
  constexpr int A = 2;
  const Distrib law{mv_unit_triples_test::log_chol(d)};
  const int P = d + d * (d + 1) / 2 + 1;

  for (double b : {2.7, 1.2}) {
    mv_unit_triples_test::Case cs;
    cs.d = d;
    cs.P = P;
    cs.size = 0;
    cs.eta.resize(P);
    for (int k = 0; k < d; ++k) cs.eta[k] = nd(rng);
    for (int k = d; k < P - 1; ++k) cs.eta[k] = 0.25 * nd(rng);
    cs.eta[P - 1] = b;
    cs.y.assign(cs.eta.begin(), cs.eta.begin() + d);
    cs.link.assign(P, 0);
    cs.all_identity = true;
    cs.c.resize(T);
    for (double& v : cs.c) v = nd(rng);
    cs.U.resize(T * P);
    cs.V.resize(T * P);
    cs.W.resize(T * P);
    for (int k = 0; k < T * P; ++k) {
      cs.U[k] = nd(rng);
      cs.V[k] = nd(rng);
      cs.W[k] = nd(rng);
    }
    cs.xi.resize(A * P);
    for (double& v : cs.xi) v = nd(rng);

    std::vector<mv_unit_triples_test::Case> cases = {cs};
    std::vector<std::vector<double>> d4_out, d5_out;
    bool g4 = false, g5 = false;
    mv_unit_triples_test::evaluate_triples(law, cases, false, 4, A, 0, d4_out, g4);
    mv_unit_triples_test::evaluate_triples(law, cases, false, 5, A, 0, d5_out, g5);
    CHECK_MESSAGE((g4 && g5), std::string(label) << " b=" << b << " triples guard overwritten");

    if (b == 2.7) {
      double lz[7]{};
      ld::detail_mvpowerexp::log_z_dk(d, 2.7, 5, lz);
      double sum_t = 0.0;
      for (int t = 0; t < T; ++t) {
        sum_t += cs.c[t] * cs.U[t * P + (P - 1)] * cs.V[t * P + (P - 1)] * cs.W[t * P + (P - 1)];
      }
      double ref4[2];
      double max4 = 0.0;
      for (int a = 0; a < A; ++a) {
        ref4[a] = -lz[4] * sum_t * cs.xi[a * P + (P - 1)];
        max4 = std::fmax(max4, std::fabs(ref4[a]));
      }
      const double scale4 = max4 > 0.0 ? max4 : 1.0;
      for (int a = 0; a < A; ++a) {
        CHECK_MESSAGE(std::fabs(d4_out[0][a] - ref4[a]) <= 1e-12 * scale4,
                      std::string(label) << " d4[" << a << "] rel=" << std::fabs(d4_out[0][a] - ref4[a]) / scale4);
      }

      const int pairs[3][2] = {{0, 0}, {0, 1}, {1, 1}};
      double ref5[3];
      double max5 = 0.0;
      for (int k = 0; k < 3; ++k) {
        const int a = pairs[k][0];
        const int b2 = pairs[k][1];
        ref5[k] = -lz[5] * sum_t * cs.xi[a * P + (P - 1)] * cs.xi[b2 * P + (P - 1)];
        max5 = std::fmax(max5, std::fabs(ref5[k]));
      }
      const double scale5 = max5 > 0.0 ? max5 : 1.0;
      for (int k = 0; k < 3; ++k) {
        CHECK_MESSAGE(std::fabs(d5_out[0][k] - ref5[k]) <= 1e-12 * scale5,
                      std::string(label) << " d5[" << k << "] rel=" << std::fabs(d5_out[0][k] - ref5[k]) / scale5);
      }
    } else {
      for (int a = 0; a < A; ++a) {
        CHECK_MESSAGE(std::isnan(d4_out[0][a]), std::string(label) << " b=1.2 d4[" << a << "] expected NaN");
      }
      for (int k = 0; k < 3; ++k) {
        CHECK_MESSAGE(std::isnan(d5_out[0][k]), std::string(label) << " b=1.2 d5[" << k << "] expected NaN");
      }
    }
  }
}

// d = 1, unit scale, b = 2: log f = const - (y - mu)^4 / 2, whose fourth derivative in mu is -12 at y == mu too.
template <class Distrib>
void check_origin_quartic(const char* label) {
  const Distrib law{mv_unit_test::log_chol(1)};
  mv_unit_test::Case c;
  c.y = {0.3};
  c.par = {0.3, 0.0, 2.0};
  c.A = 1;
  c.M = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  c.xi = {1.0, 0.0, 0.0};
  mv_unit_test::Outputs ok, ob;
  bool guard_k = false, guard_b = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<Distrib>{law}, {c}, 1, 1, ok, guard_k);
  mv_unit_test::evaluate_cases(ld::mv_unit_block_kernel<Distrib>{law}, {c}, 1, 1, ob, guard_b);
  CHECK((guard_k && guard_b));
  CHECK_MESSAGE(std::fabs(ok.n[0][0] + 12.0) <= 1e-13, std::string(label) << " kernel n = " << ok.n[0][0]);
  CHECK_MESSAGE(std::fabs(ob.n[0][0] + 12.0) <= 1e-13, std::string(label) << " blocks n = " << ob.n[0][0]);
}

}  // namespace

TEST_CASE("mv_unit mvpowerexp origin: the fourth derivative at shape 2") {
  check_origin_quartic<ld::mvpowerexp1_distrib<mv_unit_test::log_chol>>("mvpowerexp1");
  check_origin_quartic<ld::mvpowerexp2_distrib<mv_unit_test::log_chol>>("mvpowerexp2");
}

TEST_CASE("mv_unit mvpowerexp origin: log_chol against blocks") {
  check_origin_log_chol<ld::mvpowerexp1_distrib<mv_unit_test::log_chol>>("mvpowerexp1", 2026122631ULL);
  check_origin_log_chol<ld::mvpowerexp2_distrib<mv_unit_test::log_chol>>("mvpowerexp2", 2026122632ULL);
}

TEST_CASE("mv_unit mvpowerexp origin: scaled ar1 against blocks") {
  check_origin_scaled<ld::mvpowerexp1_distrib<sut::scaled<lp::ar1_pdmat>>>("scaled mvpowerexp1", 2026122633ULL);
  check_origin_scaled<ld::mvpowerexp2_distrib<sut::scaled<lp::ar1_pdmat>>>("scaled mvpowerexp2", 2026122634ULL);
}

TEST_CASE("mv_unit mvpowerexp origin: triples at y == mu") {
  check_origin_triples<ld::mvpowerexp1_distrib<mv_unit_triples_test::log_chol>>("triples mvpowerexp1", 2026122635ULL);
  check_origin_triples<ld::mvpowerexp2_distrib<mv_unit_triples_test::log_chol>>("triples mvpowerexp2", 2026122636ULL);
}
