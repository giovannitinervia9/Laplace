// Reference and edge checks for the unit kernel of a censored Gaussian copula.
#include "copula_unit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_copula_censored.csv";
using corr = lp::unstructured_corr_pdmat;
using ar1_inverse = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;

using cov_two = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, ld::gamma1_distrib>;
using cov_three = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::weibull_distrib, ld::student_t1_distrib,
                                                ld::gamma1_distrib>;
using cov_same = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gamma1_distrib, ld::student_t1_distrib,
                                               ld::gaussian1_distrib>;
using prec_three = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<ar1_inverse>, ld::gamma1_distrib,
                                                 ld::student_t1_distrib, ld::gaussian1_distrib>;

using cens_two = ld::mv_censored_distrib<cov_two>;
using cens_three = ld::mv_censored_distrib<cov_three>;
using cens_same = ld::mv_censored_distrib<cov_same>;
using cens_prec = ld::mv_censored_distrib<prec_three>;

const cov_two two_law(corr(2), {0, 1});
const cov_two four_law(corr(4), {0, 1, 0, 1});
const cov_three three_law(corr(3), {0, 1, 2});
const cov_same same_law(corr(3), {0, 1, 2});
const prec_three prec_law(ar1_inverse(lp::ar1_pdmat(3)), {0, 1, 2});

// Units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_two[6] = {4, 16, 60, 250, 250, 700};
constexpr double bound_three[6] = {4, 12, 25, 80, 80, 120};
constexpr double bound_four[6] = {4, 4, 6, 30, 6, 20};
constexpr double bound_prec[6] = {4, 6, 20, 100, 20, 120};
constexpr double bound_same[6] = {4, 4, 6, 4, 10, 4};

const double inf = std::numeric_limits<double>::infinity();
const double nan_ = std::numeric_limits<double>::quiet_NaN();

void invert_packed_3x3(const double* packed_in, double* packed_out) {
  double a[3][3] = {};
  double inv[3][3] = {};
  for (int i = 0; i < 3; ++i) {
    inv[i][i] = 1.0;
    for (int j = 0; j <= i; ++j) {
      const double v = packed_in[lp::packed_index(i, j)];
      a[i][j] = v;
      a[j][i] = v;
    }
  }
  for (int k = 0; k < 3; ++k) {
    const double piv = a[k][k];
    for (int j = 0; j < 3; ++j) {
      a[k][j] /= piv;
      inv[k][j] /= piv;
    }
    for (int i = 0; i < 3; ++i) {
      if (i == k) continue;
      const double f = a[i][k];
      for (int j = 0; j < 3; ++j) {
        a[i][j] -= f * a[k][j];
        inv[i][j] -= f * inv[k][j];
      }
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j <= i; ++j) {
      packed_out[lp::packed_index(i, j)] = 0.5 * (inv[i][j] + inv[j][i]);
    }
  }
}

std::vector<double> leading_block(const std::vector<double>& mat, int stride, int offset, int n) {
  std::vector<double> block(std::size_t(n) * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      block[std::size_t(i) * n + j] = mat[std::size_t(offset) + std::size_t(i) * stride + j];
    }
  }
  return block;
}

double contract_square(const std::vector<double>& m, const std::vector<double>& mat, int offset, int P) {
  double s = 0.0;
  for (int k = 0; k < P * P; ++k) s += m[k] * mat[std::size_t(offset) + k];
  return s;
}

double richardson_diff(double fp1, double fm1, double fp2, double fm2, double h) {
  return (4.0 * (fp1 - fm1) / (2.0 * h) - (fp2 - fm2) / (4.0 * h)) / 3.0;
}

double rel_max_diff(const std::vector<double>& got, const std::vector<double>& fd) {
  double max_got = 0.0;
  double max_diff = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = std::fabs(got[i]);
    const double d = std::fabs(got[i] - fd[i]);
    if (!(d >= 0.0)) return inf;
    if (g > max_got) max_got = g;
    if (d > max_diff) max_diff = d;
  }
  return max_diff / (max_got > 0.0 ? max_got : 1.0);
}

}  // namespace

static_assert(!ld::mv_unit_has_triples<cens_two>);
static_assert(ld::mv_unit_admits_missing<cens_two>);
static_assert(ld::distrib_is_censored<cens_two>());

TEST_CASE("copula unit censored: two components") {
  copula_unit_test::check_copula_cases(cens_two(two_law), "cens_two", "cov", bound_two, file);
}

TEST_CASE("copula unit censored: three components") {
  copula_unit_test::check_copula_cases(cens_three(three_law), "cens_three", "cov", bound_three, file);
}

TEST_CASE("copula unit censored: four components") {
  copula_unit_test::check_copula_cases(cens_two(four_law), "cens_four", "cov", bound_four, file);
}

TEST_CASE("copula unit censored: precision form") {
  copula_unit_test::check_copula_cases(cens_prec(prec_law), "cens_prec", "prec", bound_prec, file);
}

TEST_CASE("copula unit censored: records with both ends equal match the plain kernel") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/distrib_elliptical_copula.csv";
  auto cs = mv_unit_test::read_cases(path, "weibull_student_gamma_corr", "cov");
  REQUIRE(!cs.empty());
  mv_unit_test::Outputs plain, cens;
  bool g1 = false, g2 = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<cov_three>(three_law), cs, 3, cs[0].A, plain, g1);
  for (mv_unit_test::Case& c : cs) {
    const std::vector<double> y = c.y;
    c.y.insert(c.y.end(), y.begin(), y.end());
  }
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<cens_three>(cens_three(three_law)), cs, 3, cs[0].A, cens, g2);
  CHECK(g1);
  CHECK(g2);
  CHECK(plain.value == cens.value);
  CHECK(plain.d1 == cens.d1);
  CHECK(plain.d2 == cens.d2);
  CHECK(plain.c3 == cens.c3);
  CHECK(plain.C == cens.C);
  CHECK(plain.n == cens.n);
}

TEST_CASE("copula unit censored: ends at the border of the support") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/" + file;
  const auto ref = mv_unit_test::read_cases(path, "cens_two", "cov");
  REQUIRE(!ref.empty());
  const mv_unit_test::Case& base = ref[0];
  const double y0 = base.y[0];
  const double c = 1.5;

  const std::vector<std::vector<double>> records = {
      {y0, 0.0, y0, c},          // 0: gamma (0, c)
      {y0, -inf, y0, c},         // 1: gamma (-inf, c)
      {y0, -1.0, y0, inf},       // 2: gamma (-1, +inf)
      {y0, 0.0, y0, inf},        // 3: gamma (0, +inf)
      {y0, nan_, y0, nan_},      // 4: gamma (NaN, NaN)
      {y0, -inf, y0, 0.0},       // 5: gamma (-inf, 0)
      {y0, -inf, y0, -1.0},      // 6: gamma (-inf, -1)
      {y0, 1.0, y0, 2.0},        // 7: gamma (1, 2)
      {y0, 2.0, y0, 1.0},        // 8: gamma (2, 1)
      {nan_, nan_, nan_, nan_},  // 9: both components missing
  };
  std::vector<mv_unit_test::Case> cs;
  cs.reserve(records.size());
  for (const auto& r : records) {
    mv_unit_test::Case item = base;
    item.y = r;
    cs.push_back(item);
  }
  mv_unit_test::Outputs out;
  bool guard = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<cens_two>(cens_two(two_law)), cs, 2, base.A, out, guard);
  CHECK(guard);

  auto same_bits = [&](std::size_t a, std::size_t b) {
    CHECK(out.value[a] == out.value[b]);
    CHECK(out.d1[a] == out.d1[b]);
    CHECK(out.d2[a] == out.d2[b]);
    CHECK(out.c3[a] == out.c3[b]);
    CHECK(out.C[a] == out.C[b]);
    CHECK(out.n[a] == out.n[b]);
  };
  same_bits(0, 1);
  same_bits(2, 4);
  same_bits(3, 4);

  for (std::size_t i : {5u, 6u}) {
    CHECK(out.value[i] == -inf);
    CHECK(std::isnan(out.d1[i][0]));
  }
  CHECK(std::isnan(out.value[7]));
  CHECK(std::isnan(out.d1[7][0]));
  CHECK(std::isnan(out.value[8]));

  CHECK(out.value[9] == 0.0);
  for (double t : out.d1[9]) CHECK(t == 0.0);
  for (double t : out.d2[9]) CHECK(t == 0.0);
}

TEST_CASE("copula unit censored: records checked on the host") {
  const cens_two law2(two_law);
  const cens_two law4(four_law);
  auto message = [](const cens_two& law, const std::vector<double>& r, int size) {
    try {
      law.check_records(static_cast<int>(r.size()) / size, size, r.data(), nullptr);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const std::vector<double> ok = {0.5, 1.2, 0.5, 1.2};
  auto with = [&](std::vector<double> r) {
    std::vector<double> s = ok;
    s.insert(s.end(), r.begin(), r.end());
    return s;
  };
  CHECK(message(law2, with({0.5, 0.0, 0.5, 1.5}), 4) == "");
  CHECK(message(law2, with({0.0, 1.0, 1.0, 1.0}), 4).find("both ends are finite") != std::string::npos);
  CHECK(message(law2, with({0.5, -inf, 0.5, -1.0}), 4).find("no value of the component's law") != std::string::npos);
  CHECK(message(law4, {-inf, -inf, -inf, -inf, 1.0, 1.0, 1.0, 1.0}, 8)
            .find("has 4 components known on one side only, censored or binary; at most 3 are admitted") !=
        std::string::npos);
  CHECK(message(law2, {0.5, -inf, 0.5, inf, 0.3, nan_, 0.3, nan_}, 4).find("is missing in every unit") !=
        std::string::npos);
  CHECK(message(law2, with({nan_, 1.0, 1.0, 1.0}), 4).find("the lower end is NaN") != std::string::npos);
}

// Three censored components have no row in the reference file: the correlation matrix of this structure has a zero
// between components 0 and 2, and is then not a diagonal matrix plus l l', which the quadrature of the reference values needs.
TEST_CASE("copula unit censored: three censored components in the precision form") {
  constexpr int d = 3;
  constexpr int P = 8;
  constexpr int P_cov = 10;
  constexpr int P_comp = 7;
  constexpr int A = 2;
  constexpr int nAB = A * (A + 1) / 2;

  const std::vector<double> par = {1.7, 0.45, -0.3, 1.2, 6.0, 0.4, 0.9, 0.55};
  const std::vector<double> record = {1.9, 0.1, -inf, inf, inf, 0.8};
  const std::vector<double> xi = {
      1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.5, 1.0,
      -0.25, 1.0, 0.5, -0.75, 0.5, 1.0, -1.0, 0.5,
  };
  const double u[P] = {0.5, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 1.0};
  const double v[P] = {1.0, -0.25, 0.5, 1.0, -0.5, 0.25, 0.5, -0.75};
  std::vector<double> M(std::size_t(P) * P, 0.0);
  for (int i = 0; i < P; ++i) {
    for (int j = 0; j < P; ++j) {
      M[std::size_t(i) * P + j] = u[i] * u[j] - 0.5 * v[i] * v[j];
    }
  }

  const ld::mv_unit_kernel<cens_prec> prec_kern{cens_prec(prec_law)};
  const ld::mv_unit_kernel<cens_same> cov_kern{cens_same(same_law)};

  // 1. Compare value and component-parameter derivatives against the covariance form at the same correlation matrix.
  const ar1_inverse prec_struct{lp::ar1_pdmat(d)};
  const double eta_arr[1] = {par[P_comp]};
  double Q_packed[6] = {};
  std::vector<double> w_struct(std::size_t(prec_struct.scratch_size()), 0.0);
  prec_struct.matrix(eta_arr, Q_packed, w_struct.data());

  double R_packed[6] = {};
  invert_packed_3x3(Q_packed, R_packed);
  double theta_cov[3] = {};
  corr(d).params_from_matrix(R_packed, theta_cov);

  std::vector<double> par_cov(P_cov, 0.0);
  for (int i = 0; i < P_comp; ++i) par_cov[i] = par[i];
  for (int i = 0; i < 3; ++i) par_cov[P_comp + i] = theta_cov[i];

  std::vector<double> M_prec0(std::size_t(P) * P, 0.0);
  std::vector<double> M_cov(std::size_t(P_cov) * P_cov, 0.0);
  for (int i = 0; i < P_comp; ++i) {
    for (int j = 0; j < P_comp; ++j) {
      const double mij = M[std::size_t(i) * P + j];
      M_prec0[std::size_t(i) * P + j] = mij;
      M_cov[std::size_t(i) * P_cov + j] = mij;
    }
  }
  std::vector<double> xi_prec0(std::size_t(A) * P, 0.0);
  std::vector<double> xi_cov(std::size_t(A) * P_cov, 0.0);
  for (int a = 0; a < A; ++a) {
    for (int j = 0; j < P_comp; ++j) {
      const double xaj = xi[std::size_t(a) * P + j];
      xi_prec0[std::size_t(a) * P + j] = xaj;
      xi_cov[std::size_t(a) * P_cov + j] = xaj;
    }
  }

  mv_unit_test::Case c_prec0;
  c_prec0.d = d;
  c_prec0.A = A;
  c_prec0.y = record;
  c_prec0.par = par;
  c_prec0.M = M_prec0;
  c_prec0.xi = xi_prec0;

  mv_unit_test::Case c_cov;
  c_cov.d = d;
  c_cov.A = A;
  c_cov.y = record;
  c_cov.par = par_cov;
  c_cov.M = M_cov;
  c_cov.xi = xi_cov;

  mv_unit_test::Outputs out_prec0, out_cov;
  bool g_prec0 = false, g_cov = false;
  mv_unit_test::evaluate_cases(prec_kern, {c_prec0}, d, A, out_prec0, g_prec0);
  mv_unit_test::evaluate_cases(cov_kern, {c_cov}, d, A, out_cov, g_cov);
  CHECK(g_prec0);
  CHECK(g_cov);

  double err_same[6] = {};
  err_same[0] = mv_unit_test::normwise_ulp(&out_prec0.value[0], &out_cov.value[0], 1);
  err_same[1] = mv_unit_test::normwise_ulp(out_prec0.d1[0].data(), out_cov.d1[0].data(), P_comp);
  const auto d2_prec7 = leading_block(out_prec0.d2[0], P, 0, P_comp);
  const auto d2_cov7 = leading_block(out_cov.d2[0], P_cov, 0, P_comp);
  err_same[2] = mv_unit_test::normwise_ulp(d2_prec7.data(), d2_cov7.data(), P_comp * P_comp);
  err_same[3] = mv_unit_test::normwise_ulp(out_prec0.c3[0].data(), out_cov.c3[0].data(), P_comp);
  for (int a = 0; a < A; ++a) {
    const auto C_prec7 = leading_block(out_prec0.C[0], P, a * P * P, P_comp);
    const auto C_cov7 = leading_block(out_cov.C[0], P_cov, a * P_cov * P_cov, P_comp);
    err_same[4] = std::fmax(err_same[4], mv_unit_test::normwise_ulp(C_prec7.data(), C_cov7.data(), P_comp * P_comp));
  }
  err_same[5] = mv_unit_test::normwise_ulp(out_prec0.n[0].data(), out_cov.n[0].data(), nAB);

  MESSAGE(std::string("prec3 vs cov_same ulp: value=") << err_same[0] << " d1=" << err_same[1]
                                                       << " d2=" << err_same[2] << " c3=" << err_same[3]
                                                       << " C=" << err_same[4] << " n=" << err_same[5]);
  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};
  for (int k = 0; k < 6; ++k) {
    CHECK_MESSAGE(err_same[k] <= bound_same[k],
                  std::string("prec3 vs cov_same ") << std::string(oname[k]) << ": " << err_same[k] << " ulp");
  }

  // 2. Check every derivative, including eta, against fourth-order central differences.
  constexpr double h = 1e-3;
  mv_unit_test::Case base;
  base.d = d;
  base.A = A;
  base.y = record;
  base.par = par;
  base.M = M;
  base.xi = xi;

  std::vector<mv_unit_test::Case> fd_cases;
  fd_cases.reserve(1 + 4 * (P + A));
  fd_cases.push_back(base);

  auto push_dir = [&](const double* dir) {
    const double steps[4] = {h, -h, 2.0 * h, -2.0 * h};
    for (double s : steps) {
      mv_unit_test::Case item = base;
      for (int p = 0; p < P; ++p) item.par[p] += s * dir[p];
      fd_cases.push_back(std::move(item));
    }
  };
  for (int p = 0; p < P; ++p) {
    double e[P] = {};
    e[p] = 1.0;
    push_dir(e);
  }
  for (int a = 0; a < A; ++a) push_dir(&xi[std::size_t(a) * P]);

  mv_unit_test::Outputs out_fd;
  bool g_fd = false;
  mv_unit_test::evaluate_cases(prec_kern, fd_cases, d, A, out_fd, g_fd);
  CHECK(g_fd);

  auto coord_idx = [](int p, int s) -> std::size_t { return 1 + std::size_t(p) * 4 + std::size_t(s); };
  auto dir_idx = [](int a, int s) -> std::size_t { return 1 + std::size_t(P + a) * 4 + std::size_t(s); };

  std::vector<double> d1_fd(P, 0.0);
  for (int p = 0; p < P; ++p) {
    d1_fd[p] = richardson_diff(out_fd.value[coord_idx(p, 0)], out_fd.value[coord_idx(p, 1)],
                               out_fd.value[coord_idx(p, 2)], out_fd.value[coord_idx(p, 3)], h);
  }

  std::vector<double> d2_fd(std::size_t(P) * P, 0.0);
  for (int p = 0; p < P; ++p) {
    for (int q = 0; q < P; ++q) {
      d2_fd[std::size_t(p) * P + q] =
          richardson_diff(out_fd.d1[coord_idx(q, 0)][p], out_fd.d1[coord_idx(q, 1)][p],
                          out_fd.d1[coord_idx(q, 2)][p], out_fd.d1[coord_idx(q, 3)][p], h);
    }
  }

  std::vector<double> C_fd(std::size_t(A) * P * P, 0.0);
  for (int a = 0; a < A; ++a) {
    for (int p = 0; p < P; ++p) {
      for (int q = 0; q < P; ++q) {
        const std::size_t pq = std::size_t(p) * P + q;
        C_fd[std::size_t(a) * P * P + pq] =
            richardson_diff(out_fd.d2[dir_idx(a, 0)][pq], out_fd.d2[dir_idx(a, 1)][pq],
                            out_fd.d2[dir_idx(a, 2)][pq], out_fd.d2[dir_idx(a, 3)][pq], h);
      }
    }
  }

  std::vector<double> c3_fd(P, 0.0);
  for (int p = 0; p < P; ++p) {
    const double fp1 = contract_square(M, out_fd.d2[coord_idx(p, 0)], 0, P);
    const double fm1 = contract_square(M, out_fd.d2[coord_idx(p, 1)], 0, P);
    const double fp2 = contract_square(M, out_fd.d2[coord_idx(p, 2)], 0, P);
    const double fm2 = contract_square(M, out_fd.d2[coord_idx(p, 3)], 0, P);
    c3_fd[p] = richardson_diff(fp1, fm1, fp2, fm2, h);
  }

  std::vector<double> n_fd(nAB, 0.0);
  int kab = 0;
  for (int a = 0; a < A; ++a) {
    for (int b = a; b < A; ++b, ++kab) {
      const int off = a * P * P;
      const double fp1 = contract_square(M, out_fd.C[dir_idx(b, 0)], off, P);
      const double fm1 = contract_square(M, out_fd.C[dir_idx(b, 1)], off, P);
      const double fp2 = contract_square(M, out_fd.C[dir_idx(b, 2)], off, P);
      const double fm2 = contract_square(M, out_fd.C[dir_idx(b, 3)], off, P);
      n_fd[kab] = richardson_diff(fp1, fm1, fp2, fm2, h);
    }
  }

  const double fd_err[5] = {
      rel_max_diff(out_fd.d1[0], d1_fd), rel_max_diff(out_fd.d2[0], d2_fd), rel_max_diff(out_fd.c3[0], c3_fd),
      rel_max_diff(out_fd.C[0], C_fd),   rel_max_diff(out_fd.n[0], n_fd),
  };
  MESSAGE(std::string("prec3 vs finite differences rel: d1=") << fd_err[0] << " d2=" << fd_err[1]
                                                              << " c3=" << fd_err[2] << " C=" << fd_err[3]
                                                              << " n=" << fd_err[4]);
  for (int k = 0; k < 5; ++k) CHECK(fd_err[k] <= 2e-9);
}
