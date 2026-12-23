// Tests of normal_score_penalty (include/laplace/penalty/normal_score_penalty.hpp)
// through laplace::engine::penalty_evaluator_of:
//   - P and C and their derivatives against mpmath reference values;
//   - cache invalidation on new beta, new theta, and clone;
//   - infinite value outside the support of a margin;
//   - start_value yields scores near zero;
//   - refusals on mismatched dimension and unsupported criterion-term derivative orders;
//   - Gaussian margins matching distrib_penalty over unit_diagonal_scaled_pdmat<ar1_pdmat>.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace normal_score_penalty_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using P3 = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib,
                                      ld::student_t1_distrib, ld::gaussian1_distrib>;

// Bounds: twice the largest error measured on gcc (at least 4), in units of 2^-52 of the largest entry of the
// order; points a, b, c, then J, then K. At point b (gamma with a small phi, Student t with 20 degrees of
// freedom, |z| to 7) the derivatives of the scores of order 2 and above are small differences of large terms.
constexpr double bound_p[3][6][3] = {{{4, 4, 4}, {4, 4, 4}, {4, 4, 4}, {4, 49, 140}, {11, 120, 430}, {5.1, 250, 0}},
    {{4, 4, 4}, {13, 16, 23}, {800, 120, 1.7e+03}, {2.5e6, 2.8e6, 3.2e6}, {2.4e8, 3.1e8, 7.7e7}, {9.2e9, 1.9e+10, 0}},
    {{4, 4, 4}, {12, 8.8, 4.2}, {28, 24, 20}, {51, 54, 63}, {79, 97, 140}, {120, 160, 0}}};

constexpr double bound_c[3][3][3] = {{{4, 4, 4}, {4, 33, 0}, {14, 0, 0}},
    {{13, 67, 39}, {1.8e+03, 2.7e4, 0}, {4.3e5, 0, 0}},
    {{6.9, 4.4, 4}, {20, 430, 0}, {50, 0, 0}}};

int point_index(const std::string& p) {
  if (p == "a") return 0;
  if (p == "b") return 1;
  if (p == "c") return 2;
  throw std::runtime_error("unknown point: " + p);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

TEST_CASE("normal score penalty: against mpmath") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/penalty_normal_score.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), ("could not open " + path));

  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);

  std::vector<double> theta[3], beta[3];
  double max_err_p[3][6][3] = {}, max_ref_p[3][6][3] = {};
  bool seen_p[3][6][3] = {};
  double max_err_c[3][3][3] = {}, max_ref_c[3][3][3] = {};
  bool seen_c[3][3][3] = {};

  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header
  int cur_pt = -1;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto tok = split_csv(line);
    REQUIRE(tok.size() >= 7);
    const int pt = point_index(tok[0]);
    const std::string& what = tok[1];
    const int J = std::stoi(tok[2]);
    const int K = std::stoi(tok[3]);
    const int i0 = std::stoi(tok[4]);
    const int i1 = std::stoi(tok[5]);
    std::vector<double> ref;
    ref.reserve(tok.size() - 6);
    for (std::size_t q = 6; q < tok.size(); ++q) ref.push_back(std::strtod(tok[q].c_str(), nullptr));

    if (what == "theta") {
      theta[pt] = std::move(ref);
      continue;
    }
    if (what == "beta") {
      beta[pt] = std::move(ref);
      continue;
    }
    if (cur_pt != pt) {
      REQUIRE(theta[pt].size() == 8);
      REQUIRE(beta[pt].size() == 3);
      e.set_theta(theta[pt].data());
      cur_pt = pt;
    }
    const int idx[2] = {i0, i1};
    std::vector<double> got(ref.size(), 0.0);
    if (what == "P") {
      if (J == 0 && K == 0) {
        got[0] = e.value(beta[pt].data());
      } else {
        REQUIRE(static_cast<int>(ref.size()) == e.tensor_size(J));
        if (!e.derivative(J, K, idx, beta[pt].data(), got.data())) std::fill(got.begin(), got.end(), 0.0);
      }
      seen_p[pt][J][K] = true;
      for (std::size_t m = 0; m < ref.size(); ++m) {
        max_err_p[pt][J][K] = std::max(max_err_p[pt][J][K], std::abs(got[m] - ref[m]));
        max_ref_p[pt][J][K] = std::max(max_ref_p[pt][J][K], std::abs(ref[m]));
      }
    } else if (what == "C") {
      if (J == 0 && K == 0) {
        got[0] = e.criterion_term(beta[pt].data());
      } else {
        REQUIRE(static_cast<int>(ref.size()) == (J == 0 ? 1 : e.dim()));
        if (!e.criterion_term_derivative(J, K, idx, beta[pt].data(), got.data())) std::fill(got.begin(), got.end(), 0.0);
      }
      seen_c[pt][J][K] = true;
      for (std::size_t m = 0; m < ref.size(); ++m) {
        max_err_c[pt][J][K] = std::max(max_err_c[pt][J][K], std::abs(got[m] - ref[m]));
        max_ref_c[pt][J][K] = std::max(max_ref_c[pt][J][K], std::abs(ref[m]));
      }
    }
  }

  const double eps = std::ldexp(1.0, -52);
  const char* const pnames[3] = {"a", "b", "c"};
  for (int pt = 0; pt < 3; ++pt) {
    for (int J = 0; J <= 5; ++J) {
      for (int K = 0; K <= 2; ++K) {
        if (J + K > 6) continue;
        REQUIRE(seen_p[pt][J][K]);
        const double denom = max_ref_p[pt][J][K] > 0.0 ? max_ref_p[pt][J][K] : 1.0;
        const double ulp = (max_err_p[pt][J][K] / denom) / eps;
        MESSAGE("point ", std::string(pnames[pt]), " P (", J, ", ", K, "): ", ulp, " ulp");
        CHECK(ulp <= bound_p[pt][J][K]);
      }
    }
    for (int J = 0; J <= 2; ++J) {
      for (int K = 0; K <= 2 - J; ++K) {
        REQUIRE(seen_c[pt][J][K]);
        const double denom = max_ref_c[pt][J][K] > 0.0 ? max_ref_c[pt][J][K] : 1.0;
        const double ulp = (max_err_c[pt][J][K] / denom) / eps;
        MESSAGE("point ", std::string(pnames[pt]), " C (", J, ", ", K, "): ", ulp, " ulp");
        CHECK(ulp <= bound_c[pt][J][K]);
      }
    }
  }
}

TEST_CASE("normal score penalty: a new point or new hyperparameters empty the cache") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th1[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  const double th2[8] = {1.2, 0.3, -0.1, 0.9, 9.0, 0.5, 1.1, -0.3};
  const double b1[3] = {1.8, 0.6, -0.4};
  const double b2[3] = {2.7, -0.9, 0.9};
  const int idx1[1] = {3};
  const int idx2[2] = {0, 7};

  auto eval_all = [&](le::penalty_evaluator& ev, const double* b) {
    std::vector<double> r;
    r.push_back(ev.value(b));
    r.push_back(ev.criterion_term(b));
    std::vector<double> buf(ev.tensor_size(3), 0.0);
    REQUIRE(ev.derivative(2, 0, nullptr, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(2));
    REQUIRE(ev.derivative(3, 1, idx1, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(3));
    REQUIRE(ev.derivative(1, 2, idx2, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(1));
    REQUIRE(ev.criterion_term_derivative(1, 1, idx1, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.dim());
    return r;
  };

  e.set_theta(th1);
  const auto r1 = eval_all(e, b1);
  const auto r2 = eval_all(e, b2);
  CHECK(r1 != r2);
  const auto r1_again = eval_all(e, b1);
  CHECK(r1 == r1_again);

  e.set_theta(th2);
  const auto r_th2 = eval_all(e, b1);
  CHECK(r1 != r_th2);
  e.set_theta(th1);
  const auto r1_after_th = eval_all(e, b1);
  CHECK(r1 == r1_after_th);

  auto cl = e.clone();
  const auto r_clone = eval_all(*cl, b1);
  CHECK(r1 == r_clone);
}

TEST_CASE("normal score penalty: outside the support") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  e.set_theta(th);
  const double b_neg[3] = {-0.5, 0.3, -0.2};
  const double b_zero[3] = {0.0, 0.3, -0.2};
  CHECK(e.value(b_neg) == ld::distrib_infinity);
  CHECK(e.value(b_zero) == ld::distrib_infinity);
}

TEST_CASE("normal score penalty: start value") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  e.set_theta(th);
  double b[3] = {};
  REQUIRE(e.start_value(b));
  const double z0 = ld::distrib_normal_score(ld::gamma1_distrib{th[0], th[1]}, b[0]);
  const double z1 = ld::distrib_normal_score(ld::student_t1_distrib{th[2], th[3], th[4]}, b[1]);
  const double z2 = ld::distrib_normal_score(ld::gaussian1_distrib{th[5], th[6]}, b[2]);
  CHECK(std::abs(z0) <= 1e-12);
  CHECK(std::abs(z1) <= 1e-12);
  CHECK(std::abs(z2) <= 1e-12);
}

TEST_CASE("normal score penalty: refusals") {
  CHECK_THROWS_AS(P3(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gamma1_distrib{},
                     ld::student_t1_distrib{}, ld::gaussian1_distrib{}),
                  std::invalid_argument);
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  const double b[3] = {1.8, 0.6, -0.4};
  e.set_theta(th);
  const int idx[2] = {0, 1};
  double out[6] = {};
  CHECK_THROWS_AS(e.criterion_term_derivative(1, 2, idx, b, out), std::invalid_argument);
}

TEST_CASE("normal score penalty: a Gaussian margin") {
  using Pg = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib,
                                        ld::gaussian1_distrib>;
  using Scaled = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
  using Pmv = lpen::distrib_penalty<ld::mvgaussian1_distrib<Scaled>>;

  const Pg p_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                ld::gaussian1_distrib{});
  const Pmv p_mv(ld::mvgaussian1_distrib<Scaled>(Scaled(lpd::ar1_pdmat(2))));
  le::penalty_evaluator_of<Pg> e_ns(p_ns);
  le::penalty_evaluator_of<Pmv> e_mv(p_mv);

  const double s1 = 0.7, s2 = 1.3, eta = 0.4;
  const double th_ns[5] = {0.0, s1, 0.0, s2, eta};
  const double th_mv[3] = {std::log(s1), std::log(s2), eta};
  const double b[2] = {0.5, -0.8};
  e_ns.set_theta(th_ns);
  e_mv.set_theta(th_mv);

  const double v_ns = e_ns.value(b) + e_ns.criterion_term(b);
  const double v_mv = e_mv.value(b);
  CHECK(std::abs(v_ns - v_mv) <= 1e-13 * std::abs(v_mv));
}

}  // namespace normal_score_penalty_test
