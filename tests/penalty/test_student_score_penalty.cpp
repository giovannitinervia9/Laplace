// Tests of normal_score_penalty and coded_normal_score_penalty with student_score_coupling:
//   - P and S (score_density) and their derivatives against mpmath reference values;
//   - descriptors and refusals for unsupported derivative orders and coupling criterion-term derivatives;
//   - limits at extreme scores, extreme and nearby degrees of freedom, NaN, and outside gamma support;
//   - behavior beyond the finite range of the Student scores.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include "../../src/model/block_laws/effect_density_penalty.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace student_score_penalty_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
using coupling = lpen::student_score_coupling<student_e>;
template <class P>
using score_density = laplace::model::detail_block::effect_density_penalty<P>;

namespace detail {
// normal_score_penalty does not expose max_dim directly (only its margins member does),
// whereas effect_density_penalty allocates a buffer of size P::max_dim.
template <class P>
struct with_max_dim : P {
  static constexpr int max_dim = decltype(P::margins)::max_dim;
  explicit with_max_dim(const P& p) : P(p) {}
};
}  // namespace detail

using typed_penalty =
    lpen::normal_score_penalty<coupling, ld::gamma1_distrib, ld::student_t1_distrib, ld::gaussian1_distrib>;
using coded_penalty =
    lpen::coded_normal_score_penalty<coupling, ld::student_t1_distrib, ld::gaussian1_distrib, ld::gamma1_distrib>;

// In units of 2^-52 of the largest component: four times the errors measured on gcc, at least 16. A row for each point,
// [J][K]; 0 where J + K is above the orders that exist.
constexpr double bound_p[5][5][3] = {
    {{20, 20, 20}, {20, 20, 20}, {20, 20, 20}, {30, 20, 0}, {20, 0, 0}},
    {{20, 20, 20}, {20, 80, 4000}, {50, 900, 6000}, {40, 2000, 0}, {50, 0, 0}},
    {{20, 20, 20}, {30, 30, 50}, {50, 30, 100}, {20, 40, 0}, {30, 0, 0}},
    {{20, 20, 20}, {20, 20, 20}, {40, 20, 20}, {2000, 2000, 0}, {8000, 0, 0}},
    {{20, 20, 200}, {60, 600, 500000}, {70, 5000, 600000}, {200, 9000, 0}, {300, 0, 0}}};
constexpr double bound_s[5][2][2] = {
    {{20, 20}, {20, 0}},
    {{20, 20}, {20, 0}},
    {{20, 20}, {20, 0}},
    {{20, 20}, {20, 0}},
    {{20, 20}, {40, 0}}};

// 9.9e-11 on gcc: the derivative in nu times 1e-9
constexpr double bound_nu_cont = 1e-9;

int point_index(const std::string& p) {
  if (p == "a") return 0;
  if (p == "b") return 1;
  if (p == "c") return 2;
  if (p == "d") return 3;
  if (p == "e") return 4;  // Student scores of 3e35 and -2e32, near the end of the range
  throw std::runtime_error("unknown point: " + p);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

void check_against_reference(const std::string& label, le::penalty_evaluator& ep, le::penalty_evaluator& es) {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/penalty_student_score.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), (std::string("could not open ") + path));

  std::vector<double> theta[5], beta[5];
  double max_err_p[5][5][3] = {}, max_ref_p[5][5][3] = {};
  bool seen_p[5][5][3] = {};
  double max_err_s[5][2][2] = {}, max_ref_s[5][2][2] = {};
  bool seen_s[5][2][2] = {};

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
      REQUIRE(theta[pt].size() == 9);
      REQUIRE(beta[pt].size() == 3);
      ep.set_theta(theta[pt].data());
      es.set_theta(theta[pt].data());
      cur_pt = pt;
    }
    const int idx[2] = {i0, i1};
    std::vector<double> got(ref.size(), 0.0);
    if (what == "P") {
      if (J == 0 && K == 0) {
        got[0] = ep.value(beta[pt].data());
      } else {
        REQUIRE(static_cast<int>(ref.size()) == ep.tensor_size(J));
        if (!ep.derivative(J, K, idx, beta[pt].data(), got.data())) std::fill(got.begin(), got.end(), 0.0);
      }
      seen_p[pt][J][K] = true;
      for (std::size_t m = 0; m < ref.size(); ++m) {
        max_err_p[pt][J][K] = std::max(max_err_p[pt][J][K], std::abs(got[m] - ref[m]));
        max_ref_p[pt][J][K] = std::max(max_ref_p[pt][J][K], std::abs(ref[m]));
      }
    } else if (what == "S") {
      if (J == 0 && K == 0) {
        got[0] = es.value(beta[pt].data());
      } else {
        REQUIRE(static_cast<int>(ref.size()) == es.tensor_size(J));
        if (!es.derivative(J, K, idx, beta[pt].data(), got.data())) std::fill(got.begin(), got.end(), 0.0);
      }
      seen_s[pt][J][K] = true;
      for (std::size_t m = 0; m < ref.size(); ++m) {
        max_err_s[pt][J][K] = std::max(max_err_s[pt][J][K], std::abs(got[m] - ref[m]));
        max_ref_s[pt][J][K] = std::max(max_ref_s[pt][J][K], std::abs(ref[m]));
      }
    }
  }

  const double eps = std::ldexp(1.0, -52);
  const std::string pnames[5] = {"a", "b", "c", "d", "e"};
  for (int pt = 0; pt < 5; ++pt) {
    for (int J = 0; J <= 4; ++J) {
      for (int K = 0; K <= 2; ++K) {
        if (J + K > 4) continue;
        REQUIRE(seen_p[pt][J][K]);
        const double denom = max_ref_p[pt][J][K] > 0.0 ? max_ref_p[pt][J][K] : 1.0;
        const double ulp = (max_err_p[pt][J][K] / denom) / eps;
        MESSAGE(label, " point ", pnames[pt], " P (", J, ", ", K, "): ", ulp, " ulp");
        CHECK(ulp <= bound_p[pt][J][K]);
      }
    }
    for (int J = 0; J <= 1; ++J) {
      for (int K = 0; K <= 1 - J; ++K) {
        REQUIRE(seen_s[pt][J][K]);
        const double denom = max_ref_s[pt][J][K] > 0.0 ? max_ref_s[pt][J][K] : 1.0;
        const double ulp = (max_err_s[pt][J][K] / denom) / eps;
        MESSAGE(label, " point ", pnames[pt], " S (", J, ", ", K, "): ", ulp, " ulp");
        CHECK(ulp <= bound_s[pt][J][K]);
      }
    }
  }
}

typed_penalty make_typed() {
  return typed_penalty(coupling(student_e(lpd::ar1_pdmat(3))), ld::gamma1_distrib{}, ld::student_t1_distrib{},
                       ld::gaussian1_distrib{});
}

coded_penalty make_coded() { return coded_penalty(coupling(student_e(lpd::ar1_pdmat(3))), {2, 0, 1}); }

TEST_CASE("student score penalty: against mpmath") {
  const typed_penalty pt = make_typed();
  le::penalty_evaluator_of<typed_penalty> et_p(pt);
  le::penalty_evaluator_of<score_density<detail::with_max_dim<typed_penalty>>> et_s{
      score_density<detail::with_max_dim<typed_penalty>>(detail::with_max_dim<typed_penalty>(pt))};
  check_against_reference(std::string("typed"), et_p, et_s);

  const coded_penalty pc = make_coded();
  le::penalty_evaluator_of<coded_penalty> ec_p(pc);
  le::penalty_evaluator_of<score_density<coded_penalty>> ec_s{score_density<coded_penalty>(pc)};
  check_against_reference(std::string("coded"), ec_p, ec_s);
}

TEST_CASE("student score penalty: descriptors and refusals") {
  const typed_penalty pen = make_typed();
  CHECK(pen.theta_size() == 9);
  CHECK(pen.dim() == 3);

  le::penalty_evaluator_of<typed_penalty> e(pen);
  const double th[9] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 4.0};
  const double b[3] = {1.8, 0.6, -0.4};
  e.set_theta(th);

  const int idx2[2] = {0, 1};
  std::vector<double> out(static_cast<std::size_t>(e.tensor_size(5)), 0.0);
  CHECK_THROWS_AS(e.derivative(5, 0, nullptr, b, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(e.derivative(4, 1, idx2, b, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(e.derivative(3, 2, idx2, b, out.data()), std::invalid_argument);

  double c_out = 0.0;
  const int eta_idx = 7;
  const int nu_idx = 8;
  CHECK_FALSE(e.criterion_term_derivative(0, 1, &eta_idx, b, &c_out));
  CHECK_FALSE(e.criterion_term_derivative(0, 1, &nu_idx, b, &c_out));
}

TEST_CASE("student score penalty: limits") {
  using two_gauss = lpen::normal_score_penalty<coupling, ld::gaussian1_distrib, ld::gaussian1_distrib>;
  const two_gauss pen(coupling(student_e(lpd::ar1_pdmat(2))), ld::gaussian1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<two_gauss> e(pen);

  const double inf = std::numeric_limits<double>::infinity();
  const auto eval = [&](double nu, const double b[2]) {
    const double th[6] = {0.0, 1.0, 0.0, 1.0, 0.3, nu};
    e.set_theta(th);
    return e.value(b);
  };

  const double b30[2] = {30.0, 0.0};
  const double b10[2] = {10.0, 0.0};
  CHECK(eval(1.0, b30) == inf);
  CHECK(std::isfinite(eval(1.0, b10)));

  // just inside the range, a Student score near 2e36: every derivative is finite
  const double b_edge[2] = {12.75, -0.4};
  REQUIRE(std::isfinite(eval(1.0, b_edge)));
  for (int J = 0; J <= 4; ++J) {
    for (int K = 0; K <= 2 && J + K <= 4; ++K) {
      if (J + K == 0) continue;
      std::vector<double> out(static_cast<std::size_t>(e.tensor_size(J)), 0.0);
      for (int i = 0; i < (K > 0 ? 6 : 1); ++i) {
        for (int j = i; j < (K > 1 ? 6 : i + 1); ++j) {
          const int idx[2] = {i, j};
          if (!e.derivative(J, K, idx, b_edge, out.data())) continue;
          for (const double v : out) CHECK(std::isfinite(v));
        }
      }
    }
  }

  const double b_mid[2] = {1.2, -0.4};
  const double v05 = eval(0.5, b_mid);
  const double v2 = eval(2.0, b_mid);
  const double v2p = eval(2.0 + 1e-9, b_mid);
  const double v1e6 = eval(1e6, b_mid);
  CHECK(std::isfinite(v05));
  CHECK(std::isfinite(v2));
  CHECK(std::isfinite(v2p));
  CHECK(std::isfinite(v1e6));
  const double diff_nu = std::abs(v2 - v2p);
  MESSAGE(std::string("nu continuity |v(2) - v(2 + 1e-9)|: "), diff_nu);
  CHECK(diff_nu < bound_nu_cont);

  const double b_nan[2] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
  CHECK(std::isnan(eval(2.0, b_nan)));

  const typed_penalty p_gamma = make_typed();
  le::penalty_evaluator_of<typed_penalty> eg(p_gamma);
  const double th_g[9] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 4.0};
  eg.set_theta(th_g);
  const double b_zero[3] = {0.0, 0.3, -0.2};
  const double b_neg[3] = {-1.0, 0.3, -0.2};
  CHECK(eg.value(b_zero) == inf);
  CHECK(eg.value(b_neg) == inf);
}

TEST_CASE("student score penalty: beyond the range of the scores") {
  using two_gauss = lpen::normal_score_penalty<coupling, ld::gaussian1_distrib, ld::gaussian1_distrib>;
  const two_gauss pen(coupling(student_e(lpd::ar1_pdmat(2))), ld::gaussian1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<two_gauss> ep(pen);
  le::penalty_evaluator_of<score_density<detail::with_max_dim<two_gauss>>> es{
      score_density<detail::with_max_dim<two_gauss>>(detail::with_max_dim<two_gauss>(pen))};

  const double inf = std::numeric_limits<double>::infinity();
  struct case_pt {
    double nu;
    double b[2];
  };
  const case_pt cases[3] = {{1.0, {30.0, 0.0}}, {0.3, {10.0, 0.0}}, {0.3, {0.0, -12.0}}};
  const int n_th = ep.theta_size();

  for (const auto& c : cases) {
    const double th[6] = {0.0, 1.0, 0.0, 1.0, 0.3, c.nu};
    ep.set_theta(th);
    es.set_theta(th);
    CHECK(ep.value(c.b) == inf);
    CHECK(es.value(c.b) == inf);

    auto check_order = [&](int J, int K, const int* idx) {
      const int sz = ep.tensor_size(J);
      std::vector<double> out_p(static_cast<std::size_t>(sz), 0.0);
      std::vector<double> out_s(static_cast<std::size_t>(sz), 0.0);
      if (!ep.derivative(J, K, idx, c.b, out_p.data())) std::fill(out_p.begin(), out_p.end(), 0.0);
      if (!es.derivative(J, K, idx, c.b, out_s.data())) std::fill(out_s.begin(), out_s.end(), 0.0);
      for (int q = 0; q < sz; ++q) {
        CHECK(std::isfinite(out_p[static_cast<std::size_t>(q)]));
        CHECK(out_p[static_cast<std::size_t>(q)] == 0.0);
        CHECK(std::isfinite(out_s[static_cast<std::size_t>(q)]));
      }
    };

    for (int J = 0; J <= 4; ++J) {
      for (int K = 0; K <= 2; ++K) {
        if (J + K == 0 || J + K > 4) continue;
        int idx[2] = {0, 0};
        if (K == 0) {
          check_order(J, K, idx);
        } else if (K == 1) {
          for (idx[0] = 0; idx[0] < n_th; ++idx[0]) check_order(J, K, idx);
        } else {
          for (idx[0] = 0; idx[0] < n_th; ++idx[0]) {
            for (idx[1] = idx[0]; idx[1] < n_th; ++idx[1]) check_order(J, K, idx);
          }
        }
      }
    }
  }
}

}  // namespace student_score_penalty_test
