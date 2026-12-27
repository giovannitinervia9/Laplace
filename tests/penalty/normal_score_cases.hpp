// The mpmath reference of the penalties on normal scores (gamma1, student_t1 and gaussian1 joined by an AR(1) coupling)
// and what compares an evaluator with it, or with another evaluator at every order that the engine asks.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/penalty_term.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace normal_score_penalty_test {

namespace le = laplace::engine;

// Bounds: twice the largest error measured on gcc (at least 4), in units of 2^-52 of the largest entry of the
// order; points a, b, c, then J, then K. At point b (gamma with a small phi, Student t with 20 degrees of
// freedom, |z| to 7) the derivatives of the scores of order 2 and above are small differences of large terms.
constexpr double bound_p[3][6][3] = {{{4, 4, 4}, {4, 4, 4}, {4, 4, 4}, {4, 49, 140}, {11, 120, 430}, {5.1, 250, 0}},
    {{4, 4, 4}, {13, 16, 23}, {800, 120, 1.7e+03}, {2.5e6, 2.8e6, 3.2e6}, {2.4e8, 3.1e8, 7.7e7}, {9.2e9, 1.9e+10, 0}},
    {{4, 4, 4}, {12, 8.8, 4.2}, {28, 24, 20}, {51, 54, 63}, {79, 97, 140}, {120, 160, 0}}};

constexpr double bound_c[3][3][3] = {{{4, 4, 4}, {4, 33, 0}, {14, 0, 0}},
    {{13, 67, 39}, {1.8e+03, 2.7e4, 0}, {4.3e5, 0, 0}},
    {{6.9, 4.4, 4}, {20, 430, 0}, {50, 0, 0}}};

inline int point_index(const std::string& p) {
  if (p == "a") return 0;
  if (p == "b") return 1;
  if (p == "c") return 2;
  throw std::runtime_error("unknown point: " + p);
}

inline std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

inline void check_against_reference(le::penalty_evaluator& e) {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/penalty_normal_score.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), ("could not open " + path));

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

// The same number, or both NaN.
inline bool same(double a, double b) { return a == b || (a != a && b != b); }

// Every value and derivative of the two evaluators at theta and b, and whether each is structurally zero: the number of
// comparisons made and of those that differ.
struct comparison {
  int made = 0;
  int different = 0;
};
inline comparison compare_every_order(le::penalty_evaluator& a, le::penalty_evaluator& b, const double* theta,
                                      const double* at) {
  comparison c;
  const auto check = [&](bool equal) {
    ++c.made;
    if (!equal) ++c.different;
  };
  REQUIRE(a.dim() == b.dim());
  REQUIRE(a.theta_size() == b.theta_size());
  a.set_theta(theta);
  b.set_theta(theta);
  check(same(a.value(at), b.value(at)));
  check(same(a.criterion_term(at), b.criterion_term(at)));
  const int p = a.theta_size();
  const auto at_order = [&](int J, int K, const int* idx) {
    std::vector<double> x(static_cast<std::size_t>(a.tensor_size(J)), 0.0), y = x;
    const bool wa = a.derivative(J, K, idx, at, x.data()), wb = b.derivative(J, K, idx, at, y.data());
    check(wa == wb);
    for (std::size_t q = 0; q < x.size(); ++q) check(same(x[q], y[q]));
    if (J + K < 1 || J + K > 2) return;
    std::fill(x.begin(), x.end(), 0.0);
    std::fill(y.begin(), y.end(), 0.0);
    x.resize(static_cast<std::size_t>(a.dim()));
    y.resize(x.size());
    const bool ca = a.criterion_term_derivative(J, K, idx, at, x.data());
    const bool cb = b.criterion_term_derivative(J, K, idx, at, y.data());
    check(ca == cb);
    for (std::size_t q = 0; q < x.size(); ++q) check(same(x[q], y[q]));
  };
  for (int J = 0; J <= 5; ++J)
    for (int K = 0; K <= std::min(2, 6 - J); ++K) {
      int idx[2] = {0, 0};
      if (K == 0) at_order(J, K, idx);
      for (idx[0] = 0; K == 1 && idx[0] < p; ++idx[0]) at_order(J, K, idx);
      for (idx[0] = 0; K == 2 && idx[0] < p; ++idx[0])
        for (idx[1] = idx[0]; idx[1] < p; ++idx[1]) at_order(J, K, idx);
    }
  return c;
}

}  // namespace normal_score_penalty_test
