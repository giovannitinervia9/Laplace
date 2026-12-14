// Test-only distribution with P parameters (3 <= P <= 32) whose location is a linear combination
// of parameters 0 and 3 .. P - 1, wrapping student_t1_distrib for testing the run-time node layer.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/student_t1.hpp>

#include <array>

namespace engine_test {

namespace detail_wide_distrib {

LAPLACE_HD constexpr double matrix_entry(int c, int j) {
  if (c == 0) {
    if (j == 0) return 1.0;
    if (j >= 3) return 1.0 / static_cast<double>(j - 1);
    return 0.0;
  }
  if (c == 1) return j == 1 ? 1.0 : 0.0;
  if (c == 2) return j == 2 ? 1.0 : 0.0;
  return 0.0;
}

LAPLACE_HD constexpr int matrix_row(int j) {
  return j == 1 ? 1 : (j == 2 ? 2 : 0);
}

constexpr const char* param_name(int j) {
  switch (j) {
    case 0: return "mu";
    case 1: return "sigma";
    case 2: return "nu";
    case 3: return "theta3";
    case 4: return "theta4";
    case 5: return "theta5";
    case 6: return "theta6";
    case 7: return "theta7";
    case 8: return "theta8";
    case 9: return "theta9";
    case 10: return "theta10";
    case 11: return "theta11";
    case 12: return "theta12";
    case 13: return "theta13";
    case 14: return "theta14";
    case 15: return "theta15";
    case 16: return "theta16";
    case 17: return "theta17";
    case 18: return "theta18";
    case 19: return "theta19";
    case 20: return "theta20";
    case 21: return "theta21";
    case 22: return "theta22";
    case 23: return "theta23";
    case 24: return "theta24";
    case 25: return "theta25";
    case 26: return "theta26";
    case 27: return "theta27";
    case 28: return "theta28";
    case 29: return "theta29";
    case 30: return "theta30";
    default: return "theta31";
  }
}

template <int P>
constexpr std::array<laplace::distrib::distrib_param_info, P> make_params() {
  std::array<laplace::distrib::distrib_param_info, P> p{};
  p[0] = laplace::distrib::student_t1_distrib::params[0];
  p[1] = laplace::distrib::student_t1_distrib::params[1];
  p[2] = laplace::distrib::student_t1_distrib::params[2];
  for (int j = 3; j < P; ++j) {
    p[j] = laplace::distrib::student_t1_distrib::params[0];
    p[j].name = param_name(j);
  }
  return p;
}

template <int K>
LAPLACE_HD int sorted_pos3(const int* c) {
  int n0 = 0, n1 = 0;
  for (int m = 0; m < K; ++m) {
    if (c[m] == 0) ++n0;
    else if (c[m] == 1) ++n1;
  }
  int sc[K];
  for (int m = 0; m < K; ++m) sc[m] = m < n0 ? 0 : (m < n0 + n1 ? 1 : 2);
  return laplace::distrib::sym_tensor_position<3, K>(sc);
}

LAPLACE_HD constexpr int sorted_pair3(int c, int e) {
  const int lo = c <= e ? c : e;
  const int hi = c <= e ? e : c;
  const int idx[2] = {lo, hi};
  return laplace::distrib::sym_tensor_position<3, 2>(idx);
}

}  // namespace detail_wide_distrib

inline double location_sum_matrix(int c, int j) {
  return detail_wide_distrib::matrix_entry(c, j);
}

template <int P>
struct location_sum_distrib {
  static_assert(P >= 3 && P <= 32, "location_sum_distrib requires 3 <= P <= 32");

  double theta[P] = {};

  static constexpr laplace::distrib::distrib_kind kind = laplace::distrib::distrib_kind::continuous;
  static constexpr int n_params = P;
  static constexpr int y_regularity = laplace::distrib::infinitely_smooth;
  static constexpr std::array<laplace::distrib::distrib_param_info, P> params =
      detail_wide_distrib::make_params<P>();

  LAPLACE_HD laplace::distrib::student_t1_distrib base() const {
    double mu = theta[0];
    for (int j = 3; j < P; ++j) mu += detail_wide_distrib::matrix_entry(0, j) * theta[j];
    return laplace::distrib::student_t1_distrib{mu, theta[1], theta[2]};
  }

  LAPLACE_HD double logpdf(double y) const { return base().logpdf(y); }

  template <int K>
  LAPLACE_HD laplace::distrib::sym_tensor<P, K> logpdf_dk(double y) const {
    const auto base_k = base().template logpdf_dk<K>(y);
    laplace::distrib::sym_tensor<P, K> out;
    int idx[K];
    for (int m = 0; m < K; ++m) idx[m] = 0;
    for (int pos = 0;; ++pos) {
      int c[K];
      double prod = 1.0;
      for (int m = 0; m < K; ++m) {
        c[m] = detail_wide_distrib::matrix_row(idx[m]);
        prod *= detail_wide_distrib::matrix_entry(c[m], idx[m]);
      }
      out[pos] = base_k[detail_wide_distrib::sorted_pos3<K>(c)] * prod;
      int u = K - 1;
      while (u >= 0 && idx[u] == P - 1) --u;
      if (u < 0) break;
      ++idx[u];
      for (int m = u + 1; m < K; ++m) idx[m] = idx[u];
    }
    return out;
  }

  LAPLACE_HD laplace::distrib::sym_tensor<P, 1> logpdf_d1(double y) const { return logpdf_dk<1>(y); }
  LAPLACE_HD laplace::distrib::sym_tensor<P, 2> logpdf_d2(double y) const { return logpdf_dk<2>(y); }
  LAPLACE_HD laplace::distrib::sym_tensor<P, 3> logpdf_d3(double y) const { return logpdf_dk<3>(y); }
  LAPLACE_HD laplace::distrib::sym_tensor<P, 4> logpdf_d4(double y) const { return logpdf_dk<4>(y); }
  LAPLACE_HD laplace::distrib::sym_tensor<P, 5> logpdf_d5(double y) const { return logpdf_dk<5>(y); }

  LAPLACE_HD laplace::distrib::sym_tensor<P, 2> expected_info() const {
    const auto base_i = base().expected_info();
    laplace::distrib::sym_tensor<P, 2> out;
    int pos = 0;
    for (int j = 0; j < P; ++j) {
      const int c = detail_wide_distrib::matrix_row(j);
      const double aj = detail_wide_distrib::matrix_entry(c, j);
      for (int k = j; k < P; ++k, ++pos) {
        const int e = detail_wide_distrib::matrix_row(k);
        const double ak = detail_wide_distrib::matrix_entry(e, k);
        out[pos] = aj * ak * base_i[detail_wide_distrib::sorted_pair3(c, e)];
      }
    }
    return out;
  }

  template <int K>
  LAPLACE_HD laplace::distrib::expected_info_tensor<P, K> expected_info_dk() const {
    const auto base_k = base().template expected_info_dk<K>();
    laplace::distrib::expected_info_tensor<P, K> out;
    int jk = 0;
    for (int j = 0; j < P; ++j) {
      const int c = detail_wide_distrib::matrix_row(j);
      const double aj = detail_wide_distrib::matrix_entry(c, j);
      for (int k = j; k < P; ++k, ++jk) {
        const int e = detail_wide_distrib::matrix_row(k);
        const double wjk = aj * detail_wide_distrib::matrix_entry(e, k);
        const int ce = detail_wide_distrib::sorted_pair3(c, e);
        int idx[K];
        for (int m = 0; m < K; ++m) idx[m] = 0;
        for (int pos = 0;; ++pos) {
          int f[K];
          double wl = 1.0;
          for (int m = 0; m < K; ++m) {
            f[m] = detail_wide_distrib::matrix_row(idx[m]);
            wl *= detail_wide_distrib::matrix_entry(f[m], idx[m]);
          }
          out.pair[jk][pos] = wjk * wl * base_k.pair[ce][detail_wide_distrib::sorted_pos3<K>(f)];
          int u = K - 1;
          while (u >= 0 && idx[u] == P - 1) --u;
          if (u < 0) break;
          ++idx[u];
          for (int m = u + 1; m < K; ++m) idx[m] = idx[u];
        }
      }
    }
    return out;
  }

  LAPLACE_HD laplace::distrib::expected_info_tensor<P, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  LAPLACE_HD laplace::distrib::expected_info_tensor<P, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  LAPLACE_HD laplace::distrib::expected_info_tensor<P, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  LAPLACE_HD laplace::distrib::expected_info_tensor<P, 4> expected_info_d4() const { return expected_info_dk<4>(); }

  LAPLACE_HD double support_lower() const { return -laplace::distrib::distrib_infinity; }
  LAPLACE_HD double support_upper() const { return laplace::distrib::distrib_infinity; }
  LAPLACE_HD double center() const { return base().center(); }
  LAPLACE_HD double scale() const { return theta[1]; }
  LAPLACE_HD laplace::distrib::distrib_kinks param_kinks(int /*j*/, double /*y*/) const {
    return laplace::distrib::distrib_kinks{};
  }
  LAPLACE_HD laplace::distrib::distrib_kinks y_kinks() const { return laplace::distrib::distrib_kinks{}; }

  location_sum_distrib<P> start_value(const laplace::distrib::distrib_sample_summary& s) const {
    const auto st = laplace::distrib::student_t1_distrib{}.start_value(s);
    location_sum_distrib<P> out{};
    out.theta[0] = st.mu;
    out.theta[1] = st.sigma;
    out.theta[2] = st.nu;
    return out;
  }
};

}  // namespace engine_test
