// Shared reader and Kokkos harness of the Student score tests
// (tests/data/reference/distrib_student_score.csv, written by
// tools/reference/distrib_student_score.py).
#pragma once

#include <laplace/distrib/generic_student_score.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

namespace laplace_student_score_test {

// theta0, theta1, theta2, nu, y, then the values
inline std::vector<std::vector<double>> read_rows(const std::string& law) {
  std::vector<std::vector<double>> rows;
  std::ifstream f(LAPLACE_REFERENCE_DIR "/distrib_student_score.csv");
  REQUIRE(f.is_open());
  std::string line;
  std::getline(f, line);  // the header
  while (std::getline(f, line)) {
    const std::size_t comma = line.find(',');
    if (comma == std::string::npos || line.substr(0, comma) != law) continue;
    std::vector<double> r;
    const char* p = line.c_str() + comma + 1;
    for (;;) {
      char* end = nullptr;
      const double v = std::strtod(p, &end);
      if (end == p) break;
      r.push_back(v);
      if (*end != ',') break;
      p = end + 1;
    }
    rows.push_back(std::move(r));
  }
  return rows;
}

template <class D>
LAPLACE_HD D make_law(double t0, double t1, double t2) {
  if constexpr (D::n_params == 3) {
    return D{t0, t1, t2};
  } else {
    (void)t2;
    return D{t0, t1};
  }
}

}  // namespace laplace_student_score_test

// The error of an order K is the largest over its components, in units of 2^-52, relative to the
// largest of the reference entries of the order and of M (M / max(1, |z|))^(K - 1), M the largest
// first derivative. It is then divided by max(1, log |z|): far in a tail z is the exponential of about
// log F / nu, so one rounding of log F moves z and all its derivatives by about log |z| roundings.
template <class D>
void student_score_reference_case(const char* law, const double (&bound)[5]) {
  namespace ld = laplace::distrib;
  constexpr int Q = D::n_params + 1;
  constexpr int n_cols = 1 + Q + ld::sym_tensor_size(Q, 2) + ld::sym_tensor_size(Q, 3) + ld::sym_tensor_size(Q, 4);
  const auto rows = laplace_student_score_test::read_rows(law);
  const int n = static_cast<int>(rows.size());
  REQUIRE(n > 0);
  Kokkos::View<double**, Kokkos::LayoutRight> in("in", n, 5), out("out", n, n_cols);
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    REQUIRE(static_cast<int>(rows[i].size()) == 5 + n_cols);
    for (int j = 0; j < 5; ++j) h_in(i, j) = rows[i][j];
  }
  Kokkos::deep_copy(in, h_in);
  Kokkos::parallel_for(
      "distrib_student_score_reference", n, KOKKOS_LAMBDA(const int i) {
        const D d = laplace_student_score_test::make_law<D>(in(i, 0), in(i, 1), in(i, 2));
        const double nu = in(i, 3), y = in(i, 4);
        const double z = ld::distrib_student_score(d, y, nu);
        const auto z1 = ld::distrib_student_score_d1(d, y, nu, z);
        const auto z2 = ld::distrib_student_score_d2(d, y, nu, z, z1);
        const auto z3 = ld::distrib_student_score_d3(d, y, nu, z, z1, z2);
        const auto z4 = ld::distrib_student_score_d4(d, y, nu, z, z1, z2, z3);
        int col = 0;
        out(i, col++) = z;
        for (int c = 0; c < z1.size; ++c) out(i, col++) = z1[c];
        for (int c = 0; c < z2.size; ++c) out(i, col++) = z2[c];
        for (int c = 0; c < z3.size; ++c) out(i, col++) = z3[c];
        for (int c = 0; c < z4.size; ++c) out(i, col++) = z4[c];
      });
  auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst[5] = {};
  int where[5] = {};
  for (int i = 0; i < n; ++i) {
    const double* ref = rows[i].data() + 5;
    const double m = std::fmax(1.0, std::fabs(ref[0]));
    double first = 0.0;
    for (int a = 0; a < Q; ++a) first = std::fmax(first, std::fabs(ref[1 + a]));
    double natural = first;
    int col = 0;
    for (int K = 0; K <= 4; ++K) {
      const int size = K == 0 ? 1 : ld::sym_tensor_size(Q, K);
      double scale = K == 0 ? m : natural, err = 0.0;
      if (K > 0) natural *= first / m;
      for (int c = 0; c < size; ++c, ++col) {
        const double e = std::fabs(got(i, col) - ref[col]);
        if (err == err && !(e <= err)) err = e;
        scale = std::fmax(scale, std::fabs(ref[col]));
      }
      err /= scale * 0x1p-52 * std::fmax(1.0, std::log(m));
      if (worst[K] == worst[K] && !(err <= worst[K])) worst[K] = err, where[K] = i;
    }
  }
  for (int K = 0; K <= 4; ++K) {
    const auto& r = rows[where[K]];
    MESSAGE("[", std::string(law), "] order ", K, ": worst ", worst[K], " (nu=", r[3], " y=", r[4], " z=", r[5], ")");
    CHECK(worst[K] <= bound[K]);
  }
}
