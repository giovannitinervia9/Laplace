// Shared reader and Kokkos evaluation harness for the normal score reference tests
// (tests/data/reference/distrib_normal_score.csv, written by
// tools/reference/distrib_normal_score.py).
#pragma once

#include <laplace/distrib/generic_normal_score.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

namespace laplace_normal_score_test {

namespace ld = laplace::distrib;

struct normal_score_ref_row {
  std::string law;
  double theta0, theta1, theta2, y;
  std::vector<double> v;
};

inline std::vector<normal_score_ref_row> read_normal_score_reference() {
  std::vector<normal_score_ref_row> rows;
  std::ifstream f(LAPLACE_REFERENCE_DIR "/distrib_normal_score.csv");
  REQUIRE(f.is_open());
  std::string line;
  std::getline(f, line);  // skip header
  while (std::getline(f, line)) {
    const std::size_t comma = line.find(',');
    if (comma == std::string::npos) continue;
    normal_score_ref_row r;
    r.law = line.substr(0, comma);
    const char* p = line.c_str() + comma + 1;
    double head[4];
    bool ok = true;
    for (int k = 0; k < 4; ++k) {
      char* end = nullptr;
      head[k] = std::strtod(p, &end);
      if (end == p) {
        ok = false;
        break;
      }
      p = (*end == ',') ? end + 1 : end;
    }
    if (!ok) continue;
    r.theta0 = head[0];
    r.theta1 = head[1];
    r.theta2 = head[2];
    r.y = head[3];
    while (*p != '\0' && *p != '\r' && *p != '\n') {
      char* end = nullptr;
      const double val = std::strtod(p, &end);
      if (end == p) break;
      r.v.push_back(val);
      p = (*end == ',') ? end + 1 : end;
    }
    rows.push_back(std::move(r));
  }
  return rows;
}

template <class D>
LAPLACE_HD D make_distrib(double t0, double t1, double t2) {
  if constexpr (D::n_params == 3) {
    return D{t0, t1, t2};
  } else {
    (void)t2;
    return D{t0, t1};
  }
}

}  // namespace laplace_normal_score_test

template <class D>
void normal_score_reference_case(const char* law, const double (&bound_theta)[5], const double (&bound_y)[2][6]) {
  namespace ld = laplace::distrib;
  constexpr int P = D::n_params;
  constexpr int P2 = P * (P + 1) / 2;
  constexpr int n_theta =
      1 + P + ld::sym_tensor_size(P, 2) + ld::sym_tensor_size(P, 3) + ld::sym_tensor_size(P, 4);
  constexpr int n_y = 4 * (1 + P + P2) + (1 + P) + 1;
  constexpr int n_cols = n_theta + n_y;
  constexpr double eps = 0x1p-52;

  const auto all = laplace_normal_score_test::read_normal_score_reference();
  REQUIRE(!all.empty());

  std::vector<laplace_normal_score_test::normal_score_ref_row> rows;
  for (const auto& r : all) {
    if (r.law == law) {
      REQUIRE(static_cast<int>(r.v.size()) == n_cols);
      rows.push_back(r);
    }
  }
  REQUIRE(!rows.empty());

  const int n = static_cast<int>(rows.size());
  Kokkos::View<double**, Kokkos::LayoutRight> in("in", n, 4);
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    h_in(i, 0) = rows[i].theta0;
    h_in(i, 1) = rows[i].theta1;
    h_in(i, 2) = rows[i].theta2;
    h_in(i, 3) = rows[i].y;
  }
  Kokkos::deep_copy(in, h_in);

  Kokkos::View<double**, Kokkos::LayoutRight> out("out", n, n_cols);
  Kokkos::parallel_for(
      "distrib_normal_score_reference", n, KOKKOS_LAMBDA(const int i) {
        const D d = laplace_normal_score_test::make_distrib<D>(in(i, 0), in(i, 1), in(i, 2));
        const double y = in(i, 3);
        const double z = ld::distrib_normal_score(d, y);
        const auto z1 = ld::distrib_normal_score_d1(d, y, z);
        const auto z2 = ld::distrib_normal_score_d2(d, y, z, z1);
        const auto z3 = ld::distrib_normal_score_d3(d, y, z, z1, z2);
        const auto z4 = ld::distrib_normal_score_d4(d, y, z, z1, z2, z3);
        const auto ord = ld::distrib_normal_score_orders<6>(d, y);

        int col = 0;
        out(i, col++) = z;
        for (int c = 0; c < z1.size; ++c) out(i, col++) = z1[c];
        for (int c = 0; c < z2.size; ++c) out(i, col++) = z2[c];
        for (int c = 0; c < z3.size; ++c) out(i, col++) = z3[c];
        for (int c = 0; c < z4.size; ++c) out(i, col++) = z4[c];
        for (int J = 1; J <= 6; ++J) {
          out(i, col++) = ord.z0[J];
          if (6 - J >= 1) {
            for (int p = 0; p < P; ++p) out(i, col++) = ord.z1[J][p];
          }
          if (6 - J >= 2) {
            for (int pq = 0; pq < P2; ++pq) out(i, col++) = ord.z2[J][pq];
          }
        }
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst_theta[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  int worst_theta_row[5] = {0, 0, 0, 0, 0};
  // the derivatives in y have their own bounds for |z| <= 8 (region 0) and for the far tails (region 1),
  // where (log f)' and z z' nearly cancel
  double worst_y[2][6] = {};
  int worst_y_row[2][6] = {};
  int worst_y_J[2][6] = {};
  int worst_y_K[2][6] = {};

  for (int i = 0; i < n; ++i) {
    const double abs_zy = std::fabs(rows[i].v[n_theta]);
    const int region = std::fabs(rows[i].v[0]) <= 8.0 ? 0 : 1;
    double max_zp = 0.0;
    for (int p = 0; p < P; ++p) max_zp = std::fmax(max_zp, std::fabs(rows[i].v[1 + p]));

    // Order 0 (z)
    {
      const double ref0 = rows[i].v[0];
      const double got0 = h_out(i, 0);
      const double e0 = std::fabs(got0 - ref0) / std::fmax(1.0, std::fabs(ref0)) / eps;
      if (worst_theta[0] == worst_theta[0] && !(e0 <= worst_theta[0])) {
        worst_theta[0] = e0;
        worst_theta_row[0] = i;
      }
    }

    // Parameter-only orders 1..4
    int col = 1;
    for (int K = 1; K <= 4; ++K) {
      const int m = ld::sym_tensor_size(P, K);
      double err = 0.0, ref_max = 0.0;
      for (int c = 0; c < m; ++c) {
        const double ref = rows[i].v[col + c];
        const double got = h_out(i, col + c);
        const double diff = std::fabs(got - ref);
        if (err == err && !(diff <= err)) err = diff;
        ref_max = std::fmax(ref_max, std::fabs(ref));
      }
      double sp = 1.0;
      for (int k = 0; k < K; ++k) sp *= max_zp;
      const double scale = std::fmax(ref_max, sp);
      const double e = (err == 0.0 && scale == 0.0) ? 0.0 : err / scale / eps;
      if (worst_theta[K] == worst_theta[K] && !(e <= worst_theta[K])) {
        worst_theta[K] = e;
        worst_theta_row[K] = i;
      }
      col += m;
    }

    // Mixed y and theta blocks: J = 1..6, K = 0..min(2, 6 - J)
    for (int J = 1; J <= 6; ++J) {
      const int k_max = (6 - J < 2) ? (6 - J) : 2;
      for (int K = 0; K <= k_max; ++K) {
        const int m = (K == 0) ? 1 : (K == 1 ? P : P2);
        double err = 0.0, ref_max = 0.0;
        for (int c = 0; c < m; ++c) {
          const double ref = rows[i].v[col + c];
          const double got = h_out(i, col + c);
          const double diff = std::fabs(got - ref);
          if (err == err && !(diff <= err)) err = diff;
          ref_max = std::fmax(ref_max, std::fabs(ref));
        }
        double sp = 1.0;
        for (int j = 0; j < J; ++j) sp *= abs_zy;
        for (int k = 0; k < K; ++k) sp *= max_zp;
        const double scale = std::fmax(ref_max, sp);
        const double e = (err == 0.0 && scale == 0.0) ? 0.0 : err / scale / eps;
        const int slot = J + K - 1;
        if (worst_y[region][slot] == worst_y[region][slot] && !(e <= worst_y[region][slot])) {
          worst_y[region][slot] = e;
          worst_y_row[region][slot] = i;
          worst_y_J[region][slot] = J;
          worst_y_K[region][slot] = K;
        }
        col += m;
      }
    }
  }

  for (int K = 0; K <= 4; ++K) {
    const auto& r = rows[worst_theta_row[K]];
    if constexpr (P == 3) {
      MESSAGE("[", std::string(law), "] theta K=", K, ": worst ", worst_theta[K], " eps at row ", worst_theta_row[K],
              " (theta=", r.theta0, ",", r.theta1, ",", r.theta2, " y=", r.y, ")");
    } else {
      MESSAGE("[", std::string(law), "] theta K=", K, ": worst ", worst_theta[K], " eps at row ", worst_theta_row[K],
              " (theta=", r.theta0, ",", r.theta1, " y=", r.y, ")");
    }
    INFO("law = " << std::string(law) << ", theta order K = " << K);
    CHECK(worst_theta[K] <= bound_theta[K]);
  }

  for (int region = 0; region < 2; ++region) {
    for (int tot = 1; tot <= 6; ++tot) {
      const int slot = tot - 1;
      const auto& r = rows[worst_y_row[region][slot]];
      if constexpr (P == 3) {
        MESSAGE("[", std::string(law), "] y ", std::string(region == 0 ? "|z| <= 8" : "|z| > 8"), " total=", tot, " (J=", worst_y_J[region][slot], ",K=", worst_y_K[region][slot], "): worst ",
                worst_y[region][slot], " eps at row ", worst_y_row[region][slot], " (theta=", r.theta0, ",", r.theta1, ",", r.theta2,
                " y=", r.y, ")");
      } else {
        MESSAGE("[", std::string(law), "] y ", std::string(region == 0 ? "|z| <= 8" : "|z| > 8"), " total=", tot, " (J=", worst_y_J[region][slot], ",K=", worst_y_K[region][slot], "): worst ",
                worst_y[region][slot], " eps at row ", worst_y_row[region][slot], " (theta=", r.theta0, ",", r.theta1, " y=", r.y, ")");
      }
      INFO("law = " << std::string(law) << ", y total order = " << tot);
      CHECK(worst_y[region][slot] <= bound_y[region][slot]);
    }
  }
}
