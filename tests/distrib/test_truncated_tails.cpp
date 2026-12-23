// truncated_distrib: log Z and its parameter derivatives to order 6 in the tails
// and across window widths, against mpmath references
// (tests/data/reference/distrib_truncated_tails.csv, written by
// tools/reference/distrib_truncated_tails.py).
//
// Each law (gaussian1, gamma1, poisson, negbin2) is evaluated inside a Kokkos
// kernel via log_norm_term<6>() and log_norm(). On the host, every order 0 to 6
// is checked against its measured bound in units of machine epsilon, and
// log_norm() is checked against the value returned by log_norm_term<6>().
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

namespace {

struct tails_row {
  std::string law;
  double theta0, theta1, a, b;
  double v[28];
};

std::vector<tails_row> read_tails_reference() {
  std::vector<tails_row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_truncated_tails.csv", "r");
  REQUIRE(f != nullptr);
  char line[2048];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    const char* comma = std::strchr(line, ',');
    if (comma == nullptr) continue;
    tails_row r;
    r.law.assign(line, static_cast<std::size_t>(comma - line));
    const char* p = comma + 1;
    double nums[32];
    bool ok = true;
    for (int k = 0; k < 32; ++k) {
      char* end = nullptr;
      nums[k] = std::strtod(p, &end);
      if (end == p) {
        ok = false;
        break;
      }
      p = (*end == ',') ? end + 1 : end;
    }
    if (!ok) continue;
    r.theta0 = nums[0];
    r.theta1 = nums[1];
    r.a = nums[2];
    r.b = nums[3];
    for (int k = 0; k < 28; ++k) r.v[k] = nums[4 + k];
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

}  // namespace

template <class D>
void truncated_tails_case(const char* law, const double (&bound)[7]) {
  constexpr int P = D::n_params;
  constexpr int total = ld::detail_atom_mixture::flat_tensors<P, 6>::total;
  constexpr double eps = 2.220446049250313e-16;

  const auto all = read_tails_reference();
  REQUIRE(all.size() == 70);

  std::vector<tails_row> rows;
  for (const auto& r : all)
    if (r.law == law) rows.push_back(r);
  REQUIRE(!rows.empty());

  const int n = static_cast<int>(rows.size());
  Kokkos::View<double**, Kokkos::LayoutRight> in("in", n, 4);
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    h_in(i, 0) = rows[i].theta0;
    h_in(i, 1) = rows[i].theta1;
    h_in(i, 2) = rows[i].a;
    h_in(i, 3) = rows[i].b;
  }
  Kokkos::deep_copy(in, h_in);

  Kokkos::View<double**, Kokkos::LayoutRight> out("out", n, 2 + total);
  Kokkos::parallel_for(
      "distrib_truncated_tails", n, KOKKOS_LAMBDA(const int i) {
        const double theta[2] = {in(i, 0), in(i, 1)};
        const ld::truncated_distrib<D> d{.parent = ld::distrib_at_unit(D{}, theta, nullptr),
                                         .lower = in(i, 2),
                                         .upper = in(i, 3)};
        const auto z = d.template log_norm_term<6>();
        out(i, 0) = z.lv;
        for (int j = 0; j < z.t.total; ++j) out(i, 1 + j) = z.t.v[j];
        out(i, 1 + z.t.total) = d.log_norm();
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < n; ++i) {
    const double lv = h_out(i, 0);
    const double ln = h_out(i, 1 + total);
    INFO("law = " << std::string(law) << ", row = " << i << ", [" << rows[i].a << ", " << rows[i].b << "]");
    CHECK(std::fabs(ln - lv) <= 4.0 * eps * std::fmax(1.0, std::fabs(lv)));

    const double ref0 = rows[i].v[0];
    const double e0 = std::fabs(lv - ref0) / std::fmax(1.0, std::fabs(ref0)) / eps;
    if (worst[0] == worst[0] && !(e0 <= worst[0])) worst[0] = e0;

    for (int K = 1; K <= 6; ++K) {
      const int off = ld::detail_atom_mixture::flat_tensors<P, 6>::offset(K);
      const int m = ld::sym_tensor_size(P, K);
      double err = 0.0, scale = 0.0;
      for (int c = 0; c < m; ++c) {
        const double ref = rows[i].v[1 + off + c];
        const double got = h_out(i, 1 + off + c);
        const double diff = std::fabs(got - ref);
        if (err == err && !(diff <= err)) err = diff;
        scale = std::fmax(scale, std::fabs(ref));
      }
      const double e = err / scale / eps;
      if (worst[K] == worst[K] && !(e <= worst[K])) worst[K] = e;
    }
  }

  std::printf("truncated tails %-10s (eps): %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n",
              law, worst[0], worst[1], worst[2], worst[3], worst[4], worst[5], worst[6]);
  for (int K = 0; K <= 6; ++K) {
    INFO("law = " << std::string(law) << ", K = " << K);
    CHECK(worst[K] <= bound[K]);
  }
}

TEST_CASE("truncated: log Z and its derivatives in the tails against mpmath, gaussian1") {
  const double bound[7] = {24, 10, 15, 20, 20, 25, 90};
  truncated_tails_case<ld::gaussian1_distrib>("gaussian1", bound);
}

TEST_CASE("truncated: log Z and its derivatives in the tails against mpmath, gamma1") {
  const double bound[7] = {30, 90, 90, 110, 200, 400, 700};
  truncated_tails_case<ld::gamma1_distrib>("gamma1", bound);
}

TEST_CASE("truncated: log Z and its derivatives in the tails against mpmath, poisson") {
  const double bound[7] = {5, 100, 15, 20, 25, 60, 500};
  truncated_tails_case<ld::poisson_distrib>("poisson", bound);
}

TEST_CASE("truncated: log Z and its derivatives in the tails against mpmath, negbin2") {
  const double bound[7] = {4, 30, 40, 180, 5000, 30000, 3500};
  truncated_tails_case<ld::negbin2_distrib>("negbin2", bound);
}
