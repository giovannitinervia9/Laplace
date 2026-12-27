// Parameter derivatives of orders 1 to 6 of log F, log S and log M for transformed laws that
// lose mass, evaluated inside Kokkos kernels against tests/data/reference/distrib_transformed_mass.csv.
// Set LAPLACE_PRINT_ERRORS=1 to print the largest relative error by case and order.
#include <doctest/doctest.h>

#include "check_common.hpp"
#include "transformed_mass_common.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using tm_dk_view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

template <int K, class D>
void transformed_mass_dk_kernel(D base, tm_dk_view2 par, tm_dk_view2 out) {
  Kokkos::parallel_for(
      "transformed_mass_dk", par.extent(0), KOKKOS_LAMBDA(const int r) {
        const double th[2] = {par(r, 0), par(r, 1)};
        const D d = base.at_unit(th, nullptr);
        const int what = static_cast<int>(par(r, 2));
        const double y = what == 3 ? d.support_upper() : par(r, 3);
        const bool upper = (what == 2);
        const auto t = d.template log_cdf_tail_dk<K>(y, upper);
        for (int i = 0; i < K + 1; ++i) out(r, i) = t[i];
      });
}

namespace {

using laplace_distrib_check::position_of;
using transformed_mass_test::case_name;
using transformed_mass_test::read_rows;
using transformed_mass_test::row;

constexpr double dk_bound[3][6] = {
    {8e-15, 1.5e-14, 2e-14, 2e-14, 4.5e-14, 4.5e-14},     // measured at most 1.1e-14
    {6e-15, 1.2e-14, 2.5e-14, 2.5e-14, 1e-14, 2e-14},     // measured at most 6.4e-15
    {2.5e-14, 1.5e-14, 2e-14, 1e-12, 5e-13, 5e-13},       // measured at most 2.4e-13
};

struct group_key {
  int what;
  double p1;
  double p2;
  double y;
  bool operator<(const group_key& o) const {
    return std::tie(what, p1, p2, y) < std::tie(o.what, o.p1, o.p2, o.y);
  }
};

template <int K, class D>
void check_case_order(int case_id, const std::vector<row>& all, const D& base) {
  std::map<group_key, std::vector<row>> groups;
  for (const auto& r : all) {
    if (r.what < 1 || r.what > 3) continue;
    if (r.a + r.b != K) continue;
    groups[{r.what, r.p1, r.p2, r.y}].push_back(r);
  }
  const int ng = int(groups.size());
  REQUIRE(ng > 0);
  std::vector<group_key> keys;
  std::vector<std::vector<row>> gvec;
  keys.reserve(ng);
  gvec.reserve(ng);
  for (auto& [k, v] : groups) {
    keys.push_back(k);
    gvec.push_back(std::move(v));
  }

  tm_dk_view2 par("par", ng, 4);
  tm_dk_view2 out("out", ng, K + 1);
  auto hp = Kokkos::create_mirror_view(par);
  for (int g = 0; g < ng; ++g) {
    hp(g, 0) = keys[g].p1;
    hp(g, 1) = keys[g].p2;
    hp(g, 2) = static_cast<double>(keys[g].what);
    hp(g, 3) = keys[g].y;
  }
  Kokkos::deep_copy(par, hp);
  transformed_mass_dk_kernel<K>(base, par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst = -1.0;
  row worst_z{};
  for (int g = 0; g < ng; ++g) {
    const auto& rows = gvec[g];
    double scale = 0.0;
    for (const auto& z : rows) scale = std::fmax(scale, std::fabs(z.hi));
    if (!(scale > 0.0)) scale = 1.0;
    for (const auto& z : rows) {
      std::vector<int> idx;
      idx.reserve(K);
      for (int i = 0; i < z.a; ++i) idx.push_back(0);
      for (int i = 0; i < z.b; ++i) idx.push_back(1);
      const int pos = position_of(2, idx);
      REQUIRE(pos >= 0);
      REQUIRE(pos <= K);
      const double x = ho(g, pos);
      const double err = std::isfinite(x) ? std::fabs((x - z.hi) - z.lo) / scale : INFINITY;
      if (err > worst) {
        worst = err;
        worst_z = z;
      }
      INFO(std::string(case_name(case_id)) << " K=" << K << " what " << z.what << " (" << z.a << "," << z.b << ") p1 "
                                           << z.p1 << " p2 " << z.p2 << " y " << z.y << " ref (" << z.hi << " + "
                                           << z.lo << ") val " << x << " rel err " << err);
      CHECK(err <= dk_bound[case_id][K - 1]);
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("transformed mass dk %-18s K=%d (%d groups): worst %.3g (what=%d, a=%d, b=%d, p1=%.17g, p2=%.17g, y=%.17g)\n",
                case_name(case_id), K, ng, worst, worst_z.what, worst_z.a, worst_z.b, worst_z.p1, worst_z.p2,
                worst_z.y);
  }
}

template <class D>
void check_case_all_orders(int case_id, const D& base) {
  const auto all = read_rows(case_id);
  check_case_order<1>(case_id, all, base);
  check_case_order<2>(case_id, all, base);
  check_case_order<3>(case_id, all, base);
  check_case_order<4>(case_id, all, base);
  check_case_order<5>(case_id, all, base);
  check_case_order<6>(case_id, all, base);
}

}  // namespace

TEST_CASE("transformed mass dk: gaussian1 through log, orders 1 to 6") {
  check_case_all_orders(0, transformed_mass_test::make_case0_base());
}

TEST_CASE("transformed mass dk: gaussian1 through inverse, orders 1 to 6") {
  check_case_all_orders(1, transformed_mass_test::make_case1_base());
}

TEST_CASE("transformed mass dk: gamma1 through logit, orders 1 to 6") {
  check_case_all_orders(2, transformed_mass_test::make_case2_base());
}
