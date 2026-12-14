// The cumulants to order 7 of the one-dimensional Gaussian-lasso integral continued
// to a negative variance, gaussian_laplace_basin_cumulants
// (include/laplace/math/gaussian_laplace_basin.hpp), against the mpmath references
// of tools/reference/gaussian_laplace_basin.py, evaluated in a Kokkos kernel on the
// default execution space.

#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/gaussian_laplace_basin.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lm = laplace::math;
using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;

constexpr int CR = 7;
constexpr double bound_logI = 8.4e-15;  // measured 5.59e-15
// measured 6.26e-16, 1.50e-15, 2.17e-15, 2.90e-15, 3.68e-15, 4.37e-15, 5.18e-15
constexpr double bound_kap[8] = {0, 9.4e-16, 2.3e-15, 3.3e-15, 4.4e-15, 5.5e-15, 6.6e-15, 7.8e-15};
constexpr int n_invalid = 7;

std::vector<std::vector<double>> read_basin_rows(const char* name) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + name);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::vector<std::vector<double>> v;
  while (std::getline(f, line)) {
    std::vector<double> x;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) x.push_back(std::strtod(tok.c_str(), nullptr));
    if (!x.empty()) v.push_back(x);
  }
  return v;
}

// Columns of x: m, sigma, lam, hi, lo, kap[8].
// Columns of y: log I, kap[0..7].
struct GaussianLaplaceBasin {
  Rows x, y;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    y(i, 0) = lm::gaussian_laplace_basin_cumulants(CR, x(i, 0), x(i, 1), x(i, 2), &y(i, 1));
  }
};

// Evaluates orders 1..7 on each selected row: row index r = i / CR, order n = (i % CR) + 1.
// Columns of y: log I, kap[0..7].
struct GaussianLaplaceBasinOrders {
  Rows x, y;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    const int r = i / CR;
    const int order = (i % CR) + 1;
    y(i, 0) = lm::gaussian_laplace_basin_cumulants(order, x(r, 0), x(r, 1), x(r, 2), &y(i, 1));
  }
};

// Invalid arguments: y(c, 0) the return, y(c, 1..8) kap.
struct GaussianLaplaceBasinInvalid {
  Rows y;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    int order = 2;
    double m = 0.0, sigma = -1.0, lam = 1.0;
    if (c == 0) sigma = 0.0;
    if (c == 1) sigma = 1.0;
    if (c == 2) sigma = -std::numeric_limits<double>::infinity();
    if (c == 3) m = -2.0;  // lam = 1, sigma = -1 => a_+ = 1 + 1 * (-2) = -1 <= 0
    if (c == 4) lam = std::numeric_limits<double>::quiet_NaN();
    if (c == 5) order = 0;
    if (c == 6) order = 8;
    y(c, 0) = lm::gaussian_laplace_basin_cumulants(order, m, sigma, lam, &y(c, 1));
  }
};

}  // namespace

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_basin_run(
    const std::vector<std::vector<double>>& v) {
  Rows x("x", v.size(), v[0].size());
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t i = 0; i < v.size(); ++i)
    for (std::size_t j = 0; j < v[i].size(); ++j) h(i, j) = v[i][j];
  Kokkos::deep_copy(x, h);
  Rows y("y", v.size(), 1 + CR + 1);
  Kokkos::parallel_for("gaussian_laplace_basin", Kokkos::RangePolicy<>(0, int(v.size())), GaussianLaplaceBasin{x, y});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_basin_orders_run(
    const std::vector<std::vector<double>>& v) {
  Rows x("x", v.size(), 3);
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t i = 0; i < v.size(); ++i)
    for (int j = 0; j < 3; ++j) h(i, j) = v[i][j];
  Kokkos::deep_copy(x, h);
  const int total = int(v.size()) * CR;
  Rows y("y", total, 1 + CR + 1);
  Kokkos::parallel_for("gaussian_laplace_basin_orders", Kokkos::RangePolicy<>(0, total),
                       GaussianLaplaceBasinOrders{x, y});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_basin_invalid_run() {
  Rows y("y", n_invalid, 1 + CR + 1);
  Kokkos::deep_copy(y, 7.0);
  Kokkos::parallel_for("gaussian_laplace_basin_invalid", Kokkos::RangePolicy<>(0, n_invalid),
                       GaussianLaplaceBasinInvalid{y});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

TEST_CASE("gaussian_laplace_basin_cumulants: orders 1..7 against mpmath") {
  const auto rows = read_basin_rows("gaussian_laplace_basin.csv");
  REQUIRE(!rows.empty());
  const auto y = gaussian_laplace_basin_run(rows);

  double worst_logI = 0.0;
  double worst_kap[8] = {};
  int bad = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    REQUIRE(r.size() == 13);
    const double sigma = r[1];
    const double hi = r[3];
    const double lo = r[4];
    const double err_logI = std::fabs((y(i, 0) - hi) - lo) / std::fmax(std::fabs(hi + lo), 1e-300);
    if (!std::isfinite(err_logI)) ++bad;
    worst_logI = std::fmax(worst_logI, err_logI);
    CHECK(y(i, 1) == 0.0);
    for (int k = 1; k <= CR; ++k) {
      // the scale |sigma|^(k/2), or the cumulant itself where it is larger (lopsided slacks,
      // x_+ = 6 and x_- = 0.05, give kap7 about 1e9 times the scale)
      const double sc = std::fmax(std::pow(std::fabs(sigma), 0.5 * k), std::fabs(r[5 + k]));
      const double err_k = std::fabs(y(i, 1 + k) - r[5 + k]) / sc;
      if (!std::isfinite(err_k)) ++bad;
      worst_kap[k] = std::fmax(worst_kap[k], err_k);
    }
  }

  MESSAGE("MEASURE basin logI ", worst_logI);
  for (int k = 1; k <= CR; ++k) MESSAGE("MEASURE basin kap", k, " ", worst_kap[k]);
  CHECK(bad == 0);
  CHECK(worst_logI <= bound_logI);
  for (int k = 1; k <= CR; ++k) {
    INFO("order = ", k);
    CHECK(worst_kap[k] <= bound_kap[k]);
  }
}

TEST_CASE("gaussian_laplace_basin_cumulants: orders below 7 give the same leading entries") {
  const auto rows = read_basin_rows("gaussian_laplace_basin.csv");
  REQUIRE(rows.size() >= 5);
  const std::size_t pick[5] = {0, rows.size() / 4, rows.size() / 2, (3 * rows.size()) / 4, rows.size() - 1};
  std::vector<std::vector<double>> sub;
  sub.reserve(5);
  for (std::size_t idx : pick) sub.push_back(rows[idx]);

  const auto y = gaussian_laplace_basin_orders_run(sub);
  for (int r = 0; r < 5; ++r) {
    const int base7 = r * CR + (CR - 1);
    for (int n = 1; n < CR; ++n) {
      const int row_n = r * CR + (n - 1);
      INFO("row = ", r, ", order = ", n);
      CHECK(y(row_n, 0) == y(base7, 0));
      for (int k = 0; k <= n; ++k) CHECK(y(row_n, 1 + k) == y(base7, 1 + k));
    }
  }
}

TEST_CASE("gaussian_laplace_basin_cumulants: joins gaussian_laplace_cumulants at S = 0") {
  // lam = 1 and the slacks a_+ = 0.7, a_- = 1.3 held fixed while the precision eps goes to 0 from
  // both sides; the limit is the two-sided exponential law of X - Y, X ~ Exp(a_+), Y ~ Exp(a_-)
  const double lam = 1.0, ap = 0.7, am = 1.3;
  std::vector<double> w(lm::gaussian_laplace_scratch(1, 7));
  double fact = 1.0;  // (r - 1)!
  double limit[6];
  for (int r = 1; r <= 5; ++r) {
    if (r > 1) fact *= double(r - 1);
    limit[r] = fact * (std::pow(ap, -r) + (r % 2 == 0 ? 1.0 : -1.0) * std::pow(am, -r));
  }
  double odd_part[2][6] = {};  // |dn + dp| / |dn|, the second-order part relative to the first
  int ie = 0;
  for (const double eps : {1e-3, 1e-4}) {
    const double sigma_neg = -1.0 / eps, m_neg = (ap - am) / (2.0 * eps);
    double kap_neg[8];
    lm::gaussian_laplace_basin_cumulants(7, m_neg, sigma_neg, lam, kap_neg);
    const double sigma_pos = 1.0 / eps, m_pos = -(ap - am) / (2.0 * eps);
    double kap_pos[8];
    lm::gaussian_laplace_cumulants(1, 7, &m_pos, &sigma_pos, &lam, kap_pos, w.data());
    double rf = 1.0;  // (r + 1)!
    for (int r = 1; r <= 5; ++r) {
      rf *= double(r + 1);
      const double dn = kap_neg[r] - limit[r], dp = kap_pos[r] - limit[r];
      const double tol = 50.0 * eps * std::pow(1.0 / 0.7, r + 2) * rf;
      INFO("eps = ", eps, ", r = ", r);
      MESSAGE("MEASURE basin join eps ", eps, " r ", r, " neg ", dn, " pos ", dp);
      CHECK(std::fabs(dn) <= tol);
      CHECK(std::fabs(dp) <= tol);
      CHECK(dn * dp < 0.0);
      odd_part[ie][r] = std::fabs(dn + dp) / std::fabs(dn);
    }
    ++ie;
  }
  // the deviations are a power series in the signed precision: the first-order parts cancel in dn + dp
  // and what remains is of second order, so its share falls by 10 when eps does (measured 2.1e-2 -> 2.1e-3)
  for (int r = 1; r <= 5; ++r) {
    INFO("r = ", r);
    CHECK(odd_part[1][r] <= 0.15 * odd_part[0][r]);
  }
}

TEST_CASE("gaussian_laplace_basin_cumulants: invalid arguments") {
  const auto y = gaussian_laplace_basin_invalid_run();
  for (int c = 0; c < n_invalid; ++c) {
    INFO("case ", c);
    CHECK(std::isnan(y(c, 0)));
    if (c < 5) {
      for (int k = 0; k <= 2; ++k) CHECK(std::isnan(y(c, 1 + k)));
    }
  }
}
