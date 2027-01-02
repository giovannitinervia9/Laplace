// Expectation Propagation for the Gaussian-lasso integral with a precision shift eps
// (include/laplace/math/gaussian_laplace_ep.hpp): against the mpmath fixed-point references in
// gaussian_laplace_ep_shift.csv, equivalence of a zero shift to a null pointer, and refused shifts.

#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace_ep.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using HostRows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

constexpr int KM = 6;
constexpr int S_MAX = KM * (KM + 1) / 2;
constexpr int off_m = 1;
constexpr int off_S = 1 + KM;
constexpr int off_lam = 1 + KM + S_MAX;
constexpr int off_eps = 1 + KM + S_MAX + KM;
constexpr int n_x_cols = 1 + KM + S_MAX + KM + KM;
constexpr int n_y_cols = 4 + 1 + KM + S_MAX;

constexpr int n_refused = 4;

constexpr double bound_log_z = 1e-13;
constexpr double bound_mean = 1e-13;
constexpr double bound_cov = 1e-13;
constexpr double bound_zero_shift = 1e-13;

struct EpShiftRefRow {
  std::string name;
  int k = 0;
  std::vector<double> m;
  std::vector<double> S;    // packed lower by rows
  std::vector<double> lam;
  std::vector<double> eps;
  double hi = 0.0;
  double lo = 0.0;
  std::vector<double> mu;
  std::vector<double> V;    // packed upper by rows
  int sweeps = 0;
};

std::string trim_token(const std::string& s) {
  const std::size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  const std::size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// Reference rows from gaussian_laplace_ep_shift.csv: first line is a '#' comment.
std::vector<EpShiftRefRow> read_ep_shift_rows() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/gaussian_laplace_ep_shift.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);  // skip '#' header comment
  std::vector<EpShiftRefRow> rows;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> tok;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) tok.push_back(cell);
    if (tok.empty()) continue;
    REQUIRE(tok.size() >= 2);
    EpShiftRefRow r;
    r.name = trim_token(tok[0]);
    r.k = std::atoi(tok[1].c_str());
    REQUIRE(r.k >= 1);
    REQUIRE(r.k <= KM);
    const int ns = r.k * (r.k + 1) / 2;
    REQUIRE(tok.size() == std::size_t(5 + 4 * r.k + 2 * ns));
    std::size_t pos = 2;
    r.m.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.m[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.S.resize(ns);
    for (int i = 0; i < ns; ++i) r.S[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.lam.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.lam[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.eps.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.eps[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.hi = std::strtod(tok[pos++].c_str(), nullptr);
    r.lo = std::strtod(tok[pos++].c_str(), nullptr);
    r.mu.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.mu[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.V.resize(ns);
    for (int i = 0; i < ns; ++i) r.V[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.sweeps = std::atoi(tok[pos++].c_str());
    rows.push_back(std::move(r));
  }
  REQUIRE(!rows.empty());
  return rows;
}

// Reference rows packed at fixed offsets: x(i, 0) = k, m at off_m, S at off_S, lam at off_lam, eps at off_eps.
// y(i, 0) log Z, y(i, 1) sweeps, y(i, 2) damping, y(i, 3) converged, y(i, 4..) kap.
struct GaussianLaplaceEpShiftRows {
  Rows x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    y(i, 0) = lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &y(i, 4), &w(i, 0), &st,
                                                &x(i, off_eps));
    y(i, 1) = double(st.sweeps);
    y(i, 2) = st.damping;
    y(i, 3) = st.converged ? 1.0 : 0.0;
  }
};

// Row 0 evaluates with eps = {0, 0, 0}, row 1 with nullptr.
struct GaussianLaplaceEpShiftZero {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    const double m[3] = {0.3, -0.7, 1.1};
    const double S[6] = {1.0, 0.5, 1.0, 0.5, 0.5, 1.0};
    const double lam[3] = {1.0, 2.0, 0.5};
    const double eps[3] = {0.0, 0.0, 0.0};
    lm::gaussian_laplace_ep_status st;
    y(c, 0) = lm::gaussian_laplace_ep_cumulants(3, m, S, lam, &y(c, 4), &w(c, 0), &st, c == 0 ? eps : nullptr);
    y(c, 1) = double(st.sweeps);
    y(c, 2) = st.damping;
    y(c, 3) = st.converged ? 1.0 : 0.0;
  }
};

// Refused shifts: -1, NaN, infinity, and eps_j = 1 where lam_j = 0.
struct GaussianLaplaceEpShiftRefused {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    const double m[3] = {0.3, -0.7, 1.1};
    const double S[6] = {1.0, 0.5, 1.0, 0.5, 0.5, 1.0};
    double lam[3] = {1.0, 2.0, 0.5};
    double eps[3] = {0.0, 0.0, 0.0};
    if (c == 0) eps[1] = -1.0;
    if (c == 1) eps[1] = dm::nan();
    if (c == 2) eps[1] = dm::inf();
    if (c == 3) lam[1] = 0.0, eps[1] = 1.0;
    lm::gaussian_laplace_ep_status st;
    y(c, 0) = lm::gaussian_laplace_ep_cumulants(3, m, S, lam, &y(c, 4), &w(c, 0), &st, eps);
    y(c, 1) = double(st.sweeps);
    y(c, 2) = st.damping;
    y(c, 3) = st.converged ? 1.0 : 0.0;
  }
};

}  // namespace

// Kernel launchers have external linkage for nvcc.
HostRows gaussian_laplace_ep_shift_rows_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols);
  Kokkos::deep_copy(x, hx);
  Rows y("y", n, n_y_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Kokkos::parallel_for("gaussian_laplace_ep_shift_rows", Team(int(n), 1), GaussianLaplaceEpShiftRows{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_shift_zero_run() {
  Rows y("y", 2, 4 + 1 + 3 + 6);
  Rows w("w", 2, lm::gaussian_laplace_ep_scratch(3));
  Kokkos::parallel_for("gaussian_laplace_ep_shift_zero", Kokkos::RangePolicy<>(0, 2),
                       GaussianLaplaceEpShiftZero{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_shift_refused_run() {
  Rows y("y", n_refused, 4 + 1 + 3 + 6);
  Rows w("w", n_refused, lm::gaussian_laplace_ep_scratch(3));
  Kokkos::deep_copy(y, 7.0);
  Kokkos::parallel_for("gaussian_laplace_ep_shift_refused", Kokkos::RangePolicy<>(0, n_refused),
                       GaussianLaplaceEpShiftRefused{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

TEST_CASE("gaussian_laplace_ep_cumulants with shift: against the mpmath fixed point") {
  const auto rows = read_ep_shift_rows();
  HostRows hx("hx", rows.size(), n_x_cols);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    hx(i, 0) = double(r.k);
    for (int p = 0; p < r.k; ++p) hx(i, off_m + p) = r.m[p];
    for (std::size_t q = 0; q < r.S.size(); ++q) hx(i, off_S + q) = r.S[q];
    for (int p = 0; p < r.k; ++p) hx(i, off_lam + p) = r.lam[p];
    for (int p = 0; p < r.k; ++p) hx(i, off_eps + p) = r.eps[p];
  }

  const auto y = gaussian_laplace_ep_shift_rows_run(hx);

  double worst_z = 0.0, worst_m = 0.0, worst_v = 0.0;
  std::string name_z, name_m, name_v;
  int bad = 0;

  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const int k = r.k;
    INFO("row ", r.name, " (k = ", k, ")");
    CHECK(y(i, 3) == 1.0);
    CHECK(y(i, 4) == 0.0);

    std::vector<double> sd(k);
    for (int p = 0, q = 0; p < k; ++p) {
      sd[p] = std::sqrt(r.V[q]);
      q += k - p;
    }

    const double err_z = std::fabs((y(i, 0) - r.hi) - r.lo);
    double err_m = 0.0;
    for (int p = 0; p < k; ++p) {
      const double d = std::fabs(y(i, 5 + p) - r.mu[p]) / sd[p];
      err_m = (d == d) ? std::fmax(err_m, d) : d;
    }
    double err_v = 0.0;
    for (int p = 0, q = 0; p < k; ++p)
      for (int l = p; l < k; ++l, ++q) {
        const double d = std::fabs(y(i, 5 + k + q) - r.V[q]) / (sd[p] * sd[l]);
        err_v = (d == d) ? std::fmax(err_v, d) : d;
      }

    if (!std::isfinite(err_z) || !std::isfinite(err_m) || !std::isfinite(err_v)) ++bad;
    if (!std::isfinite(err_z) || err_z > worst_z || name_z.empty()) worst_z = err_z, name_z = r.name;
    if (!std::isfinite(err_m) || err_m > worst_m || name_m.empty()) worst_m = err_m, name_m = r.name;
    if (!std::isfinite(err_v) || err_v > worst_v || name_v.empty()) worst_v = err_v, name_v = r.name;
  }

  CHECK(bad == 0);
  MESSAGE("shift vs mpmath (", rows.size(), " rows): worst log Z ", worst_z, " (", name_z, "), mean ", worst_m, " (",
          name_m, "), cov ", worst_v, " (", name_v, ")");
  CHECK(worst_z <= bound_log_z);
  CHECK(worst_m <= bound_mean);
  CHECK(worst_v <= bound_cov);
}

TEST_CASE("gaussian_laplace_ep_cumulants with shift: a shift of zero") {
  const auto y = gaussian_laplace_ep_shift_zero_run();
  CHECK(y(0, 3) == 1.0);
  CHECK(y(1, 3) == 1.0);
  const double err_z = std::fabs(y(0, 0) - y(1, 0));
  double err_kap = 0.0;
  for (int q = 0; q < 1 + 3 + 6; ++q) err_kap = std::fmax(err_kap, std::fabs(y(0, 4 + q) - y(1, 4 + q)));
  MESSAGE("shift of zero vs nullptr: log Z diff ", err_z, ", max kap diff ", err_kap);
  CHECK(err_z <= bound_zero_shift);
  CHECK(err_kap <= bound_zero_shift);
}

TEST_CASE("gaussian_laplace_ep_cumulants with shift: refused shifts") {
  const auto y = gaussian_laplace_ep_shift_refused_run();
  for (int c = 0; c < n_refused; ++c) {
    INFO("case ", c);
    CHECK(std::isnan(y(c, 0)));
    CHECK(y(c, 3) == 0.0);
    CHECK(y(c, 2) == 0.0);
    for (int q = 0; q < 1 + 3 + 6; ++q) CHECK(std::isnan(y(c, 4 + q)));
  }
}
