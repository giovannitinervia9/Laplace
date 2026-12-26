// Values of log p(k), log F(k) and log(1 - F(k)) of negbin2, negbin1 and pig, computed inside
// Kokkos kernels on the default execution space against the reference values in
// tests/data/reference/distrib_count_values.csv. Set LAPLACE_PRINT_ERRORS=1 to print the largest
// error of each quantity with its k, mu and q. The bounds are twice the errors measured on gcc.
#include <doctest/doctest.h>

#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace count_values {

namespace ld = laplace::distrib;
using view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

struct row {
  int what;
  long long k;
  double hi, lo, mu, q;
};

inline std::vector<row> read_rows(int law) {
  std::vector<row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_count_values.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    int lw, what;
    long long k;
    char hi[64], lo[64], mu[64], q[64];
    if (std::sscanf(line, "%d,%d,%lld,%63[^,],%63[^,],%63[^,],%63s", &lw, &what, &k, hi, lo, mu, q) != 7 || lw != law)
      continue;
    rows.push_back({what, k, std::strtod(hi, nullptr), std::strtod(lo, nullptr), std::strtod(mu, nullptr),
                    std::strtod(q, nullptr)});
  }
  std::fclose(f);
  return rows;
}

// Named function with external linkage launches the kernel (not a lambda in a TEST_CASE).
template <class Law>
void value_kernel(view2 par, Kokkos::View<double*> out) {
  Kokkos::parallel_for("count_values", par.extent(0), KOKKOS_LAMBDA(const int r) {
    const auto d = Law::make(par(r, 0), par(r, 1));
    const int what = static_cast<int>(par(r, 2));
    const double k = par(r, 3);
    out(r) = what == 0 ? d.logpmf(k) : (what == 1 ? ld::distrib_log_cdf(d, k) : ld::distrib_log_ccdf(d, k));
  });
}

template <class Law>
void check_law(int law, const char* name, int n_rows, const double (&bound)[3]) {
  const auto rows = read_rows(law);
  REQUIRE(int(rows.size()) == n_rows);
  const int nr = int(rows.size());
  view2 par("par", nr, 4);
  Kokkos::View<double*> out("out", nr);
  auto hp = Kokkos::create_mirror_view(par);
  for (int r = 0; r < nr; ++r) {
    hp(r, 0) = rows[r].mu;
    hp(r, 1) = rows[r].q;
    hp(r, 2) = static_cast<double>(rows[r].what);
    hp(r, 3) = static_cast<double>(rows[r].k);
  }
  Kokkos::deep_copy(par, hp);
  value_kernel<Law>(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  const char* what_lab[3] = {"logpmf", "log_cdf", "log_ccdf"};
  double worst[3] = {-1.0, -1.0, -1.0};
  int worst_row[3] = {-1, -1, -1};
  for (int r = 0; r < nr; ++r) {
    const auto& z = rows[r];
    REQUIRE(z.what >= 0);
    REQUIRE(z.what <= 2);
    const double x = ho(r);
    const double scale = 0x1p-52 * std::fmax(std::fabs(z.hi), 1.0);
    const double err = std::isfinite(x) ? std::fabs((x - z.hi) - z.lo) / scale : INFINITY;
    if (worst_row[z.what] < 0 || err > worst[z.what]) {
      worst[z.what] = err;
      worst_row[z.what] = r;
    }
    INFO(std::string(name) << " " << std::string(what_lab[z.what]) << " (what " << z.what << ") k " << z.k << " mu "
                           << z.mu << " q " << z.q << " ref (" << z.hi << " + " << z.lo << ") val " << x << " err "
                           << err);
    CHECK(err <= bound[z.what]);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("count values %-7s (%d rows), worst eps by quantity:\n", name, nr);
    for (int w = 0; w < 3; ++w) {
      if (worst_row[w] < 0) continue;
      const auto& z = rows[worst_row[w]];
      std::printf("  %-8s %.3g (k=%lld, mu=%.17g, q=%.17g)\n", what_lab[w], worst[w], z.k, z.mu, z.q);
    }
  }
}

}  // namespace count_values

struct cv_negbin2 {
  static LAPLACE_HD laplace::distrib::negbin2_distrib make(double mu, double q) { return {mu, q}; }
};

struct cv_negbin1 {
  static LAPLACE_HD laplace::distrib::negbin1_distrib make(double mu, double q) { return {mu, q}; }
};

struct cv_pig {
  static LAPLACE_HD laplace::distrib::pig_distrib make(double mu, double q) { return {mu, q}; }
};

TEST_CASE("distrib negbin2: values of log p, log F and log(1 - F) against reference") {
  const double bound[3] = {23, 7.6, 9.2};
  count_values::check_law<cv_negbin2>(0, "negbin2", 555, bound);
}

TEST_CASE("distrib negbin1: values of log p, log F and log(1 - F) against reference") {
  const double bound[3] = {16, 13, 16};
  count_values::check_law<cv_negbin1>(1, "negbin1", 555, bound);
}

TEST_CASE("distrib pig: values of log p, log F and log(1 - F) against reference") {
  const double bound[3] = {260, 260, 290};
  count_values::check_law<cv_pig>(3, "pig", 855, bound);
}
