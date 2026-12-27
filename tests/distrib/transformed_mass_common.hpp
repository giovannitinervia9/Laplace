// Shared reader and host-side law factories for the transformed-law lost-mass tests.
// Reads tests/data/reference/distrib_transformed_mass.csv:
//   case 0: gaussian1_distrib{mu, sigma} through log
//   case 1: gaussian1_distrib{mu, sigma} through inverse
//   case 2: gamma1_distrib{mu, phi} through logit
//   what: 0 = log f, 1 = log F, 2 = log S, 3 = log M (y unused)
//   a, b: derivative orders in p1 and p2.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/transformed.hpp>

#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace transformed_mass_test {

namespace lb = laplace::bijector;
namespace ld = laplace::distrib;

using tgauss = ld::transformed_distrib<ld::gaussian1_distrib>;
using tgamma = ld::transformed_distrib<ld::gamma1_distrib>;

struct row {
  int case_id;
  int what;
  int a;
  int b;
  double hi;
  double lo;
  double p1;
  double p2;
  double y;
};

inline std::vector<row> read_rows(int case_id) {
  std::vector<row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_transformed_mass.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    int c, what, a, b;
    char hi[64], lo[64], p1[64], p2[64], y[64];
    if (std::sscanf(line, "%d,%d,%d,%d,%63[^,],%63[^,],%63[^,],%63[^,],%63s", &c, &what, &a, &b, hi, lo, p1, p2, y) != 9 ||
        c != case_id)
      continue;
    rows.push_back({c, what, a, b, std::strtod(hi, nullptr), std::strtod(lo, nullptr), std::strtod(p1, nullptr),
                    std::strtod(p2, nullptr), std::strtod(y, nullptr)});
  }
  std::fclose(f);
  return rows;
}

inline const char* case_name(int case_id) {
  switch (case_id) {
    case 0: return "gaussian1/log";
    case 1: return "gaussian1/inverse";
    default: return "gamma1/logit";
  }
}

inline tgauss make_case0_base() {
  return ld::transformed(ld::gaussian1_distrib{1.0, 1.0}, lb::scalar_bijector{lb::scalar_bijector_map::log});
}

inline tgauss make_case1_base() {
  return ld::transformed(ld::gaussian1_distrib{1.0, 1.0}, lb::scalar_bijector{lb::scalar_bijector_map::inverse});
}

inline tgamma make_case2_base() {
  return ld::transformed(ld::gamma1_distrib{1.0, 1.0}, lb::scalar_bijector{lb::scalar_bijector_map::logit});
}

}  // namespace transformed_mass_test
