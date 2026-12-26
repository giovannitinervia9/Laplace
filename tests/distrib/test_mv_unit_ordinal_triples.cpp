// Fourth and fifth directional derivatives along weighted triples of directions
// for ordinal_distrib (mv_unit_triples_rule), against mpmath references
// (mv_unit_ordinal_triples.csv) and outside-domain checks.
#include "mv_unit_triples_common.hpp"

#include <laplace/distrib/detail/ordinal_unit.hpp>

#include <limits>
#include <string>
#include <vector>

namespace ordinal_triples_test {

namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
using bmap = lb::scalar_bijector_map;
using comp_t = ld::ordinal_comparison;

constexpr const char* comp_names[3] = {"cumulative", "adjacent", "sequential"};
constexpr comp_t comp_vals[3] = {comp_t::cumulative, comp_t::adjacent, comp_t::sequential};
constexpr const char* link_names[5] = {"logit", "probit", "cauchit", "cloglog", "loglog"};
constexpr bmap link_vals[5] = {bmap::logit, bmap::probit, bmap::cauchit, bmap::cloglog, bmap::loglog};

// Bounds in units of 2^-52 by comparison (0..2), about 1.5 times the largest error measured with gcc. The two largest
// errors at order 5 are those of units with a cubic link, where the summed terms are 99 and 202 times the result.
constexpr double bound_d4[3] = {16.0, 25.0, 32.0};
constexpr double bound_d5[3] = {36.0, 110.0, 750.0};

}  // namespace ordinal_triples_test

TEST_CASE("mv_unit_triples ordinal: against mpmath") {
  using namespace ordinal_triples_test;
  for (int ci = 0; ci < 3; ++ci) {
    for (int li = 0; li < 5; ++li) {
      for (int rv = 0; rv < 2; ++rv) {
        const bool rev = rv != 0;
        const std::string form =
            std::string(comp_names[ci]) + ":" + std::string(link_names[li]) + ":" + (rev ? "1" : "0");
        const comp_t comp = comp_vals[ci];
        const bmap link = link_vals[li];
        mv_unit_triples_test::run_triples_check<ld::ordinal_distrib>(
            "ordinal", form.c_str(), form.c_str(), bound_d4[ci], bound_d5[ci],
            [comp, link, rev](int c, int) { return ld::ordinal_distrib(c, comp, link, rev, 0.0); },
            "/mv_unit_ordinal_triples.csv");
      }
    }
  }
}

TEST_CASE("mv_unit_triples ordinal: outside domain") {
  using namespace ordinal_triples_test;
  constexpr int K = 4;
  constexpr int P = K - 1;
  constexpr int A = 2;
  const ld::ordinal_distrib law(K, comp_t::cumulative, bmap::logit, false, 0.0);

  const double qnan = std::numeric_limits<double>::quiet_NaN();
  std::vector<mv_unit_triples_test::Case> cases(2);
  for (int i = 0; i < 2; ++i) {
    cases[i].d = K;
    cases[i].P = P;
    cases[i].size = 1;
    cases[i].y = {0.0, 0.0, 1.0, 0.0};
    cases[i].link = (i == 0) ? std::vector<int>{0, 0, 0} : std::vector<int>{2, 0, 0};
    cases[i].all_identity = (i == 0);
    cases[i].c = {1.0, -0.5};
    cases[i].U = {0.3, -0.2, 0.4, 0.1, 0.5, -0.3};
    cases[i].V = {-0.2, 0.6, 0.1, 0.4, -0.1, 0.2};
    cases[i].W = {0.5, 0.2, -0.4, -0.3, 0.2, 0.7};
    cases[i].xi = {0.5, -0.3, 0.7, -0.4, 0.6, 0.2};
  }
  cases[0].eta = {0.8, 0.2, 1.5};
  cases[1].eta = {0.1, qnan, 1.5};

  std::vector<std::vector<double>> d4_out, d5_out;
  bool g4 = false, g5 = false;
  mv_unit_triples_test::evaluate_triples<ld::ordinal_distrib>(law, cases, false, 4, A, 0, d4_out, g4);
  mv_unit_triples_test::evaluate_triples<ld::ordinal_distrib>(law, cases, false, 5, A, 0, d5_out, g5);
  CHECK(g4);
  CHECK(g5);

  for (int i = 0; i < 2; ++i) {
    for (double v : d4_out[i]) CHECK(v == 0.0);
    for (double v : d5_out[i]) CHECK(v == 0.0);
  }
}
