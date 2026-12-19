// Bodies of the scaled score tests (test_recursion_score.cpp) for the gamma score model: this unit compiles the
// kernels of one distrib only.

#include "recursion_score_common.hpp"

namespace score_test {

void run_score_case_gamma(score_case k, const score_reference_map* ref) {
  using L = only_distrib<ld::gamma1_distrib>;
  const std::string m("gamma");
  switch (k) {
    case score_case::mpmath:
      mpmath_model<L>(m, *ref);
      break;
    case score_case::d0:
      d0_model<L>(m);
      break;
    case score_case::gradient:
      gradient_model<L>(m);
      break;
    case score_case::observed:
      observed_model<L>(m);
      break;
    case score_case::expected:
      expected_model<L>(m);
      break;
    case score_case::fit:
      fit_model<L>(m);
      break;
    case score_case::scratch:
      scratch_model<L>(m);
      break;
  }
}

}  // namespace score_test
