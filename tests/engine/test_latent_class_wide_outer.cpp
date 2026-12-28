// Outer passes of orders 3 and 4 (tau, T0, T1, q) and inner passes of p2, p3, g2, g3 and k5 against mpmath
// (tools/reference/engine_latent_class_outer.py).
#include "latent_class_wide.hpp"

namespace {
using namespace latent_class_test;
}

TEST_CASE("latent class wide: outer passes against mpmath (p2, p3, g2)") {
  {
    const le::row_model m = le::build_row_model(latent_reference_spec("p2"), p2_mixture::n_params);
    check_reference<p2_mixture>(m, "p2", "ordinary");
  }
  {
    const le::row_model m = le::build_row_model(latent_reference_spec("p3"), p3_mixture::n_params);
    check_reference<p3_mixture>(m, "p3", "ordinary");
  }
  {
    const le::row_model m = le::build_row_model(latent_reference_spec("g2"), g2_mixture::n_params);
    check_reference<g2_mixture>(m, "g2", "ordinary");
  }
}

TEST_CASE("latent class wide: outer passes against mpmath (g3)") {
  const le::row_model m = le::build_row_model(wide_spec("g3"), g3_mixture::n_params);
  for (const std::string& pt : {"ordinary", "close", "rare"}) check_reference<g3_mixture>(m, "g3", pt);
}

TEST_CASE("latent class wide: outer passes against mpmath (k5)") {
  const le::row_model m = le::build_row_model(wide_spec("k5"), k5_mixture::n_params);
  for (const std::string& pt : {"ordinary", "close", "rare"}) check_reference<k5_mixture>(m, "k5", pt);
}
