// fit() with a surface whose truth is a straight line in x and a curve in z. The matrix of x leaves the line free and that of z
// does not, so no direction of the block is free of both. With the quadratic form on the matrices the search followed the
// rounding of the first one to a logarithm of the weight of 27.95 and did not converge.
#include "fit_common.hpp"

using namespace fit_test;

TEST_CASE("fit: a surface that is flat in one direction only converges") {
  et::rng r(1707);
  numbers x, z, y;
  for (int i = 0; i < 400; ++i) {
    x.push_back(i == 0 ? 0.0 : i == 1 ? 1.0 : r.unif()), z.push_back(i == 0 ? 0.0 : i == 1 ? 1.0 : r.unif());
    y.push_back(1.0 + 0.8 * x.back() + std::sin(5.0 * z.back()) + 0.3 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", x), t.add_column("z", z);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 5}, {.dimension = 5}}});
  m.parameter("sigma") = lm::intercept_term();
  const auto f = lm::fit(m, t);
  const auto state = f.certificate().state;
  CHECK((state == lm::certificate_state::converged || state == lm::certificate_state::boundary));
  CHECK(f.criterion().value == doctest::Approx(98.6418).epsilon(1e-5));
  CHECK(f.hyper_table().numbers("free_estimate").at(0) < 20.0);
}
