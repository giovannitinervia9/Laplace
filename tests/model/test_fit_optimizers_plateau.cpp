// A smooth without effect leaves the criterion flat in log lambda. An optimizer that reads no second derivative takes the
// plateau for its end; the exact one that is computed there has no factor, or a flat direction, and the fit ends as Newton's.
// BFGS and conjugate gradients can stall on the plateau: then the fit must say that it did not converge.
#include "optimizer_fit_common.hpp"

using namespace optimizer_fit_test;

TEST_CASE("fit, optimizers: a smooth without effect ends at the same boundary") {
  for (const int seed : {24, 42, 90}) {
    CAPTURE(seed);
    et::rng r(seed);
    numbers y, z, w;
    for (int i = 0; i < 150; ++i) {
      z.push_back(r.unif()), w.push_back(r.unif());
      y.push_back(std::sin(6.0 * z.back()) + r.norm());
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("z", std::move(z)), t.add_column("w", std::move(w));
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("z") + lm::smooth_term("w");
    const lm::fitted_model newton = lm::fit(m, t);
    CAPTURE(newton.certificate().reason);
    for (const lo::smooth_optimizer_choice& choice :
         {lo::smooth_optimizer_choice(lo::bfgs_settings{}), lo::smooth_optimizer_choice(lo::lbfgs_settings{}),
          lo::smooth_optimizer_choice(lo::conjugate_gradient_settings{.max_iterations = 100}), lo::smooth_optimizer_choice(lo::trust_region_settings{})}) {
      const std::string name(lo::optimizer_name(choice));
      const lm::fitted_model f = lm::fit(m, t, {.outer_optimizer = choice});
      CAPTURE(name);
      CAPTURE(f.certificate().reason);
      if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
        std::printf("seed %d %-20s state %d against %d, value %.3g, %s, %ld iterations\n", seed, name.c_str(),
                    static_cast<int>(f.certificate().state), static_cast<int>(newton.certificate().state),
                    f.criterion().value - newton.criterion().value, f.certificate().criterion_search->status.c_str(),
                    f.certificate().criterion_search->iterations);
      const bool can_stall = name == "bfgs" || name == "conjugate_gradient";
      if (can_stall && f.certificate().state == lm::certificate_state::not_converged) {
        CHECK(newton.certificate().state == lm::certificate_state::boundary);  // never where the minimum is inside
        // far out the criterion is rounding and can be lower than its minimum: the fit has the value of a nearer point
        CHECK(f.criterion().value >= newton.criterion().value - 2e-5);
        continue;
      }
      CHECK(f.certificate().state == newton.certificate().state);
      CHECK(f.certificate().boundary.size() == newton.certificate().boundary.size());
      // on the plateau the value is that of its limit within ten tolerances
      CHECK(std::fabs(f.criterion().value - newton.criterion().value) <= 2e-5);
    }
  }
}
