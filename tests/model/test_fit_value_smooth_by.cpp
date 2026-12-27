// fit() with a curve of a value that a number multiplies, against the same product written as a formula.
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;

namespace {

struct product_data {
  numbers dose, z;
  lm::data_table table;
  product_data() {
    et::rng r(29);
    numbers y;
    for (int i = 0; i < 250; ++i) {
      dose.push_back(r.unif()), z.push_back(r.unif() - 0.3);
      const double eta = 1.0 + 2.0 * dose.back();
      y.push_back(eta + std::exp(-1.0 + z.back() * std::sin(2.5 * eta)) * r.norm());
    }
    table.add_column("y", std::move(y));
    table.add_column("dose", dose);
    table.add_column("z", z);
  }
};

const lm::smooth_of_term_options plain{.dimension = 7, .range = lm::value_range{0.0, 4.0}};
lm::smooth_of_term_options by_z() {
  auto o = plain;
  o.by = "z";
  return o;
}

template <class Terms>
lm::model_description scale_model(Terms&& scale) {
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("dose"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = scale(eta);
  return m;
}

}  // namespace

TEST_CASE("fit: a curve of a value multiplied by a number is the formula of the product") {
  const product_data d;
  const auto m = scale_model([](const auto& eta) { return lm::intercept_term() + lm::smooth_of_term(eta, by_z()); });
  const auto low = lm::lower_plain_model(m, d.table, lm::validate(m, d.table));
  CHECK(low.held.empty());  // the constant of the curve multiplies z, which nothing else does
  const lm::fitted_model f = lm::fit(m, d.table);
  const lm::fitted_model g = lm::fit(scale_model([](const auto& eta) {
    return lm::intercept_term() + lm::formula_term("b * z", {{.name = "b", .equation = lm::smooth_of_term(eta, plain), .start = 0.0}});
  }), d.table);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state != lm::certificate_state::not_converged);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-11);
  check_close("log lambda", f.hyper_table().numbers("free_estimate")[0], g.hyper_table().numbers("free_estimate")[0], 1e-6);

  // the table of the curve reads its argument and the number
  lm::data_table grid;
  grid.add_column("argument", numbers{2.0, 2.0, 3.0});
  grid.add_column("z", numbers{1.0, 2.0, 0.0});
  const auto t = f.term_table("sigma", low.smooths.at(0).term, grid);
  check_close("twice the number", t.numbers("estimate")[1], 2.0 * t.numbers("estimate")[0], 1e-14);
  check_close("twice the error", t.numbers("standard_error")[1], 2.0 * t.numbers("standard_error")[0], 1e-12);
  CHECK(t.numbers("estimate")[2] == 0.0);
}

TEST_CASE("lowering: a curve multiplied by a number gives up the column that a linear term has") {
  const product_data d;
  const auto held = [&](const lm::model_description& m) {
    return lm::lower_plain_model(m, d.table, lm::validate(m, d.table)).held.size();
  };
  CHECK(held(scale_model([](const auto& eta) { return lm::linear_term("z") + lm::smooth_of_term(eta, by_z()); })) == 1);
  CHECK(held(scale_model([](const auto& eta) { return lm::smooth_term("dose", {.by = "z"}) + lm::smooth_of_term(eta, by_z()); })) == 1);
  // the constant stays with the curve that no number multiplies
  CHECK(held(scale_model([](const auto& eta) { return lm::smooth_of_term(eta, by_z()) + lm::smooth_of_term(eta, plain); })) == 0);
}
