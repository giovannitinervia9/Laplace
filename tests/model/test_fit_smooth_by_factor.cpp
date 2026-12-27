// fit() with a curve for each level of a factor: against the direct minimization of tools/reference/
// model_smooth_by_factor.py, and the same fit when the explanatory variable is mirrored.
#include "fit_common.hpp"

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

struct by_factor_reference {
  numbers x, y;
  std::vector<int> level;  // from zero
  std::vector<numbers> fits;  // without and with the effect of the level, in the order of the script

  by_factor_reference() {
    std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_smooth_by_factor.csv");
    REQUIRE(in.good());
    for (std::string line; std::getline(in, line);) {
      std::istringstream cells(line);
      std::string kind, cell;
      std::getline(cells, kind, ',');
      numbers v;
      while (std::getline(cells, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
      if (kind == "fit") {
        fits.push_back(v);
        continue;
      }
      const auto n = static_cast<std::ptrdiff_t>(v.at(0));
      REQUIRE(static_cast<std::ptrdiff_t>(v.size()) == 1 + 3 * n);
      x.assign(v.begin() + 1, v.begin() + 1 + n);
      for (std::ptrdiff_t i = 0; i < n; ++i) level.push_back(static_cast<int>(v[static_cast<std::size_t>(1 + n + i)]) - 1);
      y.assign(v.begin() + 1 + 2 * n, v.end());
    }
    REQUIRE(fits.size() == 2);
  }

  lm::data_table table(bool mirrored = false) const {
    numbers at = x, w;
    for (std::size_t i = 0; i < at.size(); ++i) {
      if (mirrored) at[i] = 1.0 - at[i];
      w.push_back(static_cast<double>((i * 7) % 10) / 9.0);  // a second direction for a surface
    }
    lm::data_table t;
    t.add_column("y", y);
    t.add_column("x", std::move(at));
    t.add_column("w", std::move(w));
    t.add_factor("g", level, labels{"a", "b"});
    return t;
  }
};

lm::model_description with_mean(lm::term_sum mean) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mean);
  return m;
}

lm::fitted_model converged(const lm::model_description& m, const lm::data_table& t) {
  lm::fitted_model f = lm::fit(m, t, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-12});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  return f;
}

}  // namespace

TEST_CASE("fit: a smooth by a factor against the direct minimization, with and without the effect of the factor") {
  const by_factor_reference d;
  for (const numbers& r : d.fits) {
    const bool effect = r.at(0) == 1.0;
    CAPTURE(effect);
    lm::term_sum mean{lm::intercept_term()};
    if (effect) mean = mean + lm::linear_term("g");
    const lm::term_sum curve{lm::smooth_term("x", {.dimension = 7, .by = "g"})};
    const lm::fitted_model f = converged(with_mean(mean + curve), d.table());
    check_close("by factor: criterion", f.criterion().value, r[1], 1e-12);
    const numbers& estimate = f.coefficient_table().numbers("estimate");
    check_close("by factor: constant", estimate[0], r[2], 1e-8);
    if (effect) check_close("by factor: effect", estimate[1], r[3], 1e-8);
    check_close("by factor: log lambda of a", f.hyper_table().numbers("free_estimate")[0], r[4], 1e-6);
    check_close("by factor: log lambda of b", f.hyper_table().numbers("free_estimate")[1], r[5], 1e-6);

    const auto points = static_cast<std::size_t>(r[7]);
    for (int l = 0; l < 2; ++l) {
      lm::data_table grid;
      grid.add_column("x", numbers(r.begin() + 8, r.begin() + 8 + static_cast<std::ptrdiff_t>(points)));
      grid.add_factor("g", std::vector<int>(points, l), labels{"a", "b"});
      const lm::result_table values = f.term_table("mu", "smooth(x, by = g)", grid);
      for (std::size_t i = 0; i < points; ++i)
        check_close("by factor: curve", values.numbers("estimate")[i], r[8 + (1 + static_cast<std::size_t>(l)) * points + i],
                    1e-7);
    }
    // the curve of each level has mean zero over all the rows, those of the other level too
    for (int l = 0; l < 2; ++l) {
      lm::data_table grid;
      grid.add_column("x", d.x);
      grid.add_factor("g", std::vector<int>(d.x.size(), l), labels{"a", "b"});
      double sum = 0.0;
      const lm::result_table curve = f.term_table("mu", "smooth(x, by = g)", grid);
      for (const double v : curve.numbers("estimate")) sum += v;
      check_close("by factor: mean of a curve", sum / static_cast<double>(d.x.size()), 0.0, 1e-13);
    }
  }
}

TEST_CASE("fit: a smooth gives the same fit when its column is mirrored") {
  const by_factor_reference d;
  const lm::data_table t = d.table(), mirrored = d.table(true);
  const lm::term_sum one{lm::intercept_term()}, effect{lm::linear_term("g")};
  const auto check = [&](const std::string& what, const lm::term_sum& mean) {
    CAPTURE(what);
    const lm::fitted_model a = converged(with_mean(mean), t), b = converged(with_mean(mean), mirrored);
    check_close("mirrored: " + what, a.criterion().value, b.criterion().value, 1e-12);
  };
  const lm::smooth_options by_g{.dimension = 7, .by = "g"};
  check("spline", one + lm::smooth_term("x", {.dimension = 7}));
  check("spline by a factor", one + lm::smooth_term("x", by_g));
  check("spline by a factor, with its effect", one + effect + lm::smooth_term("x", by_g));
  check("spline by a factor, the constant on the criterion",
        lm::term_sum{lm::intercept_term().role(lm::on_criterion)} + lm::smooth_term("x", by_g));
  check("differences by a factor",
        one + lm::smooth_term("x", {.dimension = 7, .penalty = lm::difference_penalty(2), .by = "g", .common_to_levels = true}));
  check("periodic spline by a factor",
        one + lm::smooth_term("x", {.basis = lm::smooth_basis::cyclic, .dimension = 7, .period = 1.0, .origin = 0.0, .by = "g"}));
  // a penalty that weighs the constant of the curve too
  check("spline, waves without a penalty", one + lm::smooth_term("x", {.dimension = 8, .penalty = lm::oscillator_penalty(1.0)}));
}

TEST_CASE("fit: a surface by a factor gives the same fit when a column is mirrored" * doctest::test_suite("slow")) {
  const by_factor_reference d;
  const auto m = with_mean(lm::intercept_term() + lm::tensor_smooth_term({"x", "w"}, {.margins = {{.dimension = 4}, {.dimension = 4}},
                                                                                       .common_to_margins = true,
                                                                                       .by = "g",
                                                                                       .common_to_levels = true}));
  check_close("mirrored: surface by a factor", converged(m, d.table()).criterion().value,
              converged(m, d.table(true)).criterion().value, 1e-12);
}
