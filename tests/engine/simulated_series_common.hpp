// Shared check for row_model_simulated_responses(): the responses drawn for a specification are given to a new model
// as data, where the filter must recover the law from which each response was drawn.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/unit_values.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace simulated_series_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

// The responses drawn for the spec s at x are given to a new model as data. At each row the filter then finds the law
// from which the response was drawn: a draw of it with the uniform numbers of the row must be the response.
template <class List, class D>
std::vector<double> check_draws(const std::string& name, le::row_model_spec s, int n_params,
                                const std::vector<double>& x, std::uint64_t seed, std::uint64_t first, double bound) {
  const le::row_model m = le::build_row_model(s, n_params);
  const std::vector<double> y = le::row_model_simulated_responses<List>(m, x, seed, first);
  REQUIRE(y.size() == s.y.size());
  s.y = y;
  const le::row_model m2 = le::build_row_model(s, n_params);
  const le::unit_law_values v = le::row_model_unit_law_values<List>(m2, x);
  REQUIRE(v.n_units == static_cast<int>(y.size()));
  REQUIRE(v.n_params == n_params);
  REQUIRE(v.parameters.size() == static_cast<std::size_t>(v.n_units) * static_cast<std::size_t>(v.n_params));
  const auto& silent = s.reduction.recursion.no_response;
  const D instance = le::detail_rows::model_instance<D>(m2);
  double worst = 0.0;
  for (int i = 0; i < v.n_units; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (!silent.empty() && silent[ui] != 0) {
      CHECK(std::isnan(y[ui]));
    } else {
      CHECK(std::isfinite(y[ui]));
      const D d = ld::distrib_at_unit(instance, v.parameters.data() + ui * static_cast<std::size_t>(v.n_params), nullptr);
      ld::counter_uniform_source source{seed, first + static_cast<std::uint64_t>(i)};
      const double again = le::detail_unit_values::draw_of_law(d, source);
      const double err = std::abs(again - y[ui]) / std::max(1.0, std::abs(y[ui]));
      worst = std::isnan(err) ? std::numeric_limits<double>::infinity() : std::max(worst, err);
    }
  }
  MESSAGE(name, ": ", worst);
  CHECK(worst <= bound);
  return y;
}

}  // namespace simulated_series_test
