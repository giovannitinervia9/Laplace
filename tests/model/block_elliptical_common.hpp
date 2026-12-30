// The penalties of the elliptical laws over every matrix structure, against the types built by hand. One unit per
// law includes this header and calls check_structures().
#pragma once

#include "block_common.hpp"

#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/matrix_log_corr.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/toeplitz.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

#include <utility>

namespace block_test {

namespace lpd = laplace::pdmat;

// The table of an elliptical law over a structure. A law with kinks needs a value for every hyperparameter: the names
// are those of the smooth law over the same structure.
inline lm::block_law_table table_of(const std::string& law, const std::string& smooth, const lm::structure_description& s,
                                    int d) {
  lm::distrib_description described = lm::named_distrib(smooth);
  described.structure = s;
  if (law != smooth) {
    const lm::block_law_table names = describe(described, d);
    described.name = law;
    for (const lm::block_hyperparameter& h : names.hyperparameters) described.hold(h.name, 0.5);
    described.hold(law.starts_with("mvstudent") ? "nu" : "beta", 0.8);
  }
  return describe(described, d);
}

// Every structure of laplace/pdmat/ at `d` coordinates, d at least 3; Law is the law over a structure. Scales over an
// inverse are for the laws whose matrix is a precision.
template <template <class> class Law, bool Precision = false>
void check_structures(const std::string& law, const std::string& smooth, int d) {
  const auto one = [&]<class S>(const char* what, const lm::structure_description& s, const S& matrix) {
    check_against_type(law + " " + what, table_of(law, smooth, s, d), lpen::distrib_penalty<Law<S>>(Law<S>(matrix)));
  };
  one("diagonal", lm::diagonal_structure(), lpd::diagonal_pdmat(d));
  one("scaled identity", lm::scaled_identity_structure(), lpd::scaled_identity_pdmat(d));
  one("unstructured", lm::unstructured_structure(), lpd::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>(d));
  one("matrix log", lm::matrix_log_structure(), lpd::unstructured_pdmat<laplace::bijector::matrix_log_bijector>(d));
  one("factor", lm::factor_structure(2), lpd::factor_analytic_pdmat(d, 2));

  const auto correlation = [&]<class R>(const std::string& what, const lm::structure_description& s, const R& r) {
    one(what.c_str(), s, r);
    one((what + ", scaled").c_str(), lm::scaled_structure(s), lpd::unit_diagonal_scaled_pdmat<R>(r));
    one((what + ", common scale").c_str(), lm::common_scale_structure(s), lpd::unit_diagonal_scaled_pdmat<R>(r, true));
    one((what + ", inverse").c_str(), lm::correlation_inverse_structure(s), lpd::unit_diagonal_inverse_pdmat<R>(r));
    if constexpr (Precision) {
      using inverse = lpd::unit_diagonal_inverse_pdmat<R>;
      const auto over = lm::correlation_inverse_structure(s);
      one((what + ", inverse, scaled").c_str(), lm::scaled_structure(over), lpd::unit_diagonal_scaled_pdmat<inverse>(inverse(r)));
      one((what + ", inverse, common scale").c_str(), lm::common_scale_structure(over),
          lpd::unit_diagonal_scaled_pdmat<inverse>(inverse(r), true));
    }
  };
  correlation("ar1", lm::ar1_correlation(), lpd::ar1_pdmat(d));
  correlation("compound symmetry", lm::compound_symmetry_correlation(), lpd::compound_symmetry_pdmat(d));
  correlation("toeplitz", lm::toeplitz_correlation(), lpd::toeplitz_pdmat(d));
  correlation("partial correlations", lm::unstructured_correlation(), lpd::unstructured_corr_pdmat(d));
  correlation("matrix log correlation", lm::matrix_log_correlation(), lpd::matrix_log_corr_pdmat(d));
  correlation("graph", lm::graph_correlation({{1, 2}, {2, 3}}),
              lpd::graph_pdmat(d, std::vector<std::pair<int, int>>{{1, 0}, {2, 1}}));
}

}  // namespace block_test
