// hidden_chain_distrib_list: the outer pass of order 4 of a chain (regime, vector route, 3 linear predictors) gives the same
// bytes as that of a recursive_distrib_list.
#include "hidden_chain_list_common.hpp"

namespace {
using namespace hidden_chain_test;

template <class D>
std::vector<double> outer_pass(const le::row_model& m, const D& law) {
  const int N = m.n_coordinates();
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(N, w1, w2);
  outer4_test::make_v_vectors(N, v1, v2);
  const auto W = outer4_test::pack_information(m, outer4_test::dense_outer_w(w1, w2));
  const auto V = outer4_test::pack_directions(N, {v1, v2});
  const device_vector acc("acc", le::outer_pass_layout{N, 2, m.view.information_size}.size(4));
  lr::vector_outer_recursive_at<D, 3>(m, law, coordinates(N), W, V, 2, acc);
  return host(acc);
}
}  // namespace

TEST_CASE("engine hidden chain list: the outer pass of regime gives the bytes of a recursive_distrib_list") {
  const le::row_model m = le::build_row_model(regime_k_test::regime2_vector_spec(), poisson_mixture::n_params);
  REQUIRE(m.view.R == 3);
  check_same("regime, outer order 4", outer_pass(m, poisson_mixture{}), outer_pass(m, poisson_chain{}));
}
