// Limits and unit-order invariance of wide latent-class models: refusal above row_node_capacity nodes, and
// order-3 and order-4 outer passes under a permutation of the units of g3.
#include "latent_class_wide.hpp"

#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using namespace latent_class_test;
}

TEST_CASE("latent class limits: more than 8 nodes is refused") {
  auto s = latent_reference_spec("p2");  // already has 2 log-link nodes
  for (int j = 0; j < 7; ++j) s.nodes.push_back(engine_test::link_node(0));  // 9 nodes in all
  bool threw = false;
  std::string msg;
  try {
    (void)le::build_row_model(s, p2_mixture::n_params);
  } catch (const std::invalid_argument& e) {
    threw = true;
    msg = e.what();
  }
  CHECK(threw);
  CHECK(msg.find("nodes") != std::string::npos);
}

TEST_CASE("latent class limits: unit order does not change outer passes (g3)") {
  const latent_data d = read_data("g3");
  const int n = static_cast<int>(d.y.size());
  std::vector<int> perm(static_cast<std::size_t>(n));
  std::iota(perm.begin(), perm.end(), 0);
  std::reverse(perm.begin(), perm.end());
  latent_data e;
  for (int i : perm) e.group.push_back(d.group[i]), e.x.push_back(d.x[i]), e.y.push_back(d.y[i]);
  const le::row_model a = le::build_row_model(wide_spec("g3", d), g3_mixture::n_params);
  const le::row_model b = le::build_row_model(wide_spec("g3", e), g3_mixture::n_params);

  const outer_reference r = read_outer_reference("g3", "ordinary");
  const int N = a.n_coordinates();
  std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
  for (int row = 0; row < N; ++row)
    for (int col = 0; col < N; ++col)
      Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];
  const std::vector<std::vector<double>> dirs = {r.v0, r.v1};

  const std::vector<double> ta = outer4_test::run_outer_tau<latent_list<g3_mixture>>(a, r.x, Hi);
  const std::vector<double> tb = outer4_test::run_outer_tau<latent_list<g3_mixture>>(b, r.x, Hi);
  CHECK(object_error(tb, ta) <= 1e-13);

  const std::vector<double> oa = outer4_test::run_outer_order4<latent_list<g3_mixture>>(a, r.x, Hi, dirs);
  const std::vector<double> ob = outer4_test::run_outer_order4<latent_list<g3_mixture>>(b, r.x, Hi, dirs);
  const le::outer_pass_layout lo{N, 2, a.view.information_size};
  const std::vector<double> qa = {oa[static_cast<std::size_t>(lo.fourth_pair(0))],
                                  oa[static_cast<std::size_t>(lo.fourth_pair(1))],
                                  oa[static_cast<std::size_t>(lo.fourth_pair(2))]};
  const std::vector<double> qb = {ob[static_cast<std::size_t>(lo.fourth_pair(0))],
                                  ob[static_cast<std::size_t>(lo.fourth_pair(1))],
                                  ob[static_cast<std::size_t>(lo.fourth_pair(2))]};
  CHECK(object_error(qb, qa) <= 1e-13);
}
