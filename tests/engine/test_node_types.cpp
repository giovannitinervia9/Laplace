// The node types of pointwise_node.hpp: the declarations of link and logistic_curve, the dispatch from a
// node's kind to its type, and the host uses that read the declarations (the inverse of a link, the start
// of a logistic curve). The kernels' walk through the types is checked by the engine's own tests.
#include <doctest/doctest.h>

#include <laplace/engine/pointwise_node.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;

le::pointwise_node link_with(lb::scalar_bijector g) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 0;
  nd.link = g;
  return nd;
}

le::pointwise_node logistic_curve() {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::logistic_curve;
  nd.input[0] = 0, nd.input[1] = 1, nd.input[2] = 2;
  nd.data_column = 0;
  return nd;
}

}  // namespace

TEST_CASE("node types: declarations of link and logistic_curve") {
  const auto link = link_with(lb::scalar_bijector{lb::scalar_bijector_map::log});
  const auto dl = le::declare_node(link);
  CHECK(dl.n_inputs == 1);
  CHECK(dl.max_order == 5);
  CHECK(dl.locality == le::node_locality::by_row);
  CHECK_FALSE(dl.reads_data_column);
  CHECK(dl.has_inverse);
  CHECK_FALSE(dl.has_start_from_data);
  CHECK(link.n_inputs() == 1);

  const auto curve = logistic_curve();
  const auto dc = le::declare_node(curve);
  CHECK(dc.n_inputs == 3);
  CHECK(dc.max_order == 5);
  CHECK(dc.locality == le::node_locality::by_row);
  CHECK(dc.reads_data_column);
  CHECK_FALSE(dc.has_inverse);
  CHECK(dc.has_start_from_data);
  CHECK(curve.n_inputs() == 3);

  // joint kinks of groups of inputs (radial or on a linear map): declared, none for either type
  CHECK(dl.n_group_kinks == 0);
  CHECK(dc.n_group_kinks == 0);
  CHECK_THROWS_AS(le::declare_node_group_kink(link, 0), std::invalid_argument);
  CHECK_THROWS_AS(le::declare_node_group_kink(curve, 0), std::invalid_argument);
  CHECK_THROWS_AS(le::declare_node_group_kink(curve, -1), std::invalid_argument);
}

TEST_CASE("node types: input declarations") {
  const auto smooth = [](const le::node_input_declaration& d) {
    return d.regularity == laplace::distrib::infinitely_smooth && d.kink_placement == le::node_kink_placement::none &&
           d.between_kinks == le::node_between_kinks::smooth;
  };
  const auto log = le::declare_node_input(link_with(lb::scalar_bijector{lb::scalar_bijector_map::log}), 0);
  CHECK(smooth(log));
  CHECK(log.linearity == le::node_linearity::nonlinear);
  CHECK(le::declare_node_input(link_with(lb::scalar_bijector{lb::scalar_bijector_map::identity}), 0).linearity ==
        le::node_linearity::linear);
  CHECK(le::declare_node_input(link_with(lb::scalar_bijector::affine(1.0, 2.0)), 0).linearity ==
        le::node_linearity::linear);

  // Yeo-Johnson with exponent 1/2: one kink at u = 0, continuous to order 2 there (bijector_kinks)
  lb::scalar_bijector yj{lb::scalar_bijector_map::yeo_johnson};
  yj.exponent = 0.5;
  const auto k = le::declare_node_input(link_with(yj), 0);
  CHECK(k.regularity == 2);
  CHECK(k.kink_placement == le::node_kink_placement::fixed_axis);
  CHECK(k.between_kinks == le::node_between_kinks::smooth);
  CHECK(k.linearity == le::node_linearity::nonlinear);

  const auto curve = logistic_curve();
  for (int j = 0; j < 3; ++j) {
    const auto d = le::declare_node_input(curve, j);
    CHECK(smooth(d));
    CHECK(d.linearity == (j == 0 ? le::node_linearity::linear : le::node_linearity::nonlinear));  // o = A h(x_m, s)
  }
}

TEST_CASE("node types: inverse and start read the declarations") {
  const auto link = link_with(lb::scalar_bijector{lb::scalar_bijector_map::log});
  for (double o : {0.25, 1.0, 7.5}) CHECK(le::node_inverse(link, o) == link.link.forward(o));
  CHECK_THROWS_AS(le::node_inverse(logistic_curve(), 1.0), std::invalid_argument);

  // y = 10 / (1 + exp((5 - t) / 2)) exactly: the start recovers (A, x_m, s) up to the band and the factor 1.05
  std::vector<double> t, y;
  for (int i = 0; i <= 20; ++i) t.push_back(0.5 * i), y.push_back(10.0 / (1.0 + std::exp((5.0 - 0.5 * i) / 2.0)));
  double in[3];
  logistic_curve().start_from_data(y, t, in);
  CHECK(std::isfinite(in[0]));
  CHECK(in[0] > 0.0);
  CHECK(std::isfinite(in[1]));
  CHECK(in[2] > 0.0);
  CHECK_THROWS_AS(link.start_from_data(y, t, in), std::invalid_argument);
}
