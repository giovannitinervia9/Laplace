// The scores of the groups of a model with a latent class per group, without and with unit weights, at two points.
#include "latent_class_common.hpp"
#include "unit_scores_common.hpp"

namespace {
using namespace unit_values_test;
using namespace unit_scores_test;
using latent_class_test::p2_mixture;

constexpr double difference_bound = 3e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: a latent class per group") {
  const auto base = latent_class_test::latent_reference_spec("p2");
  auto weighted = base;
  weighted.weight.resize(weighted.y.size());
  for (std::size_t i = 0; i < weighted.y.size(); ++i) weighted.weight[i] = 0.5 + 0.1 * static_cast<double>(i % 7);

  for (const bool with_weights : {false, true}) {
    const auto& s = with_weights ? weighted : base;
    const le::row_model m = le::build_row_model(s, 3);
    for (const bool close : {false, true}) {
      const std::vector<double> x =
          padded(close ? std::vector{1.2, 0.35, 1.25, 0.35, 0.3} : std::vector{0.4, 0.3, 2.2, 0.4, 0.0}, m);
      const std::string tag = std::string(with_weights ? "weighted" : "unweighted") + (close ? " close" : " apart");
      const auto r = check_scores<latent_class_test::latent_list<p2_mixture>>(tag, m, x, difference_bound, sum_bound);
      CHECK(r.by_group);
      CHECK(r.n_rows == s.n_groups);
      for (int g = 0; g < s.n_groups; ++g) CHECK(r.group[static_cast<std::size_t>(g)] == g);
    }
  }
}
