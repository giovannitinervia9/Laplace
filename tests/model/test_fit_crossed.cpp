// fit() on two crossed groupings: against the engine run by hand, and in either order of the terms.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

lm::fitted_model fitted(const lm::data_table& t, lm::term_sum first, lm::term_sum second) {
  lm::model_description m;
  m.response("diameter", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + std::move(first) + std::move(second);
  return lm::fit(m, t, {.starts = {{"mu", "random(plate)", "sd[1]", 0.5}, {"mu", "random(sample)", "sd[1]", 0.8}}});
}

}  // namespace

TEST_CASE("fit: two crossed groupings give the numbers of the engine run by hand") {
  const int plates = 12, samples = 5, n = plates * samples * 2;
  et::rng r(17);
  numbers y, plate_effect, sample_effect;
  for (int k = 0; k < plates; ++k) plate_effect.push_back(0.8 * r.norm());
  for (int k = 0; k < samples; ++k) sample_effect.push_back(1.2 * r.norm());
  std::vector<int> plate, sample;
  for (int i = 0; i < n; ++i) {
    plate.push_back(i % plates), sample.push_back(i / plates % samples);
    y.push_back(3.0 + plate_effect[static_cast<std::size_t>(plate.back())] +
                sample_effect[static_cast<std::size_t>(sample.back())] + 0.5 * r.norm());
  }
  labels plate_names, sample_names;
  for (int k = 0; k < plates; ++k) plate_names.push_back("p" + std::to_string(k));
  for (int k = 0; k < samples; ++k) sample_names.push_back("s" + std::to_string(k));
  lm::data_table t;
  t.add_column("diameter", y);
  t.add_factor("plate", plate, plate_names);
  t.add_factor("sample", sample, sample_names);

  const numbers one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 2;
  s.group = plate, s.n_groups = plates, s.group_width = 1;
  s.crossed = {{sample, samples, 1}};
  s.design = {le::design_column(0, one, 0), le::design_group_effect(s, 0, one, 0), le::design_crossed_effect(s, 1, 0, one, 0),
              le::design_column(1, one, 1)};
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  const auto prior = [&](int first, int levels, int source) {
    return et::univariate_prior(laplace::distrib::gaussian1_distrib{}, first, levels, 1, {source}, {1.0});
  };
  const lm::fitted_model f = fitted(t, lm::random_term("plate"), lm::random_term("sample"));
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  hand_fit h(s, "gaussian1", {prior(2, plates, 0), prior(2 + plates, samples, 1)}, {std::log(0.5), std::log(0.8)}, {1});
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-13);
  const auto& hyper = f.hyper_table();
  const std::size_t of_plate = row_of(hyper, {{"term", "random(plate)"}}), of_sample = row_of(hyper, {{"term", "random(sample)"}});
  check_close("standard deviation of the plates", hyper.numbers("estimate")[of_plate], std::exp(h.u(0)), 1e-10);
  check_close("standard deviation of the samples", hyper.numbers("estimate")[of_sample], std::exp(h.u(1)), 1e-10);
  check_close("sigma", constant(f, "sigma"), std::exp(h.u(2)), 1e-10);
  for (int k = 0; k < plates; ++k)
    check_close("effect of a plate", coefficient(f, "mu", "plate[" + plate_names[static_cast<std::size_t>(k)] + "]"),
                h.x(static_cast<std::size_t>(2 + k)), 1e-10);

  const lm::fitted_model g = fitted(t, lm::random_term("sample"), lm::random_term("plate"));
  check_close("criterion in the other order", g.criterion().value, f.criterion().value, 1e-13);
  check_close("an effect in the other order", coefficient(g, "mu", "sample[s1]"), coefficient(f, "mu", "sample[s1]"), 1e-9);
}
