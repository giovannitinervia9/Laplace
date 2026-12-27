// A shared library that starts Kokkos and never finalizes it, as that of the C interface, and fits a law of a library.
#include "../../../src/process_end.hpp"

#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/law_plugin.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <exception>
#include <utility>
#include <vector>

#if defined(_WIN32)
extern "C" __declspec(dllexport)
#else
extern "C"
#endif
int fit_with_loaded_law(const char* file, int threads) {
  namespace lm = laplace::model;
  try {
    Kokkos::InitializationSettings settings;
    settings.set_num_threads(threads).set_disable_warnings(true);
    Kokkos::initialize(settings);
    laplace::detail_process_end::keep_kokkos_instances();
    lm::load_law_plugin(file);

    constexpr int n = 200;
    std::vector<double> x(n), y(n);
    for (int i = 0; i < n; ++i) {
      x[i] = (i % 20) / 20.0;
      y[i] = std::exp(0.3 + 0.5 * x[i]) * (0.25 + (i * 7 % 16) / 8.0);
    }
    lm::data_table data;
    data.add_column("y", std::move(y));
    data.add_column("x", std::move(x));

    lm::model_description m;
    m.response("y", lm::named_distrib("exponential"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, data);
    if (f.certificate().state == lm::certificate_state::converged) return 0;
    std::puts(f.certificate().reason.c_str());
    return 1;
  } catch (const std::exception& e) {
    std::puts(e.what());
    return 2;
  }
}
