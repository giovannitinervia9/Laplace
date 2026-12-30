// User-written law compiled into a shared library to test out-of-process law checks.
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/make_catalogue_entry.hpp>
#include <laplace/model/register_law.hpp>

#include <cstdlib>

struct waiting_time : laplace::distrib::gamma1_distrib {
  waiting_time start_value(const laplace::distrib::distrib_sample_summary& s) const {
    return {laplace::distrib::gamma1_distrib::start_value(s)};
  }
#if defined(LAPLACE_TEST_ENDS)
  LAPLACE_HD laplace::distrib::sym_tensor<2, 3> logpdf_d3(double y) const {
    KOKKOS_IF_ON_HOST(((void)y; std::_Exit(3);))
    KOKKOS_IF_ON_DEVICE((return laplace::distrib::gamma1_distrib::logpdf_d3(y);))
  }
#elif defined(LAPLACE_TEST_ENDLESS)
  LAPLACE_HD laplace::distrib::sym_tensor<2, 3> logpdf_d3(double y) const {
    volatile int spin = 1;
    while (spin) {}
    return laplace::distrib::gamma1_distrib::logpdf_d3(y);
  }
#elif defined(LAPLACE_TEST_WRONG)
  LAPLACE_HD laplace::distrib::sym_tensor<2, 3> logpdf_d3(double y) const {
    laplace::distrib::sym_tensor<2, 3> t = laplace::distrib::gamma1_distrib::logpdf_d3(y);
    t[0] *= -1.0;
    return t;
  }
#endif
};

namespace {
namespace lm = laplace::model;
[[maybe_unused]] const bool entry =
    (lm::distrib_catalogue().add(
         lm::make_catalogue_entry<waiting_time>("waiting_time", {{"mu", "mean"}, {"phi", "dispersion"}})),
     true);
}  // namespace

LAPLACE_REGISTER_LAW("waiting_time", waiting_time, laplace::engine::distrib_list)
