#pragma once

// The execution space of a pass over the rows (laplace::engine). With several threads the start and the end of a parallel
// region, and the copies per thread of a ScatterView, cost more than the rows of a small model: the pass of such a model
// runs on an instance of the space with one thread. Its sums are then those of one thread whatever the number of threads.
// The choice reads the model only, never a clock, so a fit always takes the same route.

#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <limits>
#include <type_traits>

#if defined(KOKKOS_ENABLE_OPENMP) && defined(KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_OPENMP)
#define LAPLACE_ONE_THREAD_ROWS 1
#include <omp.h>
#else
#define LAPLACE_ONE_THREAD_ROWS 0
#endif

namespace laplace::distrib {
struct bernoulli_distrib;
struct beta_distrib;
struct betabinom_distrib;
struct binomial_distrib;
struct cauchy_distrib;
struct chisq_distrib;
struct exponential_distrib;
struct gamma1_distrib;
struct gaussian1_distrib;
struct gaussian2_distrib;
struct gaussian3_distrib;
struct geometric_distrib;
struct gumbel_distrib;
struct invgauss_distrib;
struct laplace1_distrib;
struct laplace2_distrib;
struct logistic_distrib;
struct lognormal1_distrib;
struct lognormal2_distrib;
struct pig_distrib;
struct poisson_distrib;
struct powerexp_distrib;
struct skewnormal_distrib;
struct student_t1_distrib;
struct student_t2_distrib;
struct weibull_distrib;
}  // namespace laplace::distrib

namespace laplace::engine::detail_row_space {

using exec = Kokkos::DefaultExecutionSpace;

inline constexpr double measured_threshold = 5e4;
inline double one_thread_below = measured_threshold;  // work of a pass, ns; changed by tests and measurements only

template <class D, class... Ds>
inline constexpr bool one_of = (std::is_same_v<D, Ds> || ...);

// Nanoseconds of the log-density of one row with its two derivatives, measured and rounded up (numerics.md). A law that is
// not here, a wrapped one included, counts as dear, so that its pass keeps every thread.
template <class D>
constexpr double law_cost() {
  using namespace laplace::distrib;
  if constexpr (one_of<D, gaussian1_distrib, gaussian2_distrib, gaussian3_distrib, laplace1_distrib, laplace2_distrib,
                       lognormal1_distrib, exponential_distrib, invgauss_distrib, bernoulli_distrib>)
    return 25.0;
  else if constexpr (one_of<D, geometric_distrib, gumbel_distrib, poisson_distrib, beta_distrib, chisq_distrib>)
    return 150.0;
  else if constexpr (one_of<D, binomial_distrib, betabinom_distrib, weibull_distrib, gamma1_distrib, powerexp_distrib>)
    return 300.0;
  else if constexpr (one_of<D, logistic_distrib, cauchy_distrib, lognormal2_distrib, pig_distrib, student_t1_distrib,
                            student_t2_distrib, skewnormal_distrib>)
    return 750.0;
  else
    return std::numeric_limits<double>::infinity();
}

// Nanoseconds of a pass over the rows of M at one thread, estimated. A node other than a link has a cost that is not known.
template <class D>
double pass_work(const row_model_view& M) {
  for (int k = 0; k < M.n_nodes; ++k)
    if (M.node(k).kind != pointwise_node_kind::link) return std::numeric_limits<double>::infinity();
  const double L = M.n_local();
  return M.n * (law_cost<D>() + 40.0 + 1.5 * L * (L + 1.0));
}

#if LAPLACE_ONE_THREAD_ROWS
// Made at its first use and freed when Kokkos ends. A plain pointer, so that a process that never ends its Kokkos, as one
// that loads the library, does not free it among the last destructors. A library of compiled laws has its own.
inline exec one_thread_instance() {
  static exec* instance = nullptr;
  if (instance == nullptr) {
    instance = new exec(1);
    Kokkos::push_finalize_hook([] {
      delete instance;
      instance = nullptr;
    });
  }
  return *instance;
}
#endif

// The instance that a pass with this work runs on; a pass inside a parallel region keeps the default one.
inline exec row_space([[maybe_unused]] double work) {
#if LAPLACE_ONE_THREAD_ROWS
  if (work < one_thread_below && !omp_in_parallel() && exec().concurrency() > 1) return one_thread_instance();
#endif
  return exec();
}

}  // namespace laplace::engine::detail_row_space
