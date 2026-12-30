// How a shared library that holds a Kokkos of its own changes its number of threads, and lets the process end when that
// Kokkos was not finalized. Compiled into each such library: that of the C interface and those of compiled laws.
#pragma once

namespace laplace::detail_process_end {

// Kokkos is not finalized, and the destructors of its static instances, which run when the process ends, would then use
// what is destroyed already. A copy that is never freed keeps each instance alive, so they do not run. Called once, after
// Kokkos::initialize().
void keep_kokkos_instances();

// Frees them, for a Kokkos that is going to be finalized; without effect when none is kept.
void release_kokkos_instances();

// Gives a Kokkos that runs another number of host threads, at least 1 and at most 512. Nothing may compute meanwhile, and
// nothing sized by the number of threads may be used after it. When it throws, the number is that of before.
void change_host_threads(int threads);

}  // namespace laplace::detail_process_end
