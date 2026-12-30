// The number of threads of the loaded libraries of compiled laws, each of which has a Kokkos of its own.
#pragma once

namespace laplace::model::detail_plugin {

// Gives every loaded library `threads` threads. When one of them cannot, those already changed go back to `now`, and the
// error is thrown. Called while nothing computes: a kernel of a library uses memory that the program sized for its own
// number of threads, so the two numbers must be equal.
void change_law_library_threads(int now, int threads);

}  // namespace laplace::model::detail_plugin
