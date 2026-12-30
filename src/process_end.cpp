// The end of a process whose Kokkos nobody finalized, and the change of its threads: see process_end.hpp.
#include "process_end.hpp"

#include <Kokkos_Core.hpp>

#include <mutex>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

struct kept_instances {
#ifdef KOKKOS_ENABLE_SERIAL
  Kokkos::Serial serial;
#endif
#ifdef KOKKOS_ENABLE_OPENMP
  Kokkos::OpenMP openmp;
#endif
#ifdef KOKKOS_ENABLE_CUDA
  Kokkos::Cuda cuda;
#endif
};

// A plain pointer, not a unique_ptr: nothing must free it when the process ends.
kept_instances* kept = nullptr;

}  // namespace

namespace laplace::detail_process_end {

void keep_kokkos_instances() {
  if (kept == nullptr) kept = new kept_instances();
}

void release_kokkos_instances() {
  delete kept;
  kept = nullptr;
}

// Kokkos has no function for it. Read in its version 5.2.2 (core/src/OpenMP): every kernel takes its number of threads from
// its instance, OpenMP() copies `default_instance`, and `hardware_max_threads` is the size of a global UniqueToken. In
// another version these may differ, so its sources are read again before this line is changed.
#ifdef KOKKOS_ENABLE_OPENMP
static_assert(KOKKOS_VERSION == 50202, "change_host_threads() was written for Kokkos 5.2.2: read its OpenMP instance again");

void change_host_threads(int threads) {
  using internal = Kokkos::Impl::OpenMPInternal;
  if (threads < 1 || threads > Kokkos::Impl::OpenMPTraits::MAX_THREAD_COUNT)
    throw std::invalid_argument("Kokkos has from 1 to " + std::to_string(Kokkos::Impl::OpenMPTraits::MAX_THREAD_COUNT) +
                                " threads, and " + std::to_string(threads) + " were asked");
  Kokkos::fence("laplace: before the change of the number of threads");
  const std::size_t before = internal::all_instances.size();
  Kokkos::Impl::HostSharedPtr<internal> fresh;
  try {
    fresh = Kokkos::Impl::HostSharedPtr<internal>(new internal(threads));
  } catch (...) {  // the constructor has entered itself in the list before it asked for memory
    const std::lock_guard<std::mutex> lock(internal::all_instances_mutex);
    if (internal::all_instances.size() > before) internal::all_instances.resize(before);
    throw;
  }
  internal::hardware_max_threads = threads;
  internal::default_instance = fresh;
  if (kept != nullptr) kept->openmp = Kokkos::OpenMP();  // the last copy of the old instance goes, and its memory
}
#else
void change_host_threads(int) { throw std::runtime_error("this Kokkos has no OpenMP, and its number of threads is fixed"); }
#endif

}  // namespace laplace::detail_process_end

#ifdef _WIN32
// The entry point of the library (a link option of cmake/shared_library.cmake and cmake/law_plugin.cmake). When the process
// ends, Windows has already stopped the other threads, wherever they were, and a destructor that waits for a lock of one of
// them would wait forever: then nothing is run.
extern "C" BOOL WINAPI DllMainCRTStartup(HINSTANCE, DWORD, LPVOID);  // that of gcc
extern "C" BOOL WINAPI _DllMainCRTStartup(HINSTANCE, DWORD, LPVOID);  // that of MSVC
extern "C" BOOL WINAPI laplace_library_entry(HINSTANCE self, DWORD reason, LPVOID process_ends) {
  if (reason == DLL_PROCESS_DETACH && process_ends) return TRUE;
#ifdef __GNUC__
  return DllMainCRTStartup(self, reason, process_ends);
#else
  return _DllMainCRTStartup(self, reason, process_ends);
#endif
}
#endif
