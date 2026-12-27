// The end of a process whose Kokkos nobody finalized: see process_end.hpp.
#include "process_end.hpp"

#include <Kokkos_Core.hpp>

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
