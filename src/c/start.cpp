// The versions of the library, its start, and the change of its threads: Kokkos is started once in a process and never
// stopped.
#include "call_guard.hpp"
#include "../model/law_plugin_threads.hpp"
#include "../process_end.hpp"

#include <laplace/model/description.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

using laplace::c_interface::call_error;
using laplace::c_interface::refuse_argument;

constexpr int max_threads = 512;  // Kokkos::Impl::OpenMPTraits::MAX_THREAD_COUNT, which its start does not check

std::mutex start_lock;
int asked = 0;                // the number given last
std::atomic<int> running{0};  // 0: not started
#ifndef _WIN32
pid_t started_in = 0;  // a process copied by fork has none of the threads
#endif

std::mutex compute_lock;
thread_local bool computes = false;  // this thread holds compute_lock

// Kokkos ends the process when one of its variables is malformed, so they are read here first, by its own rules.
void check_environment() {
  const auto refuse = [](const char* name, const char* value, const std::string& rule) {
    refuse_argument("laplace_start",
                    std::string("the environment variable ") + name + " is `" + value + "`, and must be " + rule);
  };
  const auto integer = [&](const char* name, long least, long most, const std::string& rule) {
    const char* v = std::getenv(name);
    if (!v) return;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE || n < least || n > most) refuse(name, v, rule);
  };
  integer("KOKKOS_NUM_THREADS", 1, max_threads, "a number from 1 to " + std::to_string(max_threads));
  integer("KOKKOS_DEVICE_ID", 0, 1 << 20, "the number of a device, from zero");
  for (const char* name : {"KOKKOS_DISABLE_WARNINGS", "KOKKOS_PRINT_CONFIGURATION", "KOKKOS_TUNE_INTERNALS"}) {
    const char* v = std::getenv(name);
    if (!v) continue;
    std::string s = v;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(c >= 'A' && c <= 'Z' ? c + 32 : c); });
    if (s != "yes" && s != "true" && s != "1" && s != "no" && s != "false" && s != "0") refuse(name, v, "yes or no");
  }
  if (const char* v = std::getenv("KOKKOS_MAP_DEVICE_ID_BY"); v && std::string(v) != "mpi_rank" && std::string(v) != "random")
    refuse("KOKKOS_MAP_DEVICE_ID_BY", v, "mpi_rank or random");
}

// The threads of a start without a number: those that the user has written in the environment, or 1. It is given to Kokkos,
// which would otherwise take all those of the machine. A list as `4,2`, which OpenMP admits, counts for its first number.
int threads_without_a_number() {
  for (const char* name : {"KOKKOS_NUM_THREADS", "OMP_NUM_THREADS"})
    if (const char* v = std::getenv(name))
      if (const long n = std::strtol(v, nullptr, 10); n >= 1) return int(std::min(n, long(max_threads)));
  return 1;
}

// The threads of OpenMP run code of this library, so it must not be unloaded. On Linux a link option says it.
void stay_in_memory() {
#ifdef _WIN32
  HMODULE self = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                          reinterpret_cast<LPCWSTR>(&stay_in_memory), &self))
    throw std::runtime_error("Windows did not keep the library in memory");
#endif
}

void refuse_parallel_region() {
#ifdef _OPENMP
  if (omp_in_parallel())
    throw call_error(LAPLACE_OTHER_START, "laplace_start: called from inside a parallel region of OpenMP. Call it outside");
#endif
}

// With start_lock held. It waits for the end of what computes in another thread.
void change_threads(int threads) {
  using laplace::model::detail_plugin::change_law_library_threads;
#ifndef _WIN32
  if (getpid() != started_in)
    throw call_error(LAPLACE_OTHER_START, "laplace_start: this process is a copy, made by fork, of one that had started the "
                                          "library, whose threads it does not have. Use new processes instead of copies");
#endif
  refuse_parallel_region();
#ifdef KOKKOS_ENABLE_OPENMP
  const std::lock_guard<std::mutex> hold(compute_lock);
  const int now = running;
  laplace::detail_process_end::change_host_threads(threads);
  try {
    change_law_library_threads(now, threads);
  } catch (...) {
    laplace::detail_process_end::change_host_threads(now);
    throw;
  }
  asked = threads;
  running = Kokkos::num_threads();
#else
  throw call_error(LAPLACE_OTHER_START, "laplace_start: " + std::to_string(threads) + " threads asked, and the library "
                                        "has no OpenMP: it computes on " + std::to_string(running));
#endif
}

void start(int threads) {
  if (threads < 0 || threads > max_threads)
    refuse_argument("laplace_start", "`threads` is " + std::to_string(threads) + ", and must be from 0 to " +
                                         std::to_string(max_threads));
  const auto runs_already = [&] { return running != 0 && (threads == 0 || threads == asked || threads == running); };
  if (computes) {  // without start_lock, whose owner may wait for this computation; compute_lock keeps the numbers
    if (runs_already()) return;
    throw call_error(LAPLACE_BUSY, "laplace_start: called by a progress function, while the library computes with " +
                                       std::to_string(running) + " threads. The number can change when the function that "
                                       "computes has returned");
  }
  const std::lock_guard<std::mutex> hold(start_lock);
  if (runs_already()) return;
  if (running != 0) return change_threads(threads);
  refuse_parallel_region();
  check_environment();
  stay_in_memory();
  Kokkos::InitializationSettings settings;
  settings.set_disable_warnings(true).set_print_configuration(false);
  settings.set_num_threads(threads > 0 ? threads : threads_without_a_number());
#ifdef _OPENMP
  const int host_threads = omp_get_max_threads();  // Kokkos changes it for the calling thread
#endif
  Kokkos::initialize(settings);
  laplace::detail_process_end::keep_kokkos_instances();
#ifdef _OPENMP
  omp_set_num_threads(host_threads);
#endif
#ifdef KOKKOS_ENABLE_CUDA
  // the generic derivative routes need more than the 1024 bytes of the default (tests/main.cpp)
  if (const cudaError_t e = cudaDeviceSetLimit(cudaLimitStackSize, 8192); e != cudaSuccess)
    throw std::runtime_error(std::string("the stack of the device was not set: ") + cudaGetErrorString(e));
#endif
#ifndef _WIN32
  started_in = getpid();
#endif
  asked = threads;
  running = Kokkos::num_threads();
}

}  // namespace

int laplace_interface_version(void) { return LAPLACE_INTERFACE_VERSION; }
const char* laplace_library_version(void) { return LAPLACE_LIBRARY_VERSION; }
int laplace_description_format(void) { return laplace::model::description_format; }
int laplace_device(void) {
#ifdef KOKKOS_ENABLE_CUDA
  return LAPLACE_GPU;
#else
  return LAPLACE_CPU;
#endif
}

int laplace_start(int threads) {
  return laplace::c_interface::guarded([&] { start(threads); });
}

int laplace_threads(void) { return running; }

namespace laplace::c_interface {

computing::computing(const char* function) {
  const std::string f = function;
  if (running == 0) throw call_error(LAPLACE_NOT_STARTED, f + ": the library is not started. Call laplace_start() before");
#ifndef _WIN32
  if (getpid() != started_in)
    throw call_error(LAPLACE_OTHER_START, f + ": this process is a copy, made by fork, of one that had started the library, "
                                              "whose threads it does not have. Use new processes instead of copies");
#endif
  if (computes) throw call_error(LAPLACE_BUSY, f + ": called by a progress function, while the library computes");
#ifdef _OPENMP
  if (omp_in_parallel()) refuse_argument(function, "called from inside a parallel region of OpenMP. Call it outside");
#endif
  compute_lock.lock();
  computes = true;
#ifdef _OPENMP
  host_threads_ = omp_get_max_threads();
  omp_set_num_threads(running);  // read under the lock: another thread may have changed it
#endif
}

computing::~computing() {
#ifdef _OPENMP
  omp_set_num_threads(host_threads_);
#endif
  computes = false;
  compute_lock.unlock();
}

}  // namespace laplace::c_interface
