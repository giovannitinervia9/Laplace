// What a library of compiled laws exports, and the text by which it is recognized: read by both sides
// (law_plugin.cpp in the program, law_plugin_entry.cpp in the library). The library also holds the build text as a
// record that read_law_library() finds without loading it. Five functions with C names, looked up one by one:
//
//   laplace_law_plugin_build   the build text below; called first, and nothing else is when it differs
//   laplace_law_plugin_laws    the catalogue of the library, with what its units entered when it was loaded
//   laplace_law_plugin_start   starts the Kokkos of the library and gives it the catalogue of the program
//   laplace_law_plugin_threads gives the Kokkos of the library another number of threads
//   laplace_law_plugin_stop    ends the Kokkos of the library
#pragma once

#include "law_plugin/laplace_headers_hash.hpp"  // written by cmake/hash_headers.cmake

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <type_traits>

#if defined(_WIN32)
#define LAPLACE_LAW_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
#define LAPLACE_LAW_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace laplace::model::detail_plugin {

using build_function = const char* (*)();
using laws_function = const void* (*)();                         // a const distrib_registry*
using start_function = bool (*)(void*, int, int, std::string*);  // a distrib_registry*, threads, device, the error
using threads_function = bool (*)(int, std::string*);            // threads, the error
using stop_function = void (*)();

constexpr std::string number(int v) {
  if (v == 0) return "0";
  std::string digits;
  for (; v > 0; v /= 10) digits.push_back(static_cast<char>('0' + v % 10));
  for (std::size_t i = 0, j = digits.size() - 1; i < j; ++i, --j) {
    const char c = digits[i];
    digits[i] = digits[j];
    digits[j] = c;
  }
  return digits;
}

template <class Space>
constexpr const char* backend_name() {
#ifdef KOKKOS_ENABLE_SERIAL
  if constexpr (std::is_same_v<Space, Kokkos::Serial>) return "Serial";
#endif
#ifdef KOKKOS_ENABLE_OPENMP
  if constexpr (std::is_same_v<Space, Kokkos::OpenMP>) return "OpenMP";
#endif
#ifdef KOKKOS_ENABLE_THREADS
  if constexpr (std::is_same_v<Space, Kokkos::Threads>) return "Threads";
#endif
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<Space, Kokkos::Cuda>) return "Cuda";
#endif
#ifdef KOKKOS_ENABLE_HIP
  if constexpr (std::is_same_v<Space, Kokkos::HIP>) return "HIP";
#endif
#ifdef KOKKOS_ENABLE_SYCL
  if constexpr (std::is_same_v<Space, Kokkos::SYCL>) return "SYCL";
#endif
  return "other";
}

template <std::size_t N>
constexpr std::array<char, N> characters(const std::string& text) {
  std::array<char, N> out{};
  for (std::size_t i = 0; i < N; ++i) out[i] = text[i];
  return out;
}

// All that must be equal for the two sides to exchange C++ objects: one `<name>: <value>` per line.
constexpr std::string build_text() {
  const auto line = [](const std::string& name, const std::string& value) { return name + ": " + value + "\n"; };
  std::string text = line("Laplace", LAPLACE_VERSION_TEXT) + line("headers", LAPLACE_HEADERS_HASH);
#if defined(__clang__)
  text += line("compiler", "clang " + number(__clang_major__));
#elif defined(__GNUC__)
  text += line("compiler", "gcc " + number(__GNUC__));
#elif defined(_MSC_VER)
  text += line("compiler", "MSVC " + number(_MSC_VER / 100));
#endif
#if defined(_GLIBCXX_RELEASE)
  text += line("standard library", "libstdc++ " + number(_GLIBCXX_RELEASE) + ", strings " + number(_GLIBCXX_USE_CXX11_ABI)
#if defined(_GLIBCXX_DEBUG)
                                       + ", debug"
#endif
  );
#elif defined(_LIBCPP_VERSION)
  text += line("standard library", "libc++ " + number(_LIBCPP_VERSION / 10000));
#elif defined(_MSC_VER)
  text += line("standard library", "MSVC, iterators " + number(_ITERATOR_DEBUG_LEVEL));
#endif
  text += line("Kokkos", number(KOKKOS_VERSION / 10000) + "." + number(KOKKOS_VERSION / 100 % 100) + "." +
                             number(KOKKOS_VERSION % 100));
  text += line("backend", std::string(backend_name<Kokkos::DefaultExecutionSpace>()) + ", host " +
                              backend_name<Kokkos::DefaultHostExecutionSpace>());
  std::string options = "none";
  const auto option = [&](const char* name) { options = options == "none" ? name : options + ", " + name; };
#if defined(KOKKOS_ENABLE_DEBUG)
  option("debug");
#endif
#if defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK)
  option("bounds check");
#endif
#if defined(KOKKOS_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE)
  option("relocatable device code");
#endif
#if defined(KOKKOS_ENABLE_CUDA_UVM)
  option("shared memory");
#endif
  (void)option;
  return text + line("Kokkos options", options);
}

}  // namespace laplace::model::detail_plugin

// Places the build record in the bytes of the library. The literal must stay inside this macro: the program that
// contains the reader includes this header and must not hold the text itself.
#if defined(_MSC_VER)
// cl has no [[gnu::used]] and drops an object that nobody reads, so its address is written to a volatile pointer at the load.
namespace laplace::model::detail_plugin {
inline const char* volatile library_record = nullptr;
}
#define LAPLACE_LAW_LIBRARY_RECORD(text)                                                                       \
  namespace {                                                                                                  \
  constexpr std::string laplace_law_record_text() {                                                            \
    return std::string("laplace-law-library/1\n") + (text) + "end\n";                                          \
  }                                                                                                            \
  constexpr auto laplace_law_record =                                                                          \
      ::laplace::model::detail_plugin::characters<laplace_law_record_text().size()>(laplace_law_record_text());\
  [[maybe_unused]] const bool laplace_law_record_kept =                                                        \
      (::laplace::model::detail_plugin::library_record = laplace_law_record.data(), true);                     \
  }
#else
#define LAPLACE_LAW_LIBRARY_RECORD(text)                                                                        \
  namespace {                                                                                                   \
  constexpr std::string laplace_law_record_text() {                                                             \
    return std::string("laplace-law-library/1\n") + (text) + "end\n";                                           \
  }                                                                                                             \
  [[gnu::used]] constexpr auto laplace_law_record =                                                             \
      ::laplace::model::detail_plugin::characters<laplace_law_record_text().size()>(laplace_law_record_text()); \
  }
#endif
