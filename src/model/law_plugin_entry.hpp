// What a library of compiled laws exports, and the text by which it is recognized: read by both sides
// (law_plugin.cpp in the program, law_plugin_entry.cpp in the library). Four functions with C names, looked up one by one:
//
//   laplace_law_plugin_build   the build text below; called first, and nothing else is when it differs
//   laplace_law_plugin_laws    the catalogue of the library, with what its units entered when it was loaded
//   laplace_law_plugin_start   starts the Kokkos of the library and gives it the catalogue of the program
//   laplace_law_plugin_stop    ends the Kokkos of the library
#pragma once

#include "law_plugin/laplace_headers_hash.hpp"  // written by cmake/hash_headers.cmake

#include <Kokkos_Core.hpp>

#include <string>

#if defined(_WIN32)
#define LAPLACE_LAW_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
#define LAPLACE_LAW_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace laplace::model::detail_plugin {

using build_function = const char* (*)();
using laws_function = const void* (*)();                         // a const distrib_registry*
using start_function = bool (*)(void*, int, int, std::string*);  // a distrib_registry*, threads, device, the error
using stop_function = void (*)();

// All that must be equal for the two sides to exchange C++ objects: one `<name>: <value>` per line.
inline std::string build_text() {
  const auto line = [](const std::string& name, const std::string& value) { return name + ": " + value + "\n"; };
  const auto number = [](long long v) { return std::to_string(v); };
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
  text += line("backend", std::string(Kokkos::DefaultExecutionSpace::name()) + ", host " +
                              Kokkos::DefaultHostExecutionSpace::name());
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
