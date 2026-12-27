// Opening a shared library while the program runs: see open_library.hpp.
#include "open_library.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <system_error>
#else
#include <dlfcn.h>
#endif

namespace laplace::model::detail_plugin {

#if defined(_WIN32)

void* open_library(const std::filesystem::path& file, std::string& error) {
  DWORD mode = 0;
  SetThreadErrorMode(SEM_FAILCRITICALERRORS, &mode);  // no window for a file that is not a library
  // what the library needs is looked for beside it, beside the program and in the system: not in PATH, nor in the
  // current directory
  const HMODULE library = LoadLibraryExW(file.c_str(), nullptr,
                                         LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  const DWORD code = GetLastError();
  SetThreadErrorMode(mode, nullptr);
  if (library == nullptr)
    error = (code == ERROR_BAD_EXE_FORMAT ? "it is not a library for this program"
             : code == ERROR_MOD_NOT_FOUND ? "a library that it needs is missing"
                                           : std::system_category().message(static_cast<int>(code))) +
            (" (Windows error " + std::to_string(code) + ")");
  return reinterpret_cast<void*>(library);
}

void* library_function(void* library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
}

void close_library(void* library) { FreeLibrary(static_cast<HMODULE>(library)); }

#else

void* open_library(const std::filesystem::path& file, std::string& error) {
  void* const library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    const char* const reason = dlerror();
    error = reason != nullptr ? reason : "unknown reason";
  }
  return library;
}

void* library_function(void* library, const char* name) { return dlsym(library, name); }

void close_library(void* library) { dlclose(library); }

#endif

}  // namespace laplace::model::detail_plugin
