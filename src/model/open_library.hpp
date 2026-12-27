// Opening a shared library while the program runs: the only code that calls the system for it.
#pragma once

#include <filesystem>
#include <string>

namespace laplace::model::detail_plugin {

/// Opens the library at an absolute path. Null when the system refuses it, with the reason in `error`.
void* open_library(const std::filesystem::path& file, std::string& error);
/// The address of an exported function; null when the library has none of this name.
void* library_function(void* library, const char* name);
/// Gives back one open_library().
void close_library(void* library);

}  // namespace laplace::model::detail_plugin
