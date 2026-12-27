// Shared messages and helpers for reading and loading a library of compiled laws. Private to src/model.
#pragma once

#include <laplace/model/model_error.hpp>

#include "name_list.hpp"

#include <filesystem>
#include <string>
#include <utility>

namespace laplace::model::detail_plugin {

inline std::string path_text(const std::filesystem::path& file) {
  const std::u8string text = file.u8string();
  return detail_names::quoted(std::string(text.begin(), text.end()));
}

[[noreturn]] inline void not_loaded(const std::string& sentence, std::string remedy = {}) {
  throw model_error(model_error_code::library_not_loaded, {}, sentence, std::move(remedy));
}

inline constexpr const char* how_to_make = "Make the library with the CMake target laplace_law_plugin";

}  // namespace laplace::model::detail_plugin
