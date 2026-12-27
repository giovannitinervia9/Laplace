// Shared by the tests of the libraries of compiled laws: where the libraries of the tests are.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/law_plugin.hpp>

#include <filesystem>
#include <string>

namespace law_plugin_test {

namespace lm = laplace::model;
namespace fs = std::filesystem;

inline const fs::path directory = LAPLACE_TEST_PLUGIN_DIR;
inline fs::path plugin(const std::string& name) { return directory / (name + LAPLACE_TEST_PLUGIN_SUFFIX); }
inline lm::loaded_law_plugin load() { return lm::load_law_plugin(plugin("test_laws")); }

}  // namespace law_plugin_test
