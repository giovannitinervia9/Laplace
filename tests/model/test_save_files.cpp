// Tests of save_fitted_model() and load_fitted_model() on disk files and the frozen format-14 file.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace save_test;

namespace {

struct temp_dir {
  std::filesystem::path path;

  temp_dir() {
    static int counter = 0;
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("laplace_save_test_" + std::to_string(ticks) + "_" + std::to_string(++counter));
    std::filesystem::create_directories(path);
  }
  ~temp_dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir(const temp_dir&) = delete;
  temp_dir& operator=(const temp_dir&) = delete;
};

lm::fitted_model small_linear_fit() {
  std::vector<double> x{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
  std::vector<double> y{1.3, 2.1, 3.4, 3.9, 5.2, 6.1, 6.8, 8.2, 9.1, 9.9, 11.3, 12.0};
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_column("x", std::move(x));

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  return lm::fit(m, data, {.method = lm::fit_method::marginal_laplace});
}

}  // namespace

TEST_CASE("save files: save, load, overwrite a longer file and leave no .part file") {
  const temp_dir dir;
  const lm::fitted_model fit = small_linear_fit();
  const std::vector<std::byte> bytes = lm::fitted_model_to_bytes(fit);
  const std::filesystem::path file = dir.path / "model.fit";
  std::filesystem::path part = file;
  part += ".part";

  lm::save_fitted_model(fit, file);
  CHECK(!std::filesystem::exists(part));
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  CHECK(lm::fitted_model_to_bytes(loaded) == bytes);

  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    const std::string filler(bytes.size() + 4096, 'x');
    out.write(filler.data(), static_cast<std::streamsize>(filler.size()));
    REQUIRE(out.good());
  }
  REQUIRE(std::filesystem::file_size(file) > bytes.size());

  lm::save_fitted_model(fit, file);
  CHECK(!std::filesystem::exists(part));
  CHECK(std::filesystem::file_size(file) == bytes.size());
  const lm::fitted_model reloaded = lm::load_fitted_model(file);
  CHECK(lm::fitted_model_to_bytes(reloaded) == bytes);
}

TEST_CASE("save files: filename with letters outside ASCII") {
  const temp_dir dir;
  const lm::fitted_model fit = small_linear_fit();
  const std::filesystem::path file = dir.path / std::filesystem::path(u8"\u00e8_\u03b2.fit");

  lm::save_fitted_model(fit, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  CHECK(lm::fitted_model_to_bytes(loaded) == lm::fitted_model_to_bytes(fit));
}

TEST_CASE("save files: missing folder is refused with invalid_file and the filename") {
  const temp_dir dir;
  const lm::fitted_model fit = small_linear_fit();
  const std::filesystem::path file = dir.path / "no_such_folder" / "missing.fit";

  const auto save_err = fit_test::error_of([&] { lm::save_fitted_model(fit, file); });
  CHECK(save_err.code() == lm::model_error_code::invalid_file);
  CHECK(std::string(save_err.what()).find("missing.fit") != std::string::npos);

  const auto load_err = fit_test::error_of([&] { (void)lm::load_fitted_model(file); });
  CHECK(load_err.code() == lm::model_error_code::invalid_file);
  CHECK(std::string(load_err.what()).find("missing.fit") != std::string::npos);
}

TEST_CASE("save files: empty file and invalid contents are refused with invalid_file") {
  const temp_dir dir;
  const std::filesystem::path empty_file = dir.path / "empty.fit";
  {
    std::ofstream out(empty_file, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
  }
  const auto empty_err = fit_test::error_of([&] { (void)lm::load_fitted_model(empty_file); });
  CHECK(empty_err.code() == lm::model_error_code::invalid_file);

  const std::filesystem::path letters_file = dir.path / "letters.fit";
  {
    std::ofstream out(letters_file, std::ios::binary | std::ios::trunc);
    const std::string filler(100, 'a');
    out.write(filler.data(), static_cast<std::streamsize>(filler.size()));
    REQUIRE(out.good());
  }
  const auto letters_err = fit_test::error_of([&] { (void)lm::load_fitted_model(letters_file); });
  CHECK(letters_err.code() == lm::model_error_code::invalid_file);
}

// Fails when the members change and the number of the format does not. With a new number, the file is written again.
TEST_CASE("save files: frozen format-14 file loads") {
  const std::filesystem::path frozen(LAPLACE_REFERENCE_DIR "/../model/fitted_format_14.bin");
  if (std::getenv("LAPLACE_WRITE_FROZEN_FIT") != nullptr) {
    const lm::fitted_model fit = small_linear_fit();
    lm::save_fitted_model(fit, frozen);
  }
  const lm::fitted_model loaded = lm::load_fitted_model(frozen);
  CHECK(loaded.coefficient_table().row_count() == 3);
  check_saved(loaded);
}
