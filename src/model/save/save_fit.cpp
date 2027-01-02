// Serialization of a fitted_model to and from bytes and files.
#include <laplace/model/save_fit.hpp>

#include "../fitted_model_data.hpp"
#include "../json_reader.hpp"
#include "fields.hpp"
#include "file_archive.hpp"

#include <laplace/model/model_error.hpp>

#include <boost/json/serialize.hpp>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace laplace::model {
namespace {

constexpr char file_magic[8] = {'L', 'A', 'P', 'L', 'F', 'I', 'T', '\0'};
// To raise when a member of fitted_model_data, or of what it holds, is added, removed or changes its meaning. Only this
// format is read.
constexpr std::uint32_t file_format = 13;
constexpr std::size_t preamble_bytes = 24;

std::string utf8_path(const std::filesystem::path& path) {
  const std::u8string u8 = path.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[noreturn]] void fail_write(const std::filesystem::path& file, const std::filesystem::path& part,
                             const std::string& system_message) {
  std::error_code remove_ec;
  std::filesystem::remove(part, remove_ec);
  std::string sentence = "the file \"" + utf8_path(file) + "\" cannot be written";
  if (!system_message.empty()) sentence += ": " + system_message;
  throw model_error(model_error_code::invalid_file, {}, sentence);
}

[[noreturn]] void fail_read(const std::string& path_text, const std::string& system_message) {
  std::string sentence = "the file \"" + path_text + "\" cannot be read";
  if (!system_message.empty()) sentence += ": " + system_message;
  throw model_error(model_error_code::invalid_file, {}, sentence);
}

}  // namespace

std::vector<std::byte> fitted_model_to_bytes(const fitted_model& fit) {
  std::vector<std::byte> arrays;
  // The writer never modifies the data; T& is non-const only to share the field list with the reader.
  const boost::json::value root = detail_save::to_json(arrays, const_cast<fitted_model_data&>(fit.data()));
  std::string header = boost::json::serialize(root);
  const std::size_t rem = header.size() % 8;
  if (rem != 0) header.append(8 - rem, ' ');

  const std::uint32_t format = file_format;
  const std::uint32_t zero = 0;
  const auto header_length = static_cast<std::uint64_t>(header.size());

  std::vector<std::byte> out(preamble_bytes + header.size() + arrays.size());
  std::memcpy(out.data(), file_magic, sizeof(file_magic));
  std::memcpy(out.data() + 8, &format, sizeof(format));
  std::memcpy(out.data() + 12, &zero, sizeof(zero));
  std::memcpy(out.data() + 16, &header_length, sizeof(header_length));
  if (!header.empty()) std::memcpy(out.data() + preamble_bytes, header.data(), header.size());
  if (!arrays.empty()) std::memcpy(out.data() + preamble_bytes + header.size(), arrays.data(), arrays.size());
  return out;
}

fitted_model fitted_model_from_bytes(std::span<const std::byte> bytes) {
  if (bytes.size() < preamble_bytes || std::memcmp(bytes.data(), file_magic, sizeof(file_magic)) != 0) {
    throw model_error(model_error_code::invalid_file, {}, "the bytes are not a fitted model");
  }
  std::uint32_t format = 0;
  std::memcpy(&format, bytes.data() + 8, sizeof(format));
  if (format != file_format) {
    const bool older = format < file_format;
    throw model_error(model_error_code::invalid_file, {},
                      "the fitted model has format " + std::to_string(format) + ", of " + (older ? "an older" : "a newer") +
                          " version of the library, and this one reads only format " + std::to_string(file_format),
                      older ? "Fit the model again, or read it with the version that saved it"
                            : "Read it with a newer version of the library");
  }
  std::uint64_t header_length = 0;
  std::memcpy(&header_length, bytes.data() + 16, sizeof(header_length));
  const auto remaining = static_cast<std::uint64_t>(bytes.size() - preamble_bytes);
  if (header_length % 8 != 0 || header_length > remaining) {
    throw model_error(model_error_code::invalid_file, {}, "the bytes end before the header does");
  }

  try {
    const std::string_view header(reinterpret_cast<const char*>(bytes.data() + preamble_bytes),
                                  static_cast<std::size_t>(header_length));
    const std::span<const std::byte> arrays = bytes.subspan(preamble_bytes + static_cast<std::size_t>(header_length));
    const boost::json::value root = detail_json::parse_json(header);
    fitted_model_data data;
    detail_save::from_json(detail_json::json_node{&root, {}}, arrays, data);
    detail_save::check_fitted_data(data);
    return fitted_model(std::make_shared<const fitted_model_data>(std::move(data)));
  } catch (const model_error& e) {
    if (e.code() == model_error_code::invalid_file) throw;
    throw model_error(model_error_code::invalid_file, {}, "the fitted model cannot be read: " + e.sentence(),
                      e.remedy());
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::exception& e) {
    throw model_error(model_error_code::invalid_file, {}, std::string("the fitted model cannot be read: ") + e.what());
  }
}

void save_fitted_model(const fitted_model& fit, const std::filesystem::path& file) {
  const std::vector<std::byte> bytes = fitted_model_to_bytes(fit);
  std::filesystem::path part = file;
  part += ".part";

  errno = 0;
  std::ofstream out(part, std::ios::binary | std::ios::trunc);
  if (!out) {
    const int err = errno;
    fail_write(file, part, err != 0 ? std::generic_category().message(err) : std::string{});
  }
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  out.close();
  if (!out) {
    const int err = errno;
    fail_write(file, part, err != 0 ? std::generic_category().message(err) : std::string{});
  }

  std::error_code ec;
  std::filesystem::rename(part, file, ec);
  if (ec) fail_write(file, part, ec.message());
}

fitted_model load_fitted_model(const std::filesystem::path& file) {
  const std::string path_text = utf8_path(file);

  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(file, ec);
  if (ec) fail_read(path_text, ec.message());
  if (size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()) ||
      size > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
    fail_read(path_text, {});
  }

  errno = 0;
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    const int err = errno;
    fail_read(path_text, err != 0 ? std::generic_category().message(err) : std::string{});
  }

  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  if (size > 0) {
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!in || static_cast<std::uintmax_t>(in.gcount()) != size) {
      const int err = errno;
      fail_read(path_text, err != 0 ? std::generic_category().message(err) : std::string{});
    }
  }

  try {
    return fitted_model_from_bytes(bytes);
  } catch (const model_error& e) {
    throw model_error(e.code(), e.place(), "the file \"" + path_text + "\": " + e.sentence(), e.remedy());
  }
}

}  // namespace laplace::model
