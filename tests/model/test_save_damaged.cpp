// Tests of fitted_model_from_bytes() on truncated, mutated and edited byte streams.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace save_test;

namespace save_damaged {

struct base_model {
  lm::fitted_model fit;
  std::vector<std::byte> bytes;
  lm::data_table grid;
};

const base_model& additive_base() {
  static const base_model value = [] {
    engine_test::rng r(102);
    constexpr int n = 96;
    constexpr int groups = 6;
    std::vector<double> y, x, z;
    std::vector<int> g, grp;
    y.reserve(n);
    x.reserve(n);
    z.reserve(n);
    g.reserve(n);
    grp.reserve(n);
    std::vector<double> grp_eff;
    std::vector<std::string> grp_names;
    for (int k = 0; k < groups; ++k) {
      grp_eff.push_back(0.6 * r.norm());
      grp_names.push_back("g" + std::to_string(k));
    }
    for (int i = 0; i < n; ++i) {
      const double xi = r.unif();
      const double zi = r.unif();
      const int gi = i % 2;
      const int grpi = i % groups;
      x.push_back(xi);
      z.push_back(zi);
      g.push_back(gi);
      grp.push_back(grpi);
      const double by_curve = gi == 0 ? 0.5 * std::sin(4.0 * zi) : -0.4 * std::cos(4.0 * zi);
      y.push_back(1.0 + std::sin(5.0 * xi) + by_curve + grp_eff[static_cast<std::size_t>(grpi)] + 0.3 * r.norm());
    }
    lm::data_table data;
    data.add_column("y", std::move(y));
    data.add_column("x", std::move(x));
    data.add_column("z", std::move(z));
    data.add_factor("g", std::move(g), {"a", "b"});
    data.add_factor("grp", std::move(grp), grp_names);

    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("g") + lm::smooth_term("x", {.dimension = 6}) +
                        lm::smooth_term("z", {.dimension = 6, .by = "g"}) + lm::random_term("grp");

    lm::fitted_model fit = lm::fit(m, data);
    std::vector<std::byte> bytes = lm::fitted_model_to_bytes(fit);
    lm::data_table grid;
    grid.add_column("x", std::vector<double>{0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9});
    return base_model{std::move(fit), std::move(bytes), std::move(grid)};
  }();
  return value;
}

}  // namespace save_damaged

namespace {

constexpr std::size_t preamble_bytes = 24;

std::vector<std::byte> with_header(const std::vector<std::byte>& bytes, std::string_view from, std::string_view to) {
  REQUIRE(bytes.size() >= preamble_bytes);
  std::uint64_t old_len = 0;
  std::memcpy(&old_len, bytes.data() + 16, sizeof(old_len));
  REQUIRE(old_len <= bytes.size() - preamble_bytes);

  std::string header(reinterpret_cast<const char*>(bytes.data() + preamble_bytes), static_cast<std::size_t>(old_len));
  const std::size_t pos = header.find(from);
  REQUIRE(pos != std::string::npos);
  header.replace(pos, from.size(), to);
  while (!header.empty() && header.back() == ' ') header.pop_back();
  const std::size_t rem = header.size() % 8;
  if (rem != 0) header.append(8 - rem, ' ');

  const std::size_t arrays_size = bytes.size() - preamble_bytes - static_cast<std::size_t>(old_len);
  const auto new_len = static_cast<std::uint64_t>(header.size());
  std::vector<std::byte> out(preamble_bytes + header.size() + arrays_size);
  std::memcpy(out.data(), bytes.data(), 16);
  std::memcpy(out.data() + 16, &new_len, sizeof(new_len));
  if (!header.empty()) std::memcpy(out.data() + preamble_bytes, header.data(), header.size());
  if (arrays_size > 0) {
    std::memcpy(out.data() + preamble_bytes + header.size(),
                bytes.data() + preamble_bytes + static_cast<std::size_t>(old_len), arrays_size);
  }
  return out;
}

void probe_mutated(std::span<const std::byte> buf, const lm::data_table& grid, std::size_t& refused,
                   std::size_t& unexpected) {
  try {
    const lm::fitted_model m = lm::fitted_model_from_bytes(buf);
    const auto call = [](auto&& fn) {
      try {
        (void)fn();
      } catch (const std::exception&) {
      }
    };
    call([&] { return m.coefficient_table(); });
    call([&] { return m.effect_table(); });
    call([&] { return m.correlation_table(); });
    call([&] { return m.covariance(); });
    call([&] { return m.criterion_covariance(); });
    call([&] { return m.fitted_value_table(); });
    call([&] { return m.degrees_of_freedom_table(); });
    call([&] { return m.term_table("mu", "smooth(x)", grid); });
  } catch (const lm::model_error& e) {
    if (e.code() == lm::model_error_code::invalid_file) {
      ++refused;
    } else {
      ++unexpected;
    }
  } catch (...) {
    ++unexpected;
  }
}

}  // namespace

TEST_CASE("save damaged: truncated prefixes are refused with invalid_file") {
  const auto& bytes = save_damaged::additive_base().bytes;
  REQUIRE(bytes.size() > 400);

  std::size_t total = 0;
  std::size_t refused = 0;
  const auto try_len = [&](std::size_t len) {
    ++total;
    try {
      (void)lm::fitted_model_from_bytes(std::span<const std::byte>(bytes.data(), len));
    } catch (const lm::model_error& e) {
      if (e.code() == lm::model_error_code::invalid_file) ++refused;
    } catch (...) {
    }
  };

  for (std::size_t len = 0; len <= 200; ++len) try_len(len);
  const std::size_t first_rest = 201;
  const std::size_t last_rest = bytes.size() - 1;
  for (std::size_t k = 0; k < 200; ++k) {
    const std::size_t len = first_rest + (k * (last_rest - first_rest)) / 199;
    try_len(len);
  }
  CHECK(refused == total);
}

TEST_CASE("save damaged: single-byte flips and random mutations never crash or throw another type") {
  const auto& base = save_damaged::additive_base();
  std::vector<std::byte> buf = base.bytes;

  const std::size_t limit = std::min<std::size_t>(4096, buf.size());
  std::size_t flip_refused = 0;
  std::size_t flip_unexpected = 0;
  for (std::size_t i = 0; i < limit; ++i) {
    const std::byte orig = buf[i];
    buf[i] = orig ^ std::byte{0x01};
    probe_mutated(buf, base.grid, flip_refused, flip_unexpected);
    buf[i] = orig ^ std::byte{0x80};
    probe_mutated(buf, base.grid, flip_refused, flip_unexpected);
    buf[i] = orig;
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    MESSAGE("bit-flip refusals: " << flip_refused << " / " << (2 * limit));
  }
  CHECK(flip_unexpected == 0);

  std::mt19937 rng(1);
  std::uniform_int_distribution<std::size_t> pos_dist(0, buf.size() - 1);
  std::uniform_int_distribution<unsigned int> val_dist(0, 255);
  std::size_t rand_refused = 0;
  std::size_t rand_unexpected = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const std::size_t pos = pos_dist(rng);
    const std::byte orig = buf[pos];
    buf[pos] = static_cast<std::byte>(val_dist(rng));
    probe_mutated(buf, base.grid, rand_refused, rand_unexpected);
    buf[pos] = orig;
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    MESSAGE("random-byte refusals: " << rand_refused << " / 2000");
  }
  CHECK(rand_unexpected == 0);
}

TEST_CASE("save damaged: edited JSON headers and other formats") {
  const auto& base = save_damaged::additive_base();
  const auto& bytes = base.bytes;

  // a format has one set of members: one more, or one that is missing, is refused
  for (const auto& mod : {with_header(bytes, "{", "{\"later_member\":[1,2],"),
                          with_header(bytes, "\"elapsed_seconds\"", "\"elapsed_seconds_other\"")}) {
    const auto err = fit_test::error_of([&] { (void)lm::fitted_model_from_bytes(mod); });
    CHECK(err.code() == lm::model_error_code::invalid_file);
    CHECK(std::string(err.what()).find("member") != std::string::npos);
  }

  {
    std::uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, bytes.data() + 16, sizeof(hdr_len));
    const std::string_view hdr(reinterpret_cast<const char*>(bytes.data() + preamble_bytes),
                               static_cast<std::size_t>(hdr_len));
    const std::size_t at_pos = hdr.find("\"at\":");
    REQUIRE(at_pos != std::string_view::npos);
    const std::size_t count_pos = hdr.find("\"count\":", at_pos);
    REQUIRE(count_pos != std::string_view::npos);
    const std::size_t end_pos = hdr.find(',', count_pos);
    REQUIRE(end_pos != std::string_view::npos);
    const std::string from(hdr.substr(at_pos, end_pos - at_pos));
    const std::string to =
        std::string(hdr.substr(at_pos, count_pos - at_pos)) + "\"count\":100000000000000000";
    const auto mod = with_header(bytes, from, to);
    const auto err = fit_test::error_of([&] { (void)lm::fitted_model_from_bytes(mod); });
    CHECK(err.code() == lm::model_error_code::invalid_file);
  }

  std::uint32_t written = 0;
  std::memcpy(&written, bytes.data() + 8, sizeof(written));
  for (const std::uint32_t format : {written - 1, written + 1}) {
    std::vector<std::byte> mod = bytes;
    std::memcpy(mod.data() + 8, &format, sizeof(format));
    const auto err = fit_test::error_of([&] { (void)lm::fitted_model_from_bytes(mod); });
    CHECK(err.code() == lm::model_error_code::invalid_file);
    const std::string msg(err.what());
    CHECK(msg.find("format " + std::to_string(format)) != std::string::npos);
    CHECK(msg.find(format < written ? "older" : "newer") != std::string::npos);
    CHECK(msg.find("reads only format " + std::to_string(written)) != std::string::npos);
  }
}
