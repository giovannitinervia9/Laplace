// No header writes a kernel with KOKKOS_LAMBDA. A kernel for the default execution space uses
// LAPLACE_KERNEL_LAMBDA, and one that may also run on the host in a CUDA build is a named function object: with
// CUDA a host and device lambda in a header, compiled in several units, can stop the process (core/config.hpp).
// The defect shows on the card only, and only for some orders of the units, so the rule is read from the sources.
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>

TEST_CASE("kernel lambda: no header uses a host and device lambda") {
  namespace fs = std::filesystem;
  const fs::path include = fs::path(LAPLACE_REFERENCE_DIR) / ".." / ".." / ".." / "include" / "laplace";
  int headers = 0, kernels = 0;
  for (const auto& entry : fs::recursive_directory_iterator(include)) {
    if (entry.path().extension() != ".hpp" || entry.path().filename() == "config.hpp") continue;
    ++headers;
    std::ifstream in(entry.path());
    std::string line;
    for (int number = 1; std::getline(in, line); ++number) {
      kernels += line.find("LAPLACE_KERNEL_LAMBDA(") != std::string::npos;
      const bool found =
          line.find("KOKKOS_LAMBDA") != std::string::npos || line.find("KOKKOS_CLASS_LAMBDA") != std::string::npos;
      if (found) FAIL_CHECK(entry.path().string() << ":" << number << " uses a host and device lambda");
    }
  }
  CHECK(headers > 200);
  CHECK(kernels > 40);
}
