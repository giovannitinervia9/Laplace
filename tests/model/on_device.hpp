// Whether the kernels of this build run on a card. The fits of a model with random break-points run on the processor only,
// so their cases are skipped there: `TEST_CASE("..." * doctest::skip(on_device))`.
#pragma once

#include <Kokkos_Core.hpp>

inline constexpr bool on_device =
    !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Kokkos::DefaultExecutionSpace::memory_space>::accessible;
