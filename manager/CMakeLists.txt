# radiance manager (docs/MANAGER.md): a Rust crate, built by cargo from the same tree and the same
# `ninja -C build` as the engine, into build/bin/radiance-manager beside build/bin/radiance.
#
# cargo runs on every build (a no-op takes a fraction of a second) with --locked, so the pinned
# Cargo.lock is what is built, and its output is renamed into place: a running manager keeps its
# old file (a copy over a running executable fails with ETXTBSY).
find_program(RAD_CARGO cargo HINTS $ENV{HOME}/.cargo/bin /root/.cargo/bin)
if(NOT RAD_CARGO)
  message(WARNING "radiance: cargo not found; build/bin/radiance-manager is not built (docs/MANAGER.md)")
  return()
endif()
message(STATUS "radiance: manager through ${RAD_CARGO}")
set(RAD_CARGO_TARGET ${CMAKE_BINARY_DIR}/cargo)
# The host CPU, as for the engine (CMakeLists.txt, RAD_HOST_ARCH): rustc's target-cpu takes the
# same names (native, x86-64-v3, ...). The tests get the same flags, so cargo reuses one build.
set(RAD_CARGO_ENV CARGO_TARGET_DIR=${RAD_CARGO_TARGET})
if(RAD_HOST_ARCH)
  list(APPEND RAD_CARGO_ENV "RUSTFLAGS=-C target-cpu=${RAD_HOST_ARCH}")
endif()
set(RAD_MANAGER_OUT ${RAD_CARGO_TARGET}/release/radiance-manager)
add_custom_target(radiance_manager ALL
  COMMAND ${CMAKE_COMMAND} -E env ${RAD_CARGO_ENV}
          ${RAD_CARGO} build --locked --release --quiet
          --manifest-path ${CMAKE_SOURCE_DIR}/manager/Cargo.toml --bin radiance-manager
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bin
  COMMAND ${CMAKE_COMMAND} -E copy ${RAD_MANAGER_OUT} ${CMAKE_BINARY_DIR}/bin/radiance-manager.tmp
  COMMAND ${CMAKE_COMMAND} -E rename ${CMAKE_BINARY_DIR}/bin/radiance-manager.tmp ${CMAKE_BINARY_DIR}/bin/radiance-manager
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/manager
  COMMENT "cargo: radiance-manager"
  USES_TERMINAL
  VERBATIM)

# Its tests (unit, and the integration tests with fake workers) as one ctest entry. They start
# processes on loopback ports and need no card.
if(RAD_BUILD_TESTS)
  add_test(NAME manager_cargo_test
           COMMAND ${CMAKE_COMMAND} -E env ${RAD_CARGO_ENV}
                   ${RAD_CARGO} test --workspace --locked --quiet --manifest-path ${CMAKE_SOURCE_DIR}/manager/Cargo.toml)
  set_tests_properties(manager_cargo_test PROPERTIES LABELS "unit;fast" TIMEOUT 600 RUN_SERIAL TRUE)
endif()
