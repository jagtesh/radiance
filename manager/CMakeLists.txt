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

# The systemd unit for this checkout and build (deploy/manager/radiance-manager.service.in), and
# `ninja -C build install-service` to install and enable it (deploy/manager/install-service.sh;
# never restarts). Not part of `all`, and not `install`: cmake --install is the plugin SDK.
set(RAD_SOURCE_DIR ${CMAKE_SOURCE_DIR})
set(RAD_BINARY_DIR ${CMAKE_BINARY_DIR})
set(RAD_ROCM_BIN_PATH "")
if(RAD_HIPCC)
  get_filename_component(_rocm_bin ${RAD_HIPCC} DIRECTORY)
  set(RAD_ROCM_BIN_PATH "${_rocm_bin}:")   # rocm-smi for anyone who reads the card from a worker
endif()
configure_file(${CMAKE_SOURCE_DIR}/deploy/manager/radiance-manager.service.in
               ${CMAKE_BINARY_DIR}/deploy/radiance-manager.service @ONLY)
add_custom_target(install-service
  COMMAND ${CMAKE_SOURCE_DIR}/deploy/manager/install-service.sh
          ${CMAKE_BINARY_DIR}/deploy/radiance-manager.service ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}
  DEPENDS radiance_manager
  COMMENT "install-service: radiance-manager.service"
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
