/* manager_protocol.h -- the contract between radiance manager (manager/, Rust) and the radiance
 * engine it starts as workers (docs/MANAGER.md §2.1).
 *
 * The one versioned place for what the two binaries must agree on: the worker command line the
 * manager writes, the descriptors it passes, the worker routes it calls, and the layout of the
 * hot cache's save header (core/mempress/kvsave.cpp's FileHeader) that the manager reads itself.
 *
 * Both sides check it:
 *   - the engine: static_asserts in core/mempress/kvsave.cpp (the header layout), and
 *     tests/manager_protocol_test.cpp (the flags exist, the checksum vectors);
 *   - the manager: manager/src/protocol.rs mirrors every value below by hand, and its test
 *     (`cargo test protocol`) parses this file and fails on any difference.
 * At startup the manager runs `radiance --protocol-version` and refuses to start workers whose
 * build answers anything but RAD_MANAGER_PROTOCOL_VERSION.
 *
 * Bump RAD_MANAGER_PROTOCOL_VERSION on any change below, in both files. Plain #defines only: the
 * Rust test reads `#define NAME VALUE` lines. */
#pragma once

#define RAD_MANAGER_PROTOCOL_VERSION 1

/* ---- the worker command line (every one an engine option in core/config.cpp) */
#define RAD_MANAGER_FLAG_CONFIG          "--config"
#define RAD_MANAGER_FLAG_SERVED          "--served-model-name"
#define RAD_MANAGER_FLAG_HOST            "--host"
#define RAD_MANAGER_FLAG_PORT            "--port"
#define RAD_MANAGER_FLAG_SAVE_FD         "--mem-kv-save-fd"
#define RAD_MANAGER_FLAG_ADOPT_FD        "--mem-kv-adopt-fd"
#define RAD_MANAGER_FLAG_SAVE_FD_CAP_MIB "--mem-kv-save-fd-cap-mib"
#define RAD_MANAGER_FLAG_PRINT_CONFIG    "--print-config"
#define RAD_MANAGER_FLAG_PROTOCOL        "--protocol-version"

/* ---- descriptors a worker inherits (the hot cache, docs/MANAGER.md §7) */
#define RAD_MANAGER_FD_ADOPT 3
#define RAD_MANAGER_FD_SAVE  4
/* One end of a unix socketpair. Protocol 1: before it saves into RAD_MANAGER_FD_SAVE, a worker
 * makes sure the manager that will keep the file is alive. The manager writes STOP before it sends
 * SIGTERM; otherwise the worker writes ASK and the manager answers ALIVE. Without one of the two
 * within a second (a crashed or dying manager), the save goes to the directories. Reserved for
 * phase 3's event stream and descriptor passing (docs/MANAGER.md §12). */
#define RAD_MANAGER_FD_CONTROL  5
#define RAD_MANAGER_STOP_BYTE   "T"
#define RAD_MANAGER_ASK_BYTE    "Q"
#define RAD_MANAGER_ALIVE_BYTE  "A"

/* ---- worker routes the manager calls itself */
#define RAD_MANAGER_ROUTE_HEALTH "/health"
/* Never proxied: the workers' loopback control endpoints. */
#define RAD_MANAGER_ROUTE_ADMIN_PREFIX "/admin/"

/* ---- the save header (kvsave.cpp FileHeader, little-endian, version 1) */
#define RAD_KVSAVE_MAGIC              "RADKVSAV"
#define RAD_KVSAVE_VERSION            1
#define RAD_KVSAVE_HEADER_BYTES       4096
#define RAD_KVSAVE_OFF_VERSION        8
#define RAD_KVSAVE_OFF_HEADER_BYTES   12
#define RAD_KVSAVE_OFF_CREATED_NS     16
#define RAD_KVSAVE_OFF_PID            24
#define RAD_KVSAVE_OFF_SERVED         32
#define RAD_KVSAVE_LEN_SERVED         256
#define RAD_KVSAVE_OFF_BLOCK_TOKENS   432
#define RAD_KVSAVE_OFF_N_ENTRIES      448
#define RAD_KVSAVE_OFF_N_SNAPS        456
#define RAD_KVSAVE_OFF_INDEX_OFF      464
#define RAD_KVSAVE_OFF_INDEX_BYTES    472
#define RAD_KVSAVE_OFF_DATA_BYTES     488
#define RAD_KVSAVE_OFF_HEADER_SUM     4088
/* kvsave_sum over bytes b[i] = (i * 7 + 3) & 0xff, for n = 1000, 0 and 37. */
#define RAD_KVSAVE_SUM_VECTOR_1000    0x18dcf0b5a2d60e05ull
#define RAD_KVSAVE_SUM_VECTOR_0       0xeffa35017849ae85ull
#define RAD_KVSAVE_SUM_VECTOR_37      0xc92c6a20dd97f670ull
