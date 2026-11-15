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

#define RAD_MANAGER_PROTOCOL_VERSION 2

/* ---- the worker command line (every one an engine option in core/config.cpp) */
#define RAD_MANAGER_FLAG_CONFIG          "--config"
#define RAD_MANAGER_FLAG_SERVED          "--served-model-name"
#define RAD_MANAGER_FLAG_HOST            "--host"
#define RAD_MANAGER_FLAG_PORT            "--port"
#define RAD_MANAGER_FLAG_HOT_CACHE       "--mem-kv-hot-cache"
#define RAD_MANAGER_FLAG_ADOPT_CHUNKS    "--mem-kv-adopt-chunks"
#define RAD_MANAGER_FLAG_CHUNK_MIB       "--mem-kv-chunk-mib"
#define RAD_MANAGER_FLAG_PRINT_CONFIG    "--print-config"
#define RAD_MANAGER_FLAG_PROTOCOL        "--protocol-version"

/* ---- the hot cache (docs/MANAGER.md §7): the manager's host-RAM pool of pre-faulted memory
 * files, all RAD_MANAGER_FLAG_CHUNK_MIB long. A save is one logical file laid across a list of
 * chunks in order: logical offset L is chunk L / chunk_bytes at L % chunk_bytes. */
/* The chunks of the model's last save, inherited at start as descriptors CHUNK0, CHUNK0 + 1, ...
 * (RAD_MANAGER_FLAG_ADOPT_CHUNKS says how many). */
#define RAD_MANAGER_FD_CHUNK0 10
/* One end of a unix stream socketpair. Before a save, the worker asks for room and gets chunks:
 *   worker  -> manager  "ASK <bytes>\n"
 *   manager -> worker   "ALIVE <n> <chunk_bytes>\n" with n chunk descriptors (SCM_RIGHTS, n <= 250)
 * n = 0: no room in the pool, save to the directories. No answer within a second (a crashed or
 * dying manager): save to the directories. The worker writes its save across the n chunks in
 * order; the manager reads the header from the first and keeps the chunks the save fills. */
#define RAD_MANAGER_FD_CONTROL  5
#define RAD_MANAGER_ASK         "ASK"
#define RAD_MANAGER_ALIVE       "ALIVE"
#define RAD_MANAGER_MAX_CHUNKS  250

/* ---- worker routes the manager calls itself */
#define RAD_MANAGER_ROUTE_HEALTH "/health"
/* Never proxied: the workers' loopback control endpoints. */
#define RAD_MANAGER_ROUTE_ADMIN_PREFIX "/admin/"

/* ---- the save header (kvsave.cpp FileHeader, little-endian, version 1), at logical offset 0 */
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
