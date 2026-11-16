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

#define RAD_MANAGER_PROTOCOL_VERSION 10

/* ---- the worker command line (every one an engine option in core/config.cpp) */
#define RAD_MANAGER_FLAG_CONFIG          "--config"
#define RAD_MANAGER_FLAG_SERVED          "--served-model-name"
#define RAD_MANAGER_FLAG_HOST            "--host"
#define RAD_MANAGER_FLAG_PORT            "--port"
#define RAD_MANAGER_FLAG_HOT_CACHE       "--mem-kv-hot-cache"
#define RAD_MANAGER_FLAG_ADOPT_CHUNKS    "--mem-kv-adopt-chunks"
#define RAD_MANAGER_FLAG_CHUNK_MIB       "--mem-kv-chunk-mib"
/* On every worker: it was started by radiance manager, and RAD_MANAGER_FD_CONTROL is its control
 * socket. Without it an engine was started by hand and runs alone. */
#define RAD_MANAGER_FLAG_MANAGER_LINK    "--manager-link"
/* The VRAM a worker leaves unclaimed when it sizes itself: the manager's mem-vram-reserve-mib. */
#define RAD_MANAGER_FLAG_VRAM_RESERVE    "--vram-reserve-mib"
#define RAD_MANAGER_FLAG_PRINT_CONFIG    "--print-config"
#define RAD_MANAGER_FLAG_PROTOCOL        "--protocol-version"

/* ---- the hot cache (docs/MANAGER.md §7): the manager's host-RAM pool of pre-faulted memory
 * files, all RAD_MANAGER_FLAG_CHUNK_MIB long. A save is one logical file laid across a list of
 * chunks in order: logical offset L is chunk L / chunk_bytes at L % chunk_bytes. */
/* The chunks of the model's last save, inherited at start as descriptors CHUNK0, CHUNK0 + 1, ...
 * (RAD_MANAGER_FLAG_ADOPT_CHUNKS says how many). */
#define RAD_MANAGER_FD_CHUNK0 10
/* One end of a unix stream socketpair: requests from the worker, answered in order, and orders
 * from the manager, each a line; descriptors travel with the line that names them (SCM_RIGHTS).
 *   worker  -> manager  "ASK <id> <purpose> <bytes>\n"
 *   manager -> worker   "ALIVE <id> <n> <chunk_bytes>\n" with n chunks (n <= MAX_CHUNKS)
 *       purpose kv:     the save at exit; all or nothing. n = 0: no room, save to the directories.
 *       purpose layers: a RAM copy of parked weight layers; as many as the pool holds now (maybe 0).
 *       purpose host:   room for a pinned host allocation of <bytes> the engine is about to make;
 *                       the manager frees host RAM first (layer copies, free chunks, stopped
 *                       models' saved KV), then answers n = 0. Advisory: no answer, it allocates.
 *   manager -> worker   "RECLAIM <id> <purpose>\n": give every chunk of that purpose back now
 *   worker  -> manager  "RECLAIMED <id> <bytes>\n": unpinned, unmapped and closed
 * No answer to ASK within a second (a crashed or dying manager): save to the directories.
 * A claim for VRAM goes to the manager, the only arbiter (docs/MANAGER.md §14):
 *   worker  -> manager  "CLAIM <claim-id> <bytes> <why>\n"
 *   manager -> worker   "GRANT <claim-id> <bytes> <rounds> <exits> <freed> <why>\n" or "REFUSE <claim-id> <shortfall> <why>\n"
 *   worker  -> manager  "DONE <claim-id>\n" once the granted memory is committed
 * The manager carries a plan out with orders to the engines (POST /admin/mem/park, /admin/mem/exit
 * on their loopback ports). Events: "EVENT extents <json>\n".
 * Pressure (protocol 10): the manager measures the card against its own thresholds and tells every
 * worker the level, at the handshake and on every change; an engine holds no threshold:
 *   manager -> worker   "PRESSURE vram <none|low|high|critical>\n"
 * The host store on the pool (protocol 6, --mem-host-store-pool): "ASK <id> store <bytes>" gives one
 * chunk at a time; the worker maps slices of it as pinned host-store segments and hands a wholly
 * free chunk back with "GIVE store <n>\n" and its n descriptors attached (the manager knows them by
 * inode). "RECLAIM <id> store" asks for the free segments back (they come as GIVE lines, then
 * RECLAIMED).
 * Manager-owned VRAM (protocol 9, --mem-vram-blocks, the manager's vram-blocks): the worker cuts
 * its pool into blocks (one a park group) and asks "ASK <id> vram/<key>/<first>/<n1,n2,...>
 * <granule>": blocks <first>.. of the key, their sizes in granules (at most MAX_CHUNKS a message,
 * MAX_VRAM_BLOCKS a key). "ALIVE <id> <n> <granule|filled>" comes with n dma-buf descriptors, one
 * VRAM block each, which the worker maps whole; the low bit says the key already holds its
 * contents. "FILLED <key>\n" once the worker wrote them all; "UNMAPPED <key> <a-b,c,...>\n" (block
 * indices) after it unmapped and flushed those blocks: the manager releases them.
 * (Protocol 7 gave one block a granule: a worker ran out of descriptors at 2 GiB. Protocol 8 mapped
 * a block a granule at a time by offset, which the runtime accepts and ignores.) */
#define RAD_MANAGER_FD_CONTROL    5
#define RAD_MANAGER_ASK           "ASK"
#define RAD_MANAGER_ALIVE         "ALIVE"
#define RAD_MANAGER_RECLAIM       "RECLAIM"
#define RAD_MANAGER_RECLAIMED     "RECLAIMED"
#define RAD_MANAGER_CLAIM         "CLAIM"
#define RAD_MANAGER_GRANT         "GRANT"
#define RAD_MANAGER_REFUSE        "REFUSE"
#define RAD_MANAGER_DONE          "DONE"
#define RAD_MANAGER_GIVE          "GIVE"
#define RAD_MANAGER_FILLED        "FILLED"
#define RAD_MANAGER_UNMAPPED      "UNMAPPED"
#define RAD_MANAGER_PRESSURE      "PRESSURE"
#define RAD_MANAGER_PURPOSE_KV    "kv"
#define RAD_MANAGER_PURPOSE_LAYERS "layers"
#define RAD_MANAGER_PURPOSE_HOST  "host"
#define RAD_MANAGER_PURPOSE_STORE "store"
#define RAD_MANAGER_MAX_CHUNKS    250
#define RAD_MANAGER_MAX_VRAM_BLOCKS 500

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
