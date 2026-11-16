/* mevents.h -- the engine's half of the lines on radiance manager's control socket
 * (core/manager_protocol.h, docs/MANAGER.md §2.1): what it writes (EVENT extents, CLAIM, DONE) and
 * how it reads what the manager answers (GRANT, REFUSE, PRESSURE). One place, pure functions, so
 * the golden test (tests/manager_protocol_test.cpp against tests/data/protocol/golden.json, which
 * the manager's tests read too) holds both binaries to the same text. */
#pragma once
#include "mempress/types.h"

#include <cstdint>

#include <string>
#include <vector>

namespace rad::mp {

/* This engine's view: every extent, parkable or not (the manager's policy filters). */
std::string mev_extents(const std::string& model, int in_flight, uint64_t last_active_ns, int64_t committed,
                        uint64_t engine_epoch, const std::vector<Extent>& extents);

/* CLAIM or CLAIM_REQUEST <id> <bytes> <why>: request-owned claims expire with HTTP demand. */
std::string mline_claim(const std::string& id, int64_t bytes, const std::string& why, bool request_bound = false);
/* "DONE <id>\n": the granted memory is committed. */
std::string mline_done(const std::string& id);

/* The manager's answer to a claim: "GRANT <id> <bytes> <rounds> <exits> <freed> <why>" or
 * "REFUSE <id> <shortfall> <why>". False when the line is neither. */
struct ClaimAnswer {
    bool        granted = false;
    std::string id;
    int64_t     bytes = 0;       /* GRANT */
    int         rounds = 0, exits = 0;
    int64_t     freed = 0;
    int64_t     shortfall = 0;   /* REFUSE */
    std::string why;
};
bool mparse_claim_answer(const std::string& line, ClaimAnswer* out);

/* "PRESSURE <tier> <level>": the manager's pressure level for a tier. False when it is not one. */
bool mparse_pressure(const std::string& line, std::string* tier, std::string* level);

}  /* namespace rad::mp */
