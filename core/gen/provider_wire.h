/* Native codec for qwen_remote_encoder/wire.py. All tensor storage is owned.
 * The SSH VAE adds an outer uint64 frame; HTTP carries this payload directly. */
#pragma once
#include <nlohmann/json.hpp>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace rad::gen::provider {
struct Tensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};
struct Message {
    nlohmann::json metadata = nlohmann::json::object();
    std::map<std::string, Tensor> tensors;
};
struct Limits {
    uint64_t payload_bytes = 256ull << 20;
    uint64_t header_bytes = 1ull << 20;
    uint64_t tensors = 256;
    uint64_t rank = 8;
};
/* Throws std::invalid_argument for malformed/unrepresentable input, before allocation
 * from untrusted dimensions. No conversion of dtype, layout or normalization. */
std::vector<uint8_t> pack(const Message&, const Limits& = {});
Message unpack(const std::vector<uint8_t>&, const Limits& = {});
}
