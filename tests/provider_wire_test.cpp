#include "rad_test.h"
#include "gen/provider_wire.h"
#include <stdexcept>
using namespace rad::gen::provider;
namespace {
template<class F> void rejects(F f) {
    bool failed = false;
    try { f(); } catch (const std::invalid_argument&) { failed = true; }
    CHECK(failed);
}
Message sample() {
    Message m;
    m.metadata = {{"prompt","test"},{"images",{nullptr}},{"keep_vision",false}};
    m.tensors["image_0"] = {"BF16",{1,2,2,3},std::vector<uint8_t>(24,42)};
    return m;
}
}
TEST(provider_wire_roundtrip_owns_storage) {
    auto input = sample();
    auto blob = pack(input);
    auto result = unpack(blob);
    blob.clear();
    CHECK(result.metadata == input.metadata);
    CHECK(result.tensors.at("image_0").data == input.tensors.at("image_0").data);
    CHECK(result.tensors.at("image_0").shape == input.tensors.at("image_0").shape);
}
TEST(provider_wire_rejects_truncation_and_length_bombs) {
    auto b = pack(sample());
    for (size_t i = 0; i < b.size(); ++i) {
        auto truncated = std::vector<uint8_t>(b.begin(),b.begin()+i);
        rejects([&]{ unpack(truncated); });
    }
    b[0] = 255; b[7] = 255;
    rejects([&]{ unpack(b); });
}
TEST(provider_wire_validates_shapes_and_budgets) {
    auto m = sample();
    m.tensors.at("image_0").shape = {UINT64_MAX,UINT64_MAX};
    rejects([&]{ pack(m); });
    m = sample(); m.tensors.at("image_0").dtype = "unknown";
    rejects([&]{ pack(m); });
    Limits small; small.payload_bytes = 16;
    rejects([&]{ pack(sample(),small); });
    auto b = pack(sample()); b.push_back(0);
    rejects([&]{ unpack(b); });
}
TEST(provider_wire_supports_empty_tensor_and_scalar) {
    Message m;
    m.tensors["empty"] = {"F32",{0,UINT64_MAX},{}};
    m.tensors["scalar"] = {"I64",{},std::vector<uint8_t>(8)};
    auto out = unpack(pack(m));
    CHECK(out.tensors.at("empty").data.empty());
    CHECK(out.tensors.at("scalar").data.size() == 8);
}
RAD_TEST_MAIN()
