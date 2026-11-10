#include "provider_wire.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace rad::gen::provider {
namespace {
using json = nlohmann::json;
[[noreturn]] void bad(const char* why) { throw std::invalid_argument(why); }
uint64_t integer(const json& j) {
    if (!j.is_number_unsigned() && !(j.is_number_integer() && j.get<int64_t>() >= 0))
        bad("wire: expected nonnegative integer");
    return j.get<uint64_t>();
}
uint64_t read64(const uint8_t* p) {
    uint64_t n = 0;
    for (unsigned i = 0; i < 8; ++i) n |= uint64_t(p[i]) << (8 * i);
    return n;
}
void append64(std::vector<uint8_t>& b, uint64_t n) {
    for (unsigned i = 0; i < 8; ++i) b.push_back(uint8_t(n >> (8 * i)));
}
uint64_t bytes(const Tensor& t, const Limits& l) {
    static const std::map<std::string, unsigned> widths = {
        {"BOOL",1},{"U8",1},{"I8",1},{"I16",2},{"U16",2},{"F16",2},{"BF16",2},
        {"F32",4},{"I32",4},{"U32",4},{"F64",8},{"I64",8},{"U64",8}};
    auto it = widths.find(t.dtype);
    if (it == widths.end()) bad("wire: unsupported dtype");
    if (t.shape.size() > l.rank) bad("wire: tensor rank exceeds budget");
    uint64_t n = it->second;
    if (std::find(t.shape.begin(), t.shape.end(), 0) != t.shape.end()) return 0;
    for (auto d : t.shape) {
        if (d > l.payload_bytes / n) bad("wire: tensor shape exceeds budget");
        n *= d;
    }
    return n;
}
json parse(const uint8_t* p, size_t n) {
    // Duplicate JSON keys must not silently overwrite tensor descriptors.
    std::vector<std::vector<std::string>> keys;
    auto cb = [&](int, json::parse_event_t event, json& value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::key) {
            const auto k = value.get<std::string>();
            auto& seen = keys.back();
            if (std::find(seen.begin(), seen.end(), k) != seen.end()) bad("wire: duplicate JSON key");
            seen.push_back(k);
        }
        if (event == json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    try { return json::parse(p, p + n, cb); }
    catch (const json::exception&) { bad("wire: invalid JSON header"); }
}
}
std::vector<uint8_t> pack(const Message& m, const Limits& l) {
    if (!m.metadata.is_object()) bad("wire: metadata must be an object");
    if (m.tensors.size() > l.tensors) bad("wire: too many tensors");
    json header = json::object();
    uint64_t offset = 0;
    for (const auto& [name, t] : m.tensors) {
        if (name == "__metadata__" || name.empty()) bad("wire: reserved tensor name");
        auto n = bytes(t, l);
        if (n != t.data.size() || n > l.payload_bytes - offset) bad("wire: tensor byte length mismatch");
        header[name] = {{"dtype",t.dtype},{"shape",t.shape},{"data_offsets",{offset,offset+n}}};
        offset += n;
    }
    auto h = header.dump();
    h.append((8 - h.size() % 8) % 8, ' ');
    auto meta = m.metadata.dump();
    if (h.size() > l.header_bytes || meta.size() > l.header_bytes) bad("wire: header exceeds budget");
    if (l.payload_bytes < 16 || h.size() > l.payload_bytes - 16 ||
        meta.size() > l.payload_bytes - 16 - h.size() ||
        offset > l.payload_bytes - 16 - h.size() - meta.size()) bad("wire: payload exceeds budget");
    std::vector<uint8_t> out;
    out.reserve(16 + meta.size() + h.size() + offset);
    append64(out, meta.size()); out.insert(out.end(), meta.begin(), meta.end());
    append64(out, h.size()); out.insert(out.end(), h.begin(), h.end());
    for (const auto& [name,t] : m.tensors) out.insert(out.end(), t.data.begin(), t.data.end());
    return out;
}
Message unpack(const std::vector<uint8_t>& b, const Limits& l) {
    if (b.size() > l.payload_bytes || b.size() < 16) bad("wire: invalid payload length");
    auto mn = read64(b.data());
    if (mn > l.header_bytes || mn > b.size() - 16) bad("wire: invalid metadata length");
    Message m;
    m.metadata = parse(b.data()+8, mn);
    if (!m.metadata.is_object()) bad("wire: metadata must be an object");
    size_t base = 8 + size_t(mn);
    auto hn = read64(b.data()+base);
    base += 8;
    if (hn > l.header_bytes || hn > b.size()-base) bad("wire: invalid tensor header length");
    auto h = parse(b.data()+base, hn);
    base += size_t(hn);
    if (!h.is_object() || h.size() > l.tensors) bad("wire: invalid tensor header");
    struct Span { uint64_t a,b; std::string name; Tensor t; };
    std::vector<Span> spans;
    try {
        for (auto it = h.begin(); it != h.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            Tensor t;
            t.dtype = v.at("dtype").get<std::string>();
            const auto& shape = v.at("shape");
            if (!shape.is_array() || shape.size() > l.rank) bad("wire: invalid shape");
            for (const auto& d : shape) t.shape.push_back(integer(d));
            const auto& offsets = v.at("data_offsets");
            if (!offsets.is_array() || offsets.size() != 2) bad("wire: invalid offsets");
            auto a = integer(offsets[0]), z = integer(offsets[1]);
            if (a > z || z > b.size()-base || z-a != bytes(t,l)) bad("wire: invalid tensor span");
            spans.push_back({a,z,it.key(),std::move(t)});
        }
    } catch (const json::exception&) { bad("wire: malformed tensor descriptor"); }
    std::sort(spans.begin(), spans.end(), [](const Span& a,const Span& b) {
        return a.a < b.a || (a.a == b.a && a.b < b.b);
    });
    uint64_t end = 0;
    for (const auto& s : spans) {
        if (s.a != end) bad("wire: overlapping or noncontiguous tensor data");
        end = s.b;
    }
    if (end != b.size()-base) bad("wire: unclaimed tensor data");
    for (auto& s : spans) {
        s.t.data.assign(b.begin()+base+s.a, b.begin()+base+s.b);
        m.tensors.emplace(std::move(s.name),std::move(s.t));
    }
    return m;
}
}
