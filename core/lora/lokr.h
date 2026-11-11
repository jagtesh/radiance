#pragma once
#include "adapter.h"
#include "config.h"

namespace rad {
class Builder;
namespace lora {
// Full-factor LoKr keeps its Kronecker factors; it never enters rank truncation.
int declare_full_lokr(Builder&, const LoraConfig&, const std::vector<Site>&, int64_t rows,
                      std::string* err);
int declare_lokr_site(Builder&, const Site&, uint32_t a_dtype, uint32_t y_dtype,
                      int64_t group, int64_t lo, int64_t hi, LoraIssueSite*, std::string* err);
int validate_full_lokr(const Program&, const std::vector<Strength>&, std::string* err);
int copy_full_lokr(Program&, int slot, const std::vector<Strength>&, RadStream, std::string* err);
}
}
