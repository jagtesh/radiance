#pragma once
#include "adapter.h"
#include "config.h"
namespace rad {
class Builder;
namespace lora {
int declare_mix_loras(Builder&, const LoraConfig&, std::string* err);
bool has_mix_loras(const KeyMap&, const std::vector<Strength>&, const std::vector<LoraMixPool>&);
// Pure host delta materialization; base weights are never modified.
int mix_lora_delta(const KeyMap&, const std::vector<Strength>&, const std::string& module,
                   int64_t width, std::vector<float>*, bool* active, std::string* err);
int copy_mix_loras(Program&, const KeyMap&, int slot, const std::vector<Strength>&, RadStream,
                   std::string* err);
}
}
