/* gen/lora_profiles.h -- a generator's named LoRA stacks, re-read when their files change.
 *
 * A Krea-style model takes `lora_profile` by name; the names and stacks come from its auxiliary
 * settings (image-aux-config) and the `lora_profiles_file` they name (deploy/lora-profiles/). The
 * engine used to read them once at start, so a new profile needed a restart. A source re-reads them
 * when either file's modification time or size changes (looked at no more than once a second, on a
 * request), checks the new set (every adapter in the LoRA library, the default profile still
 * there) and serves it; a set that does not load or check is logged once and the last good one is
 * kept. radiance manager reads the same files to publish one route per profile
 * (deploy/manager/routes.toml).
 */
#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace rad::gen {

using LoraStacks = std::map<std::string, std::vector<std::pair<std::string, double>>>;

class LoraProfileSource {
public:
    /* "" when the stacks can be served, else why not (an adapter the library lacks). */
    using Check = std::function<std::string(const LoraStacks&)>;
    LoraProfileSource(std::string aux_config, LoraStacks initial, std::string default_profile, Check check,
                      std::chrono::milliseconds look_every = std::chrono::seconds(1));
    /* The current stacks: re-read first if the files changed. Never null. */
    std::shared_ptr<const LoraStacks> current();

private:
    struct Stamp {
        int64_t aux_ns = -1, aux_size = -1, file_ns = -1, file_size = -1;
        bool operator==(const Stamp&) const = default;
    };
    Stamp stamp() const;
    std::string aux_, default_;
    Check check_;
    std::chrono::milliseconds look_every_;
    std::mutex mu_;
    std::shared_ptr<const LoraStacks> stacks_;
    Stamp seen_;
    std::chrono::steady_clock::time_point next_look_{};
};

}  /* namespace rad::gen */
