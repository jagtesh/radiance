/* gen/lora_profiles.h -- a generator's named LoRA stacks and LoRA files, re-read when they change.
 *
 * A Krea-style model takes `lora_profile` by name. The stacks, and the files the LoRAs they name
 * are, come from lora.conf (gen/lora_conf.h). The engine used to read them once at start, so a new
 * profile needed a restart. A source re-reads them when a watched file's modification time or size
 * changes (looked at no more than once a `look_every`, on a request), checks the new set (every
 * LoRA there, the default profile kept) and serves it; a set that does not load or check is logged
 * once and the last good one is kept. radiance manager reads the same file to publish one route per
 * profile (routes.toml).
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

/* What a model serves: its profiles, and the files of the LoRAs lora.conf names. */
struct LoraSet {
    LoraStacks stacks;
    std::map<std::string, std::string> files;
};

class LoraProfileSource {
public:
    using Load = std::function<LoraSet()>;
    /* "" when the set can be served, else why not (a LoRA that is not there). */
    using Check = std::function<std::string(const LoraSet&)>;
    /* Loads and checks the first set now: throws std::runtime_error when it cannot be served. */
    LoraProfileSource(Load load, std::vector<std::string> watch, std::string default_profile, Check check,
                      std::chrono::milliseconds look_every = std::chrono::seconds(1));
    /* Called once for each reason a changed set is refused (after the warning), under the source's
     * lock: the engine's stop when --lora-conf-errors is exit. */
    void on_refused(std::function<void(const std::string& why)> f) { on_refused_ = std::move(f); }
    /* The current set: re-read first if a watched file changed. Never null. */
    std::shared_ptr<const LoraSet> current();

private:
    std::vector<std::pair<int64_t, int64_t>> stamp() const;
    std::string why_not(const LoraSet& s) const;
    Load load_;
    std::vector<std::string> watch_;
    std::string default_;
    Check check_;
    std::chrono::milliseconds look_every_;
    std::mutex mu_;
    std::shared_ptr<const LoraSet> set_;
    std::vector<std::pair<int64_t, int64_t>> seen_;
    std::function<void(const std::string&)> on_refused_;
    std::string refused_;   /* why the last read was refused; empty when it was taken. Retried at every look */
    std::chrono::steady_clock::time_point next_look_{};
};

}  /* namespace rad::gen */
