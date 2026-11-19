/* gen/lora_profiles.cpp -- see lora_profiles.h. */
#include "lora_profiles.h"
#include "qwen_pipeline.h"
#include "rad_internal.h"

#include <exception>
#include <sys/stat.h>

namespace rad::gen {
namespace {

void stat_of(const std::string& path, int64_t* ns, int64_t* size) {
    struct stat sb{};
    if (path.empty() || ::stat(path.c_str(), &sb) != 0) { *ns = -1; *size = -1; return; }
    *ns = (int64_t)sb.st_mtim.tv_sec * 1000000000 + sb.st_mtim.tv_nsec;
    *size = (int64_t)sb.st_size;
}

}  /* namespace */

LoraProfileSource::LoraProfileSource(std::string aux_config, LoraStacks initial, std::string default_profile,
                                     Check check, std::chrono::milliseconds look_every)
    : aux_(std::move(aux_config)), default_(std::move(default_profile)), check_(std::move(check)),
      look_every_(look_every), stacks_(std::make_shared<const LoraStacks>(std::move(initial))) {
    seen_ = stamp();
    next_look_ = std::chrono::steady_clock::now() + look_every_;
}

LoraProfileSource::Stamp LoraProfileSource::stamp() const {
    Stamp s;
    stat_of(aux_, &s.aux_ns, &s.aux_size);
    std::string file;
    try { file = qwen::lora_profiles_file(aux_); } catch (const std::exception&) {}
    stat_of(file, &s.file_ns, &s.file_size);
    return s;
}

std::shared_ptr<const LoraStacks> LoraProfileSource::current() {
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    if (now < next_look_) return stacks_;
    next_look_ = now + look_every_;
    const Stamp s = stamp();
    if (s == seen_) return stacks_;
    seen_ = s;   /* a set that fails is reported once, until the files change again */
    try {
        auto next = qwen::load_settings(aux_).lora_profiles;
        std::string why;
        if (!default_.empty() && !next.count(default_)) why = "it has no default profile '" + default_ + "'";
        else if (check_) why = check_(next);
        if (!why.empty()) {
            RAD_WARN("lora: profiles in %s changed, but %s; still serving the previous %zu profiles", aux_.c_str(),
                     why.c_str(), stacks_->size());
            return stacks_;
        }
        RAD_INFO("lora: profiles re-read from %s: %zu (were %zu)", aux_.c_str(), next.size(), stacks_->size());
        stacks_ = std::make_shared<const LoraStacks>(std::move(next));
    } catch (const std::exception& e) {
        RAD_WARN("lora: profiles in %s changed, but do not load (%s); still serving the previous %zu profiles",
                 aux_.c_str(), e.what(), stacks_->size());
    }
    return stacks_;
}

}  /* namespace rad::gen */
