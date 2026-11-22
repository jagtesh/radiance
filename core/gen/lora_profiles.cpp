/* gen/lora_profiles.cpp -- see lora_profiles.h. */
#include "lora_profiles.h"
#include "rad_internal.h"

#include <exception>
#include <stdexcept>
#include <sys/stat.h>

namespace rad::gen {

LoraProfileSource::LoraProfileSource(Load load, std::vector<std::string> watch, std::string default_profile,
                                     Check check, std::chrono::milliseconds look_every)
    : load_(std::move(load)), watch_(std::move(watch)), default_(std::move(default_profile)),
      check_(std::move(check)), look_every_(look_every) {
    seen_ = stamp();
    auto first = std::make_shared<LoraSet>(load_());
    const std::string why = why_not(*first);
    if (!why.empty()) throw std::runtime_error(why);
    set_ = std::move(first);
    next_look_ = std::chrono::steady_clock::now() + look_every_;
}

std::vector<std::pair<int64_t, int64_t>> LoraProfileSource::stamp() const {
    std::vector<std::pair<int64_t, int64_t>> out;
    for (const auto& p : watch_) {
        struct stat sb{};
        if (::stat(p.c_str(), &sb) != 0) out.emplace_back(-1, -1);
        else out.emplace_back((int64_t)sb.st_mtim.tv_sec * 1000000000 + sb.st_mtim.tv_nsec, (int64_t)sb.st_size);
    }
    return out;
}

std::string LoraProfileSource::why_not(const LoraSet& s) const {
    if (!default_.empty() && !s.stacks.count(default_)) return "it has no default profile '" + default_ + "'";
    return check_ ? check_(s) : std::string();
}

std::shared_ptr<const LoraSet> LoraProfileSource::current() {
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    if (now < next_look_) return set_;
    next_look_ = now + look_every_;
    /* A refused set is read again at every look, not only when the settings file changes: what
     * it lacked may be a LoRA's file, which arrives without the settings changing. The reason is
     * reported once. */
    auto s = stamp();
    if (s == seen_ && refused_.empty()) return set_;
    seen_ = std::move(s);
    const std::string what = watch_.empty() ? std::string("the LoRA settings") : watch_.front();
    std::string why;
    try {
        auto next = std::make_shared<LoraSet>(load_());
        why = why_not(*next);
        if (why.empty()) {
            RAD_INFO("lora: %s re-read: %zu profiles, %zu named LoRAs (were %zu, %zu)", what.c_str(), next->stacks.size(),
                     next->files.size(), set_->stacks.size(), set_->files.size());
            set_ = std::move(next);
        }
    } catch (const std::exception& e) {
        why = std::string("does not load (") + e.what() + ")";
    }
    if (!why.empty() && why != refused_) {
        RAD_WARN("lora: %s changed, but %s; still serving the previous %zu profiles", what.c_str(), why.c_str(),
                 set_->stacks.size());
        if (on_refused_) on_refused_(why);
    }
    refused_ = std::move(why);
    return set_;
}

}  /* namespace rad::gen */
