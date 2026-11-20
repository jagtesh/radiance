/* --image-gen-stages: a generator's default staged-resolution plan.
 *
 *   SCALE:PERCENT[,SCALE:PERCENT...]
 *
 * Each entry opens a stage on a canvas of SCALE times the image's sides for PERCENT of the
 * request's denoising steps, in order; the steps left run at the full size. Scales rise and stay
 * in (0, 1); the percentages sum to less than 100. `0.25:62` on 8 steps: five steps at a quarter
 * of each side, three at the full size. Empty: no staging.
 */
#pragma once

#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace rad::gen {

struct StageDefault { double scale = 0, percent = 0; };

inline bool parse_stage_spec(const std::string& spec, std::vector<StageDefault>* out) {
    out->clear();
    size_t at = 0;
    double last = 0, total = 0;
    while (at < spec.size()) {
        const size_t end = std::min(spec.find(',', at), spec.size());
        const std::string item = spec.substr(at, end - at);
        at = end + 1;
        const size_t colon = item.find(':');
        if (colon == std::string::npos) return false;
        char* e = nullptr;
        const std::string a = item.substr(0, colon), b = item.substr(colon + 1);
        StageDefault s;
        s.scale = std::strtod(a.c_str(), &e);
        if (a.empty() || *e) return false;
        s.percent = std::strtod(b.c_str(), &e);
        if (b.empty() || *e) return false;
        if (!std::isfinite(s.scale) || !std::isfinite(s.percent) || s.scale <= last || s.scale >= 1 ||
            s.percent <= 0)
            return false;
        last = s.scale;
        total += s.percent;
        out->push_back(s);
    }
    return total < 100 && (spec.empty() || !out->empty()) && (spec.empty() || spec.back() != ',');
}

/* The stages of an `n_steps` request at width x height. A stage ends at its cumulative share of
 * the steps, rounded, so the shares hold at any step count; one full-size step is always left.
 * Sides are on the `multiple`-pixel grid, 256 at least. An entry that gets no step, or rounds to
 * the size of the stage before it, folds away; one that rounds to the full size ends the plan. */
struct StagePlan { int width = 0, height = 0, steps = 0; };
inline std::vector<StagePlan> plan_stages(const std::vector<StageDefault>& spec, int width, int height,
                                          int n_steps, int multiple) {
    std::vector<StagePlan> plan;
    int used = 0;
    double share = 0;
    for (const StageDefault& s : spec) {
        const auto side = [&](int full) {
            const int v = int(std::lround(full * s.scale / multiple)) * multiple;
            return std::min(full, std::max(std::min(full, 256), v));
        };
        share += s.percent;
        const int end = std::min(int(std::lround(n_steps * share / 100.0)), n_steps - 1);
        StagePlan p{side(width), side(height), end - used};
        if (p.width == width && p.height == height) break;
        if (p.steps < 1) continue;
        if (!plan.empty() && plan.back().width == p.width && plan.back().height == p.height)
            plan.back().steps += p.steps;
        else
            plan.push_back(p);
        used = end;
    }
    return plan;
}

}  // namespace rad::gen
