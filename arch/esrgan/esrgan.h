#pragma once

#include "mm/media.h"

#include <atomic>
#include <functional>
#include <memory>
#include <span>

namespace rad {
class Registry;

namespace gen::esrgan {

inline constexpr int kScale = 4;
inline constexpr int kTile = 512;
inline constexpr int kOverlap = 32;
inline constexpr int64_t kMaxPixels = 1024 * 1024;

// The tile evaluator takes normalized RGB pixels and returns 4x RGB in NHWC order.
// The caller handles feathering, clamping and source alpha.
using TileEvaluator = std::function<int(std::span<const float>, int, int,
                                        const std::atomic<bool>&, std::vector<float>*, std::string*)>;

int upscale(const mm::FrameRGBA& input, int tile, const TileEvaluator& evaluate,
            const std::atomic<bool>& cancel, mm::FrameRGBA* output, std::string* why);

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Bind the original F32 4x-ESRGAN checkpoint. The registry supplies libavx or libref host
    // convolutions and must stay alive while the model runs.
    int load(const std::string& checkpoint, Registry& registry, std::string* why);

    // Concurrent requests may use a loaded model. Load once before publishing it to callers.
    int upscale(const mm::FrameRGBA& input, const std::atomic<bool>& cancel,
                mm::FrameRGBA* output, std::string* why) const;

private:
    struct Network;
    std::unique_ptr<Network> network_;
};

} // namespace gen::esrgan
} // namespace rad
