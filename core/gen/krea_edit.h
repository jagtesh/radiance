#pragma once
#include "krea_aux.h"

namespace rad::gen::krea {

inline constexpr float identity_ref_boost = 4.0f;
inline constexpr float identity_ref_boost_a = 1.0f;

// Dimensions are output pixels. A reference occupies its own cropped and resampled
// grid, which is positioned within the target grid by the denoiser.
struct EditCanvas { int32_t width, height; };
struct ReferenceFit { int32_t x, y, crop_width, crop_height, width, height; };
ReferenceFit reference_fit(EditCanvas source, EditCanvas target);
provider::Tensor fitted_reference(const mm::Frame&, EditCanvas target);
provider::Message grounded_request(const mm::Frame&, const std::string& prompt);

struct IdentityReference {
    int32_t width = 0, height = 0;  // 2x2 VAE patches
    std::vector<uint16_t> rows;     // [height*width,64], normalized, [channel,py,px]
    std::vector<float> rope;        // [4,height*width], [frame,y,x,unused]
};
IdentityReference identity_reference(const provider::Tensor&, EditCanvas fitted, EditCanvas target);
std::vector<uint16_t> edit_noise(uint64_t seed, EditCanvas);

struct PreparedEdit {
    std::array<ConditioningRows, 2> conditioning;
    IdentityReference reference;
};

class EditPipeline {
public:
    explicit EditPipeline(Settings);
    PreparedEdit prepare(const mm::Frame&, EditCanvas, const std::string& prompt,
                         int64_t max_tokens, const std::atomic<bool>& cancel);
    mm::FrameRGBA decode(const uint16_t* denormalized_rows, EditCanvas,
                        const std::atomic<bool>& cancel);
private:
    provider::HttpClient conditioning_;
    provider::VaeClient vae_;
};

} // namespace rad::gen::krea
