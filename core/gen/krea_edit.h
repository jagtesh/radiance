#pragma once
#include "krea_aux.h"
#include <optional>

namespace rad::gen::krea {

inline constexpr float identity_ref_boost = 2.0f;
inline constexpr float identity_ref_boost_a = 1.0f;

// Dimensions are output pixels. A reference occupies its own cropped and resampled
// grid, which is positioned within the target grid by the denoiser.
struct EditCanvas { int32_t width, height; };
struct ReferenceFit { int32_t x, y, crop_width, crop_height, width, height; };
ReferenceFit reference_fit(EditCanvas source, EditCanvas target);
provider::Tensor fitted_reference(const mm::Frame&, EditCanvas target);
/* The instruction grounded on its pictures: one vision block a picture, in order (the scene,
 * then the person of a two-picture edit), as the identity adapter was trained. */
provider::Message grounded_request(const std::vector<const mm::Frame*>&, const std::string& prompt);
provider::Message grounded_request(const mm::Frame&, const std::string& prompt);

struct IdentityReference {
    int32_t width = 0, height = 0;  // 2x2 VAE patches
    std::vector<uint16_t> rows;     // [height*width,64], normalized, [channel,py,px]
    std::vector<float> rope;        // [4,height*width], [frame,y,x,unused]
    // The rows, counted from the end, that take the fidelity boost (ref_boost): the last
    // reference's. Earlier references (a two-picture edit's scene) take ref_boost_a, which is 1.
    int64_t boost_rows = 0;
};
// `frame` is the reference's RoPE frame index: 1 for the first picture, 2 for the second.
IdentityReference identity_reference(const provider::Tensor&, EditCanvas fitted, EditCanvas target,
                                     int frame = 1, bool beside = false);
// Several references as one run of rows, in order; the boost falls on the last.
IdentityReference join_references(std::vector<IdentityReference>);
std::vector<uint16_t> edit_noise(uint64_t seed, EditCanvas);

struct PreparedEdit {
    std::array<ConditioningRows, 2> conditioning;
    IdentityReference reference;
};

class EditPipeline {
public:
    explicit EditPipeline(Settings);
    /* One picture is the picture being edited. Two are the scene, then the person placed in it:
     * [text | scene (frame 1) | person (frame 2) | target]. */
    PreparedEdit prepare(const std::vector<mm::Frame>&, EditCanvas, const std::string& prompt,
                         int64_t max_tokens, const std::atomic<bool>& cancel,
                         std::optional<bool> reference_beside = std::nullopt);
    mm::FrameRGBA decode(const uint16_t* denormalized_rows, EditCanvas,
                        const std::atomic<bool>& cancel);
private:
    bool reference_beside_ = false;
    provider::HttpClient conditioning_;
    provider::VaeClient vae_;
};

} // namespace rad::gen::krea
