/* Model-independent interface for an opt-in image generation boundary. */
#pragma once

#include "gen.h"
#include "experiment_noise.h"
#include "experiment_detail.h"

namespace rad::gen {

enum class ExperimentAction { Initial, Advance, NoisePreview, Reference, Detail };
enum class PreviewKind { InitialNoise, CleanEstimate, FinalImage, RefinedImage, ProposedNoise };

struct ExperimentBoundary {
    int32_t step = 0, steps = 0;
    int64_t denoiser_evaluations = 0;
    bool conditioning_cache_hit = false;
    PreviewKind preview_kind = PreviewKind::InitialNoise;
    std::vector<uint8_t> checkpoint;
    Image preview, mask, detail_tile;
    std::optional<float> noise_sigma;
    std::optional<double> lane_ms;
    std::optional<double> checkpoint_write_ms;
    std::string tensor_digest;
    std::vector<std::string> tensor_digests;
};

struct Experiment {
    ExperimentAction action = ExperimentAction::Initial;
    int32_t opening_steps = 2;
    std::string checkpoint_stage_path;
    std::vector<uint8_t> checkpoint;
    std::optional<ExperimentNoise> noise;
    std::optional<ExperimentDetail> detail;
    ExperimentBoundary result;
};

struct ExperimentCheckpointShape {
    int32_t width, height, steps;
};

/* Read the geometry and expanded step count for a continuation's omitted settings. */
std::optional<ExperimentCheckpointShape> experiment_checkpoint_shape(const std::vector<uint8_t>& bytes);

/* Engine implementations own checkpoint encodings, geometry, sampler state and rendering.
 * The caller owns persistence and may submit the opaque checkpoint to a compatible worker. */
}  // namespace rad::gen
