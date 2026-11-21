#include "gen/experiment_detail.h"
#include "rad_test.h"

using namespace rad::gen;

TEST(detail_grid_aligns_context_and_mask_at_the_source_display_scale) {
    ExperimentDetail detail;
    detail.source_width = 512;
    detail.source_height = 384;
    detail.selection = {79, 128, 3, 1};
    detail.mask = {255, 128, 0};
    REQUIRE(detail_geometry(detail, 256, 192));
    CHECK_EQ(detail.display_scale, 2);
    CHECK_EQ(detail.grid.x, 0);
    CHECK_EQ(detail.grid.y, 0);
    CHECK_EQ(detail.grid.width, 14);
    CHECK_EQ(detail.grid.height, 18);
    REQUIRE(detail_alpha(detail));
    const size_t row = 8 * detail.grid.width;
    CHECK_EQ(detail.alpha[(row + 4) * 4 + 1], 4);
    CHECK_EQ(detail.alpha[(row + 5) * 4], 2);
    CHECK_EQ(std::count_if(detail.alpha.begin(), detail.alpha.end(), [](uint8_t a) { return a != 0; }), 2);
    detail.mask = {0, 0, 0};
    CHECK(!detail_alpha(detail));
}

TEST(detail_grid_clips_padding_at_canvas_edges) {
    ExperimentDetail detail;
    detail.source_width = detail.source_height = 256;
    detail.selection = {244, 251, 12, 5};
    REQUIRE(detail_geometry(detail, 256, 256));
    CHECK_EQ(detail.grid.x, 22);
    CHECK_EQ(detail.grid.y, 22);
    CHECK_EQ(detail.grid.width, 10);
    CHECK_EQ(detail.grid.height, 10);
    REQUIRE(detail_alpha(detail));
    CHECK_EQ(detail.alpha.back(), 255);
    detail.selection.width++;
    CHECK(!detail_geometry(detail, 256, 256));
}

TEST(detail_schedule_keeps_positive_prefix_and_anchors_unselected_samples_exactly) {
    for (int step : {0, 1, 3, 4, 12, 480, 1'000'000}) {
        CHECK(detail_sigma(step) > detail_sigma(step + 1));
        CHECK(detail_sigma(step) > 0);
    }
    const auto candidate = rad_f32_to_bf16(0.75f);
    CHECK_EQ(detail_blend(-0.125f, candidate, 0), rad_f32_to_bf16(-0.125f));
    CHECK_EQ(detail_blend(-0.125f, candidate, 255), candidate);
    CHECK_EQ(detail_blend(-0.125f, candidate, 128), rad_f32_to_bf16(0.3142157f));
}

RAD_TEST_MAIN()
