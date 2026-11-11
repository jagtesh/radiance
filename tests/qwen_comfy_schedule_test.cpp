#include "rad_test.h"
#include "gen/qwen_comfy_schedule.h"

TEST(qwen_simple_schedule_matches_installed_pytorch_reference) {
    // ComfyUI's QwenImage21 ModelSamplingFlux, 25 Euler/simple steps, CPU f32.
    const float expected[] = {1.0f, 0.9795287847518921f, 0.9582074880599976f,
        0.935981810092926f, 0.9127932786941528f, 0.8885776400566101f,
        0.863265335559845f, 0.8367799520492554f, 0.8090381026268005f,
        0.7799481153488159f, 0.7494094371795654f, 0.7173109650611877f,
        0.6835301518440247f, 0.6479310393333435f, 0.6103628873825073f,
        0.5706576704978943f, 0.5286276340484619f, 0.4840624928474426f,
        0.4367256462574005f, 0.3863503336906433f, 0.3326343595981598f,
        0.27523383498191833f, 0.21375630795955658f, 0.14775140583515167f,
        0.07669990509748459f, 0.0f};
    const auto s = rad::gen::qwen::comfy_sigmas(25);
    REQUIRE_EQ(s.size(), size_t(26));
    for (size_t i = 0; i < s.size(); ++i) CHECK_EQ(s[i], expected[i]);
    const auto s2 = rad::gen::qwen::comfy_sigmas(2);
    CHECK_EQ(s2[1], 0.6659669280052185f);
    const float seven[] = {1.0f, 0.922886312007904f, 0.8329054117202759f,
        0.7267059683799744f, 0.5992724299430847f, 0.4437711536884308f,
        0.2494758814573288f, 0.0f};
    const auto s7 = rad::gen::qwen::comfy_sigmas(7);
    for (size_t i = 0; i < s7.size(); ++i) CHECK_EQ(s7[i], seven[i]);
    CHECK_EQ(rad::gen::qwen::comfy_sigmas(1).back(), 0.0f);
    CHECK_EQ(rad::gen::qwen::comfy_sigmas(200).size(), size_t(201));
}
RAD_TEST_MAIN()
