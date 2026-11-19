#include "gen/experiment_store.h"
#include "rad_test.h"
#include <array>
#include <fstream>

TEST(only_an_entire_new_checkpoint_can_be_published) {
    std::string error;
    auto path = radtest::tmp_path("checkpoint.bin");
    const std::array<uint8_t, 4> first{0, 1, 2, 3}, second{4, 5, 6, 7};
    REQUIRE(rad::gen::write_experiment_checkpoint(path, first, error));
    CHECK(!rad::gen::write_experiment_checkpoint(path, second, error));
    std::ifstream in(path, std::ios::binary);
    std::array<uint8_t, 4> data{};
    REQUIRE(in.read(reinterpret_cast<char*>(data.data()), data.size()));
    CHECK(data == first);
    CHECK(!rad::gen::write_experiment_checkpoint(radtest::tmp_path("other"), first, error));
    CHECK(!rad::gen::write_experiment_checkpoint(radtest::tmp_path("absent/checkpoint.bin"), first, error));
}
RAD_TEST_MAIN()
