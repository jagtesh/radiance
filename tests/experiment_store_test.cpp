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
TEST(staged_checkpoints_are_read_as_exact_bytes_from_regular_files) {
    const auto path = radtest::tmp_path("detail_state/checkpoint.bin");
    std::filesystem::create_directory(std::filesystem::path(path).parent_path());
    const std::array<uint8_t, 3> state{255, 0, 17};
    std::string error;
    REQUIRE(rad::gen::write_experiment_checkpoint(path, state, error));
    std::vector<uint8_t> loaded;
    REQUIRE(rad::gen::read_experiment_checkpoint(path, loaded));
    CHECK(std::equal(state.begin(), state.end(), loaded.begin(), loaded.end()));
    CHECK(!rad::gen::read_experiment_checkpoint(radtest::tmp_path("absent/checkpoint.bin"), loaded));
    const auto link = radtest::tmp_path("detail_link/checkpoint.bin");
    std::filesystem::create_directory(std::filesystem::path(link).parent_path());
    std::filesystem::create_symlink(path, link);
    CHECK(!rad::gen::read_experiment_checkpoint(link, loaded));
}
RAD_TEST_MAIN()
