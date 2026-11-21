// Print the production Krea seed stream as little-endian float32 for a parity control.
#include "../../abi/rad_philox.h"
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const auto seed = std::strtoull(argv[1], nullptr, 10);
    const auto count = std::strtoull(argv[2], nullptr, 10);
    for (uint64_t i = 0; i < count; ++i) {
        const float x = rad_philox_normal(seed, i);
        if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) return 2;
    }
}
