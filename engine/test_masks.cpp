// The mask cache: right masks, and no more of them than it was told to keep.
// Needs no checkpoint and no card.

#include "mask_cache.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// Whether m is what the engine would build for this width.
bool is_causal(const engine::Tensor& m, std::size_t width) {
    const engine::Tensor want = engine::nn::causal_mask(width);
    if (m.shape() != want.shape()) return false;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (m.data()[i] != want.data()[i]) return false;
    }
    return true;
}

}  // namespace

int main() {
    braid::MaskCache masks(4);

    bool right = true;
    for (std::size_t width = 1; width <= 40; ++width) right = right && is_causal(masks.get(width), width);
    check(right, "every width gets its own mask");
    check(masks.size() == 4, "and only the last four are kept");

    // 37 is the oldest of the four. Using it makes 38 the one to go.
    const float* kept = masks.get(37).data();
    masks.get(41);
    check(masks.get(37).data() == kept, "a mask in use is not the one that goes");
    check(is_causal(masks.get(38), 38), "and one that went is built again");

    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
