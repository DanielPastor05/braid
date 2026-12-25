// The masks: right ones, no more of them than the cache was told to keep, and no
// bigger than the rows need.
// Needs no checkpoint and no card.

#include "charmodel.hpp"
#include "mask_cache.hpp"

#include <cstdio>
#include <vector>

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

// Whether, in a mask for rows that have `at` positions behind them, everything up to
// each new position can be read and nothing after it.
bool lets_through(const engine::Tensor& m, const std::vector<std::size_t>& at, std::size_t take,
                  std::size_t capacity) {
    const std::size_t copies = m.size() / (take * capacity);  // 1 when it is shared
    for (std::size_t i = 0; i < m.size(); ++i) {
        const std::size_t row = i / (take * capacity) * at.size() / copies;
        const std::size_t position = at[row] + i / capacity % take;
        if ((m.data()[i] == 0.0f) != (i % capacity <= position)) return false;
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

    using Shape = std::vector<std::size_t>;
    const std::vector<std::size_t> apart = {2, 5, 0};
    const engine::Tensor each = braid::decode_mask(apart, 3, 8, 2);
    check(each.shape() == Shape({3, 2, 3, 8}) && lets_through(each, apart, 3, 8),
          "rows at different positions have a mask each");

    // Prompts always arrive together at position zero. One each was 786 MB, built on the
    // host and sent to the card, for thirty-two of them a thousand positions long.
    const std::vector<std::size_t> level = {0, 0, 0};
    const engine::Tensor one = braid::decode_mask(level, 6, 8, 2);
    check(one.shape() == Shape({6, 8}) && lets_through(one, level, 6, 8),
          "and rows at the same one share it");

    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
