// The causal masks a worker has needed lately, one per width.
//
// A running sequence walks its length upwards one position at a time, so an
// uncached step asks for a width that is new or that some other sequence has just
// been at. Building a mask is host work and an upload for a tensor that never
// changes, which is why they are kept -- and there are as many widths as the
// context has positions, which is why not all of them are. Every width up to 1024
// is 1.4 GB of masks, and a worker that served one long sequence held them all
// until it exited.
#ifndef BRAID_MASK_CACHE_HPP
#define BRAID_MASK_CACHE_HPP

#include "engine/nn.hpp"
#include "engine/tensor.hpp"
#include "engine/transformer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

namespace braid {

class MaskCache {
public:
    // How many widths to keep. Thirty-two is 128 MB at the very worst, with every
    // one of them at the full context.
    explicit MaskCache(std::size_t keep = 32) : keep_(std::max<std::size_t>(keep, 1)) {}

    // The (width, width) mask. The reference is good until the next call.
    const engine::Tensor& get(std::size_t width) {
        ++clock_;
        const auto found = masks_.find(width);
        if (found != masks_.end()) {
            found->second.used = clock_;
            return found->second.mask;
        }
        if (masks_.size() >= keep_) {
            masks_.erase(std::min_element(masks_.begin(), masks_.end(), [](const auto& a, const auto& b) {
                return a.second.used < b.second.used;
            }));
        }
        return masks_.emplace(width, Entry{engine::nn::causal_mask(width), clock_}).first->second.mask;
    }

    std::size_t size() const { return masks_.size(); }

private:
    struct Entry {
        engine::Tensor mask;
        std::uint64_t used;
    };

    std::size_t keep_;
    std::uint64_t clock_ = 0;
    std::map<std::size_t, Entry> masks_;
};

}  // namespace braid

#endif  // BRAID_MASK_CACHE_HPP
