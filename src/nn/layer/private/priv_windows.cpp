// priv_windows - a convolution or a gather on windows side by side, a step of verify
//
// See also: priv_windows.h

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the windows of this port's input splitting in verify
// CORA.cpp: coracpp/neuralNetwork/conv_windows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/layer/private/priv_windows.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "nn/layer/private/priv_linear_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The plans of the windows ------------------------------------------------------------------------

/// The fold lists of a convolution's transpose from the patch entries of each input pixel.
void aux_fold(LinearPlan &p, const std::vector<std::vector<int64_t>> &entries) {
    for (const std::vector<int64_t> &e : entries) {
        p.fold = std::max(p.fold, int64_t(e.size()));
    }
    p.col2im.assign(std::size_t(p.pixels_in * p.fold), p.pixels_out * p.offsets);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        for (std::size_t t = 0; t < entries[i].size(); ++t) {
            p.col2im[i * std::size_t(p.fold) + t] = entries[i][t];
        }
    }
}

/// The counts of the plan of all windows of a convolution side by side: one window's sizes.
void aux_window_counts(LinearPlan &plan, const LinearPlan &c, int64_t B, int64_t m_out,
                       int64_t m_in) {
    plan.conv = true;
    plan.windows = B;
    plan.cin = c.cin;
    plan.cout = c.cout;
    plan.offsets = c.offsets;
    plan.pixels_in = B * m_in;
    plan.pixels_out = B * m_out;
    plan.in = c.cin * m_in;
    plan.out = c.cout * m_out;
}

/// Each window's patch entries: the slot of the input pixel in its window (none: zero); the
/// transpose folds the patches back onto each window's input pixels.
void aux_window_patches(LinearPlan &plan, const LinearPlan &c,
                        const std::vector<int64_t> &out_pixels, int64_t m_out,
                        const std::vector<int64_t> &in_pixels, int64_t m_in) {
    const int64_t B = plan.windows, KK = c.offsets;
    const int64_t P = plan.pixels_out, HW = plan.pixels_in;
    plan.patch.assign(std::size_t(P * KK), HW);
    std::vector<std::vector<int64_t>> entries(static_cast<std::size_t>(HW));
    for (int64_t w = 0; w < B; ++w) {
        const auto first = in_pixels.begin() + std::ptrdiff_t(w * m_in);
        for (int64_t s = 0; s < m_out; ++s) {
            const int64_t o = out_pixels[std::size_t(w * m_out + s)];
            for (int64_t kk = 0; o >= 0 && kk < KK; ++kk) {
                const int64_t i = c.patch[std::size_t(kk * c.pixels_out + o)];
                if (i >= c.pixels_in) {
                    continue;
                }
                // the window's input pixels are sorted (after them: -1)
                const auto end = std::find(first, first + std::ptrdiff_t(m_in), int64_t(-1));
                const auto at = std::lower_bound(first, end, i);
                if (at == end || *at != i) {
                    continue;
                }
                const int64_t slot = w * m_in + int64_t(at - first), e = kk * P + w * m_out + s;
                plan.patch[std::size_t(e)] = slot;
                entries[std::size_t(slot)].push_back(e);
            }
        }
    }
    aux_fold(plan, entries);
}

/// The kernel matrices of a convolution, shared by the plan of its windows.
void aux_window_kernels(LinearPlan &plan, const LinearPlan &c) {
    plan.K = c.K;
    plan.KT = c.KT;
    plan.abs_k = c.abs_k;
    plan.abs_kt = c.abs_kt;
}

/// The index of the windows side by side: the inputs of window w stand at w * inputs.
std::vector<int64_t> aux_window_index(const std::vector<int64_t> &index, int64_t m,
                                      int64_t inputs) {
    std::vector<int64_t> all(index.size(), -1);
    for (std::size_t e = 0; e < index.size(); ++e) {
        if (index[e] >= 0) {
            all[e] = (int64_t(e) / m) * inputs + index[e];
        }
    }
    return all;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The windows of a convolution and of a gather ----------------------------------------------------

Layer priv_conv_windows(const Layer &conv, const std::vector<int64_t> &out_pixels, int64_t m_out,
                        const std::vector<int64_t> &in_pixels, int64_t m_in) {
    // 1. the convolution's plan, whose lists the windows take over
    const LinearPlan &c = *conv.plan;
    // 2. the plan of all windows side by side
    auto plan = std::make_shared<LinearPlan>();
    // 3. one window's sizes
    aux_window_counts(*plan, c, int64_t(out_pixels.size()) / m_out, m_out, m_in);
    // 4. the lists of all windows
    aux_window_patches(*plan, c, out_pixels, m_out, in_pixels, m_in);
    // 5. the convolution's own kernel matrices
    aux_window_kernels(*plan, c);
    // 6. the layer of the plan
    Layer layer{Tensor(), c.K.zeros_like({plan->out})};
    // 7. the plan in place of the matrix
    layer.plan = plan;
    // 8. the windows
    return layer;
}

Layer priv_gather_windows(const std::vector<int64_t> &index, int64_t m, int64_t inputs,
                          const Tensor &like) {
    // 1. the number of windows
    const int64_t B = int64_t(index.size()) / m;
    // 2. the windows side by side: one gather of all their inputs
    const Layer whole =
        Gather(aux_window_index(index, m, inputs), B * inputs, like.zeros_like({B * m}), Tensor());
    // 3. the gather's plan
    auto plan = std::make_shared<LinearPlan>(*whole.plan);
    // 4. the windows
    plan->windows = B;
    // 5. one window's inputs
    plan->in = inputs;
    // 6. and outputs
    plan->out = m;
    // 7. the layer of the plan
    Layer layer{Tensor(), like.zeros_like({m})};
    // 8. the plan in place of the matrix
    layer.plan = plan;
    // 9. the windows
    return layer;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
