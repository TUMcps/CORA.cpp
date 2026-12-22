// priv_zono_split_memory - the clamps of a layer's bounds by remembered neuron splits
//
// A child of a neuron split may hold the split's side in later propagations: the neuron's lower
// bound at least 0 (id -i) or its upper bound at most 0 (id +i). This clamp is not proven sound;
// no preset with a certified verdict splits neurons of the zonotope.
//
// See also: priv_zono_batch.h, priv_verify_zonotack.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/verify.m
// CORA.cpp: coracpp/neuralNetwork/split_memory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstdint>
#include <utility>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The neurons (B, n) of the layer from first_id that an earlier split held at least 0 (-id) and
/// at most 0 (+id).
std::pair<Tensor, Tensor> aux_split_masks(int64_t first_id, const Tensor &l, const Tensor &splits) {
    const int64_t n = l.shape()[1];
    const Tensor ids = (l.arange_like(n) + double(first_id)).reshape({1, 1, n});
    const Tensor hit = splits.abs().expand_dims(-1).equal(ids);
    const Tensor lower = hit.multiply(splits.less(splits.zeros_like()).expand_dims(-1)).any(1);
    const Tensor upper = hit.multiply(splits.greater(splits.zeros_like()).expand_dims(-1)).any(1);
    return {lower, upper};
}

/// The clamped bounds and their partial derivatives (priv_clamp_jacobian).
ClampJacobian aux_clamp_jacobian(int64_t first_id, const Tensor &l, const Tensor &u,
                                 const Tensor &splits) {
    const Tensor zero = l.zeros_like(), one = l.ones_like();
    if (!splits.defined() || splits.shape()[1] == 0) {
        return {l, u, one, zero, zero, one};
    }
    const auto [lower, upper] = aux_split_masks(first_id, l, splits);
    // lc = max(l, min(u, 0)) where held at least 0
    const Tensor inner = u.minimum(zero);
    const Tensor take_l = l.greater_equal(inner);
    const Tensor lc = Tensor::where(lower, l.maximum(inner), l);
    const Tensor lc_l = Tensor::where(lower, take_l, one);
    const Tensor lc_u = Tensor::where(lower, (1.0 - take_l).multiply(u.less(zero)), zero);
    // uc = min(u, max(lc, 0)) where held at most 0
    const Tensor inner2 = lc.maximum(zero);
    const Tensor take_u = u.less_equal(inner2);
    const Tensor uc = Tensor::where(upper, u.minimum(inner2), u);
    const Tensor via_lc = Tensor::where(upper, (1.0 - take_u).multiply(lc.greater(zero)), zero);
    return {lc,
            uc,
            lc_l,
            lc_u,
            via_lc.multiply(lc_l),
            Tensor::where(upper, take_u, one) + via_lc.multiply(lc_u)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ClampJacobian priv_clamp_jacobian(int64_t first_id, const Tensor &l, const Tensor &u,
                                  const Tensor &splits) {
    // 1. the clamps and the branch each takes
    return aux_clamp_jacobian(first_id, l, u, splits);
}

std::pair<Tensor, Tensor> ZonoNet::clamp(int64_t first_id, const Tensor &l, const Tensor &u,
                                         const Tensor &splits) const {
    // 1. the neurons that the splits constrain: -id at least 0, +id at most 0
    const auto [lower, upper] = aux_split_masks(first_id, l, splits);

    // 2. the bounds clamped to the splits' side of 0
    const Tensor zero = l.zeros_like();
    const Tensor lc = Tensor::where(lower, l.maximum(u.minimum(zero)), l);
    const Tensor uc = Tensor::where(upper, u.minimum(lc.maximum(zero)), u);

    // 3. the clamped bounds
    return {lc, uc};
}

Tensor priv_remember_splits(const Tensor &nid, const Tensor &inside, const Tensor &j,
                            const Tensor &dr, int64_t first_id, int64_t pieces, bool point_only) {
    // 1. a bound is remembered for two pieces only
    if (pieces != 2) {
        return nid;
    }

    // 2. at a point center only, where asked (the repair)
    const Tensor point = dr.defined() && point_only
                             ? inside.multiply(dr.take_along_axis(j, 1).equal(j.zeros_like()))
                             : inside;

    // 3. the split neurons' ids
    return Tensor::where(point, j + double(first_id), nid);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
