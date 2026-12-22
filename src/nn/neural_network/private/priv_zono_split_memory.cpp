// priv_zono_split_memory - the clamps of a layer's bounds by remembered neuron splits
//
// A child of a neuron split may hold the split's side in later propagations: at least 0 (id -i),
// the neuron's line is x (bounds [0, u]); at most 0 (id +i), it is 0 (bounds [l, 0]). The split's
// rows hold with the input's error radius at worst.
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
    const Tensor zero = l.zeros_like(), one = l.ones_like(), none = one.negative();
    if (!splits.defined() || splits.shape()[1] == 0) {
        return {l, u, one, zero, zero, one};
    }
    const auto [lower, upper] = aux_split_masks(first_id, l, splits);
    // at most 0 (it wins): [l, 0] with l = -1 if l >= 0; at least 0: [0, u] with u = 1 if u <= 0
    // a NaN bound stays NaN: the line's other end is 0 whatever it is
    const Tensor neg = l.greater_equal(zero), pos = u.less_equal(zero);
    const Tensor lc =
        Tensor::where(upper, Tensor::where(neg, none, l), Tensor::where(lower, zero, l));
    const Tensor uc =
        Tensor::where(upper, zero, Tensor::where(lower, Tensor::where(pos, one, u), u));
    // a bound of the line moves with the set only where it is the set's own
    const Tensor lc_l =
        Tensor::where(upper, Tensor::where(neg, zero, one), Tensor::where(lower, zero, one));
    const Tensor uc_u =
        Tensor::where(upper, zero, Tensor::where(lower, Tensor::where(pos, zero, one), one));
    return {lc, uc, lc_l, zero, zero, uc_u};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_held_positive(int64_t first_id, const Tensor &l, const Tensor &splits) {
    // 1. the neurons with a split -id
    return aux_split_masks(first_id, l, splits).first;
}

ClampJacobian priv_clamp_jacobian(int64_t first_id, const Tensor &l, const Tensor &u,
                                  const Tensor &splits) {
    // 1. the clamps and the branch each takes
    return aux_clamp_jacobian(first_id, l, u, splits);
}

std::pair<Tensor, Tensor> ZonoNet::clamp(int64_t first_id, const Tensor &l, const Tensor &u,
                                         const Tensor &splits) const {
    // 1. the clamped bounds: held at least 0 the identity's line, at most 0 the zero line
    const ClampJacobian held = aux_clamp_jacobian(first_id, l, u, splits);

    // 2. the bounds alone
    return {held.lc, held.uc};
}

std::pair<Tensor, Tensor> priv_remember_splits(const Tensor &nid, const Tensor &raise,
                                               const Tensor &inside, const Tensor &j,
                                               const Tensor &dr, int64_t first_id, int64_t pieces,
                                               bool point_only) {
    // 1. a bound is remembered for two pieces only
    if (pieces != 2) {
        return {nid, raise};
    }

    // 2. at a point center only, where asked (the repair)
    const Tensor point = dr.defined() && point_only
                             ? inside.multiply(dr.take_along_axis(j, 1).equal(j.zeros_like()))
                             : inside;

    // 3. the split neurons' error radius, which raises their rows
    const Tensor up = dr.defined() ? Tensor::where(point, dr.take_along_axis(j, 1), raise) : raise;

    // 4. the split neurons' ids
    return {Tensor::where(point, j + double(first_id), nid), up};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
