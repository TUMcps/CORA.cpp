// priv_refine_steps - the steps of zonotack's refinement on a set and the rows of its factors
//
// See priv_refine_steps.h.

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: steps of the loop of CORA's verify, apart from the loop
// CORA.cpp: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_refine_steps.h"

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// The intervals -----------------------------------------------------------------------------------

std::pair<Tensor, Tensor> priv_center_radius(const Tensor &lo, const Tensor &hi, bool outward) {
    // 1. to nearest; outward: the radius raised
    const Tensor center = (hi + lo) * 0.5, radius = (hi - lo) * 0.5;
    return {center, outward ? priv_raised_radius(lo, hi, radius) : radius};
}

std::pair<std::vector<Tensor>, Tensor> priv_pieces(const Tensor &x, const Tensor &r, int64_t k,
                                                   bool outward) {
    // 1. the lower end and the pieces' radius
    const Tensor base = x - r, width = r / double(k);

    // 2. room for the centers
    std::vector<Tensor> centers;
    centers.reserve(std::size_t(k));

    // 3. the centers at the odd multiples of the radius
    for (int64_t p = 0; p < k; ++p) {
        centers.push_back(base + width * double(2 * p + 1));
    }

    // 4. the pieces; outward: their radius raised
    return {centers, outward ? priv_raised_width(x, r, width, k) : width};
}

std::pair<Tensor, Tensor> priv_set_interval(const Tensor &c, const Tensor &G, const Tensor &dr,
                                            bool outward) {
    // 1. the radius over the generators and dr
    const Tensor sum = G.abs().sum(1);
    const Tensor radius = dr.defined() ? sum + dr : sum;

    // 2. outward: with the error of the ends, none for a point
    if (outward) {
        const Tensor e = priv_interval_rounding(c, G, dr);
        const Tensor point = radius.equal(radius.zeros_like());
        return {Tensor::where(point, c, c - radius - e), Tensor::where(point, c, c + radius + e)};
    }

    // 3. to nearest
    return {c - radius, c + radius};
}


// The factors -------------------------------------------------------------------------------------

std::pair<Tensor, Tensor> priv_factor_bounds(const Tensor &A, const Tensor &b, int64_t passes,
                                             sets::FmOrder order, bool outward) {
    // 1. the box of the factors; outward: the rows raised
    const Tensor one = A.full_like({A.shape()[0], A.shape()[2]}, 1.0);
    const Tensor raised = outward ? priv_raised_factor_rows(A, b) : b;

    // 2. the passes
    return sets::priv_fourier_motzkin(A, raised, one.negative(), one, passes, order, 0.0);
}

// NOLINT(length): the set and its rows, one step per tensor
PrivRefined priv_rescaled(const PrivRefined &set, const Tensor &bc, const Tensor &br,
                          bool outward) {
    // 1. the numbers of factors: of the rows and of the set
    const int64_t q = set.C.shape()[2], q0 = set.G.shape()[1];
    const Tensor bc0 = bc.slice(1, 0, q0), br0 = br.slice(1, 0, q0);
    PrivRefined to;

    // 2. the set: the center moves, the generators shrink
    to.c = set.c + bc0.expand_dims(1).matmul(set.G).squeeze(1);
    to.G = set.G.multiply(br0.expand_dims(-1));
    to.dr = set.dr;

    // 3. the rows: d - C bc over all factors, C br
    to.d = set.d - set.C.matmul(bc.expand_dims(-1)).squeeze(-1);
    to.C = set.C.multiply(br.expand_dims(1));

    // 4. the other factors' share into d
    if (q > q0) {
        to.d = to.d + to.C.slice(2, q0, q).abs().sum(2);
        to.C = Tensor::concat({to.C.slice(2, 0, q0), to.C.slice(2, q0, q).zeros_like()}, 2);
    }

    // 5. outward: what the set rounds goes to dr, what the rows round to d
    if (outward) {
        const Tensor e = priv_moved_rounding(set, bc0, br0);
        to.dr = set.dr.defined() ? set.dr + e : e;
        to.d = to.d + priv_moved_row_rounding(set, bc, br);
    }

    // 6. the set and its rows
    return to;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
