// priv_outward_rows - the steps of a set's constraints, with what each of them rounds
//
// See priv_outward_rows.h. The formulas are derived by hand, not proven. A bound of a factor is a
// quotient (d - the least sum of the others) / C_j. What the numerator and the quotient round, in
// every pass, is less than the raise of d: its size bounds every number of the sum, and it moves
// each quotient by at least 2 (q + 8) u, so that a flush to zero is covered as well.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// CORA.cpp: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_outward_rows.h"

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What the center and the generators of the set round on new factors (the old: bc + br beta); an
/// entry without a generator is exact.
Tensor aux_moved_rounding(const PrivRefined &set, const Tensor &bc, const Tensor &br) {
    const Tensor size = set.G.abs();
    const auto q = double(size.shape()[1]);
    Tensor M = set.c.abs() + (bc.abs() + br).expand_dims(1).matmul(size).squeeze(1);
    M = set.dr.defined() ? M + set.dr : M;
    const Tensor e = priv_rounding(q + 4.0, 2.0 * q + 2.0, M), zero = e.zeros_like();
    return Tensor::where(size.max(1).equal(zero), zero, e);
}

/// What the rows of the set round on new factors.
Tensor aux_row_rounding(const PrivRefined &set, const Tensor &bc, const Tensor &br) {
    const auto q = double(set.C.shape()[2]);
    const Tensor reach = (bc.abs() + br).expand_dims(-1);
    const Tensor M = set.d.abs() + set.C.abs().matmul(reach).squeeze(-1);
    return priv_rounding(2.0 * q + 4.0, 3.0 * q + 2.0, M);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The intervals -----------------------------------------------------------------------------------

std::pair<Tensor, Tensor> priv_center_radius(const Tensor &lo, const Tensor &hi, bool outward) {
    // 1. to nearest
    const Tensor center = (hi + lo) * 0.5, radius = (hi - lo) * 0.5;

    // 2. without outward rounding that is all
    if (!outward) {
        return {center, radius};
    }

    // 3. the error of both to the radius, none for a point
    const Tensor e = priv_rounding(2.0, 3.0, lo.abs() + hi.abs());
    return {center, Tensor::where(lo.equal(hi), radius, radius + e)};
}

std::pair<std::vector<Tensor>, Tensor> priv_pieces(const Tensor &x, const Tensor &r, int64_t k,
                                                   bool outward) {
    // 1. the lower end and the pieces' radius
    const Tensor base = x - r;
    Tensor width = r / double(k);

    // 2. room for the centers
    std::vector<Tensor> centers;
    centers.reserve(std::size_t(k));

    // 3. the centers at the odd multiples of the radius
    for (int64_t p = 0; p < k; ++p) {
        centers.push_back(base + width * double(2 * p + 1));
    }

    // 4. the error of the centers and of the radius to the radius
    if (outward) {
        const Tensor e = priv_rounding(6.0, 6.0, x.abs() + r * 2.0);
        width = Tensor::where(r.equal(r.zeros_like()), width, width + e);
    }

    // 5. the pieces
    return {centers, width};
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


// The rows ----------------------------------------------------------------------------------------

Tensor priv_raised_offsets(const Tensor &d, double margin) {
    // 1. the sum of the margin
    return d + priv_rounding(3.0, 3.0, d.abs() + std::abs(margin));
}

Tensor priv_raised_split(const Tensor &raise, const Tensor &offsets) {
    // 1. the offset (a difference to the center) and its sum with the raise
    const Tensor e = priv_rounding(3.0, 3.0, offsets.abs().max(2) + raise);

    // 2. only where the row is raised: another split's children share their number
    return Tensor::where(raise.equal(raise.zeros_like()), raise, raise + e);
}

Tensor priv_raised_relu(const Tensor &d, const Tensor &sizes, int64_t factors) {
    // 1. three sums behind an offset, one behind each entry of the row, the 1-norms in the sizes
    const auto q = double(factors);
    return d + priv_rounding(2.0 * q + 6.0, 2.0 * q + 6.0, sizes);
}

std::pair<Tensor, Tensor> priv_factor_bounds(const Tensor &A, const Tensor &b, int64_t passes,
                                             sets::FmOrder order, bool outward) {
    // 1. the box of the factors
    const Tensor one = A.full_like({A.shape()[0], A.shape()[2]}, 1.0);

    // 2. outward: the rows raised by what a pass rounds, on bounds within the box
    const auto q = double(A.shape()[2]);
    const Tensor raised =
        outward ? b + priv_rounding(q + 8.0, 4.0 * q + 8.0, b.abs() + A.abs().sum(2)) : b;

    // 3. the passes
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

    // 5. without outward rounding that is all
    if (!outward) {
        return to;
    }

    // 6. what the set rounds goes to dr, what the rows round to d
    const Tensor e = aux_moved_rounding(set, bc0, br0);
    to.dr = set.dr.defined() ? set.dr + e : e;
    to.d = to.d + aux_row_rounding(set, bc, br);

    // 7. the set and its rows
    return to;
}


// The multipliers ---------------------------------------------------------------------------------

Tensor priv_split_sizes(const PrivSplitTable &table) {
    // 1. the numbers that the slope of the chord multiplies: the input's row, center and radius
    const Tensor slope = priv_chord_slopes(table.l, table.u) + 1.0;
    const Tensor in = table.rows.abs().sum(1) + table.c.abs() + table.dr;

    // 2. with the ends of the chord, and the output's row, center and radius
    return slope.multiply(in + table.l.abs().maximum(table.u.abs())) + table.rows_out.abs().sum(1) +
           table.c_out.abs() + table.dr_out;
}

Tensor priv_dual_rounding(const Tensor &w, const Tensor &base, const Tensor &size,
                          const Tensor &mu) {
    // 1. the sizes of all numbers of the sums
    const Tensor sizes = Tensor::concat({size, size, size}, 0).expand_dims(-1);
    const Tensor rows = mu.matmul(sizes).squeeze(-1) + w.abs().sum(1);
    const Tensor M = base.defined() ? rows + base.abs() : rows;

    // 2. the rounding of the rows and of the sums over the rows and the factors
    const auto q = double(w.shape()[1]), d = double(mu.shape()[2]);
    const Tensor e = priv_rounding(2.0 * q + 3.0 * d + 24.0, (q + 1.0) * (3.0 * d + 4.0), M);

    // 3. what the rows lose by a flush to zero, times their multipliers
    const Tensor flushed = priv_rounding(0.0, 3.0 * q + 16.0, size.zeros_like({1}));
    return priv_rounded_up(d + 4.0, e + mu.sum(-1).multiply(flushed));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
