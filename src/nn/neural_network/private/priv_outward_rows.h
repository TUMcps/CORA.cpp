// priv_outward_rows - the steps of a set's constraints, with what each of them rounds
//
// The refinement of zonotack keeps rows C beta <= d on the factors |beta| <= 1 of a set, bounds
// each factor by them and rescales the set to these bounds. An error of C moves a row by at most
// the sum of its entries' errors, so everything goes to d (docs/nn_verification.md, "Outward
// rounding"). Without `outward` each step is the plain one, bit for bit.
//
// See also: priv_outward_rows.cpp, priv_outward.h, priv_verify_zonotack.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::nn {

/// The center and the radius of the interval [lo, hi]; outward: they contain it (a point stays
/// one).
std::pair<Tensor, Tensor> priv_center_radius(const Tensor &lo, const Tensor &hi, bool outward);

/// The centers of k equal pieces of the intervals x +- r, and their common radius; outward: the
/// pieces cover the interval (a point stays one).
std::pair<std::vector<Tensor>, Tensor> priv_pieces(const Tensor &x, const Tensor &r, int64_t k,
                                                   bool outward);

/// The interval of the set (c, G, dr); outward: it contains the set (a point stays one).
std::pair<Tensor, Tensor> priv_set_interval(const Tensor &c, const Tensor &G, const Tensor &dr,
                                            bool outward);

/// The unsafe rows' offsets d (M, K) with a margin already added, raised by what they round.
Tensor priv_raised_offsets(const Tensor &d, double margin);

/// The raise (B, k) of the splits' rows whose offsets (B, k, pieces - 1) it is added to, with the
/// rounding of that sum; a raise of 0 (a split that is not remembered) stays 0.
Tensor priv_raised_split(const Tensor &raise, const Tensor &offsets);

/// The offset d (B, k) of the rows C (B, k, q) that sum the numbers of the sizes `sizes` (B, k) and
/// two rows of the 1-norms in `sizes`, raised by what rows and offset round.
Tensor priv_raised_relu(const Tensor &d, const Tensor &sizes, int64_t factors);

/// The bounds of the factors in [-1, 1] by the rows A beta <= b (priv_fourier_motzkin); outward:
/// they contain every such beta.
std::pair<Tensor, Tensor> priv_factor_bounds(const Tensor &A, const Tensor &b, int64_t passes,
                                             sets::FmOrder order, bool outward);

/// A set and rows on its factors.
struct PrivRefined {
    Tensor c, G, dr; ///< the input set (B, n), (B, q0, n), (B, n); dr undefined: 0
    Tensor C, d;     ///< the rows (B, p, q), (B, p)
};

/// The set and the rows on new factors in [-1, 1], the old ones being bc + br beta (B, q); the rows
/// keep the first q0 factors, the others' share goes to d.
PrivRefined priv_rescaled(const PrivRefined &set, const Tensor &bc, const Tensor &br, bool outward);

/// The largest size (U) of a row of each neuron of the table: the 1-norm of its entries and the
/// numbers behind its offset, at the chord's slope (priv_dual_lower_phases).
Tensor priv_split_sizes(const PrivSplitTable &table);

/// What the bounds (N, K) base + L(mu) of the rows w (K, q) round at the multipliers mu (N, K, 3 U)
/// of the table's rows: the rows' own errors and the sums; base (K) undefined: 0.
Tensor priv_dual_rounding(const Tensor &w, const Tensor &base, const Tensor &size,
                          const Tensor &mu);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
