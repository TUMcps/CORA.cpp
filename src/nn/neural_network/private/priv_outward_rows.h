// priv_outward_rows - the steps of a set's constraints, with what each of them rounds
//
// The refinement of zonotack keeps rows C beta <= d on the factors |beta| <= 1 of a set, bounds
// each factor by them and rescales the set to these bounds. An error of C moves a row by at most
// the sum of its entries' errors, so everything goes to d (docs/nn_verification.md, "Outward
// rounding"). The steps themselves are in priv_refine_steps.h.
//
// See also: priv_outward_rows.cpp, priv_outward.h, priv_refine_steps.h

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_refine_steps.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstdint>

namespace cora::nn {

/// The radius of the interval [lo, hi] around its computed center, raised to contain it (a point
/// stays one).
Tensor priv_raised_radius(const Tensor &lo, const Tensor &hi, const Tensor &radius);

/// The radius of k equal pieces of the intervals x +- r, raised so that they cover the interval (a
/// point stays one).
Tensor priv_raised_width(const Tensor &x, const Tensor &r, const Tensor &width, int64_t k);

/// The unsafe rows' offsets d (M, K) with a margin already added, raised by what they round.
Tensor priv_raised_offsets(const Tensor &d, double margin);

/// The raise (B, k) of the splits' rows whose offsets (B, k, pieces - 1) it is added to, with the
/// rounding of that sum; a raise of 0 (a split that is not remembered) stays 0.
Tensor priv_raised_split(const Tensor &raise, const Tensor &offsets);

/// The offset d (B, k) of the rows C (B, k, q) that sum the numbers of the sizes `sizes` (B, k) and
/// two rows of the 1-norms in `sizes`, raised by what rows and offset round.
Tensor priv_raised_relu(const Tensor &d, const Tensor &sizes, int64_t factors);

/// The offsets b of the rows A beta <= b, raised by what the bounds of the factors round.
Tensor priv_raised_factor_rows(const Tensor &A, const Tensor &b);

/// What the center and the generators of the set round on new factors (priv_rescaled).
Tensor priv_moved_rounding(const PrivRefined &set, const Tensor &bc, const Tensor &br);

/// What the rows of the set round on new factors (priv_rescaled).
Tensor priv_moved_row_rounding(const PrivRefined &set, const Tensor &bc, const Tensor &br);

/// The largest size (U) of a row of each neuron of the table: the 1-norm of its entries and the
/// numbers behind its offset, at the chord's slope (priv_dual_lower_phases).
Tensor priv_split_sizes(const PrivSplitTable &table);

/// What the bounds (N, K) base + L(mu) of the rows w (K, q) round at the multipliers mu (N, K, 3 U)
/// of the table's rows: the rows' own errors and the sums; base (K) undefined: 0.
Tensor priv_dual_rounding(const Tensor &w, const Tensor &base, const Tensor &size,
                          const Tensor &mu);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
