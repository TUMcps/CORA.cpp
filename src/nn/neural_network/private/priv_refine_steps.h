// priv_refine_steps - the steps of zonotack's refinement on a set and the rows of its factors
//
// The refinement of zonotack keeps rows C beta <= d on the factors |beta| <= 1 of a set, bounds
// each factor by them and rescales the set to these bounds. Without `outward` each step is to
// nearest; with it, its result contains the exact one (priv_outward_rows.h).
//
// See also: priv_refine_steps.cpp, priv_outward_rows.h, priv_verify_zonotack.cpp

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/tensor/tensor.h"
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

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
