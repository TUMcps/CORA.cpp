// priv_outward - what the steps of verify's bounds may round, as an addition to a radius or offset
//
// The bounds are computed to nearest, in any order of the sums; with outward rounding each step
// adds a bound of its error (docs/nn_verification.md, "Outward rounding", has the formulas). All of
// them are the one helper priv_rounding.
//
// See also: priv_outward.cpp, priv_zono_batch.h

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::nn {

/// The error of sums of at most `terms` products with `operations` operations behind an entry,
/// their sizes summing up to M: 2 (terms + 4) u M + 4 operations t. The sum that it is added to
/// must be at most M: then it also covers the rounding of M, of itself and of that addition.
Tensor priv_rounding(double terms, double operations, const Tensor &M);

/// An upper bound of the exact sum of `terms` nonnegative numbers that was computed as S.
Tensor priv_rounded_up(double terms, const Tensor &S);

/// The largest size of a value in the set (c, G, dr), `more` (if defined) a radius on top of it.
Tensor priv_set_size(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &more = {});

/// What layer k's linear part rounds: `sizes[0]` the sizes of its source's values, the others those
/// of its residuals' sources, `rows` the generators of its image.
Tensor priv_linear_rounding(const ZonoNet &net, std::size_t k, const std::vector<Tensor> &sizes,
                            int64_t rows);

/// What the interval of the set (c, G, dr) rounds at either end.
Tensor priv_interval_rounding(const Tensor &c, const Tensor &G, const Tensor &dr);

/// A ReLU's line over [l, u] with its radius widened by its rounding (a stable neuron's is exact).
PrivLine priv_rounded_relu_line(const PrivLine &line, const Tensor &l, const Tensor &u);

/// What an activation rounds that maps the set (c, G, dr) by its line.
Tensor priv_activation_rounding(const PrivLine &line, const Tensor &c, const Tensor &G,
                                const Tensor &dr);

/// What the lower bounds of the rows A y - b over the set (c, G, dr) round; abs_AT is |A|^T (m, R).
Tensor priv_output_rounding(const Tensor &c, const Tensor &G, const Tensor &dr,
                            const Tensor &abs_AT, const Tensor &b);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
