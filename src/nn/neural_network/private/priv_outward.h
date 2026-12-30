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
#include <utility>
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

/// The error of the ends of relu(z) - a z over [l, u] at the slope a (0 where the neuron is stable:
/// its slope is 0 or 1).
Tensor priv_relu_ends_rounding(const Tensor &a, const Tensor &l, const Tensor &u);

/// The lower bounds v less the numbers b, with outward rounding (`outward`) at most the exact ones.
Tensor priv_lower_minus(const Tensor &v, const Tensor &b, bool outward);

/// A ReLU's line over [l, u] with its radius widened by its rounding (a stable neuron's is exact).
PrivLine priv_rounded_relu_line(const PrivLine &line, const Tensor &l, const Tensor &u);

/// What an activation rounds that maps the set (c, G, dr) by its line.
Tensor priv_activation_rounding(Activation act, const PrivLine &line, const Tensor &c,
                                const Tensor &G, const Tensor &dr);

/// What the lower bounds of the rows A y - b over the set (c, G, dr) round; abs_AT is |A|^T (m, R).
Tensor priv_output_rounding(const Tensor &c, const Tensor &G, const Tensor &dr,
                            const Tensor &abs_AT, const Tensor &b);

/// What a backward pass rounds: its error at a point of the input is at most that of the rows'
/// coefficients times the sizes of the values that they multiply. Each step adds its share.
class PrivBackwardRounding {
  public:
    /// The pass over layers 0 to top (top = the number of layers: the whole net) on the inputs x +-
    /// rad, `bounds` the bounds of each activation's input that its lines are made of.
    PrivBackwardRounding(const ZonoNet &net, std::size_t top, const Tensor &x, const Tensor &rad,
                         const std::vector<std::pair<Tensor, Tensor>> &bounds);

    /// The coefficients lam (B, R, n) times layer k's lines of slopes at most a and offsets at most
    /// o (B, n), and the split's multipliers beta (B, R, n) if defined.
    void activation(std::size_t k, const Tensor &lam, const Tensor &a, const Tensor &o,
                    const Tensor &beta);

    /// The coefficients lam (B, R, n) of layer k's linear part times its weights and bias.
    void linear(std::size_t k, const Tensor &lam);

    /// A number that the pass adds to the constant.
    void constant(const Tensor &c);

    /// What the bound loses in all, with the input's coefficients lam over the input.
    Tensor lost(const Tensor &lam) const;

  private:
    /// Adds |lam| e, and what `n` products lose by a flush to zero at values of the sizes m.
    void aux_add(const Tensor &lam, const Tensor &e, double n, const std::vector<Tensor> &m);

    const ZonoNet &net_;
    Tensor reach_;                  ///< |x| + rad
    std::vector<Tensor> inputs_;    ///< the sizes of the input of each layer's activation
    std::vector<Tensor> sizes_;     ///< of the input (0) and of the output of each layer k (k + 1)
    Tensor lost_, constants_;       ///< the sums of the shares and of the constants' sizes (B, R)
    double widest_ = 0, count_ = 0; ///< the most products summed for a share, and the additions
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
