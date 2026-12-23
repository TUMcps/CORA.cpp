// priv_product_planes - the planes of a product per row in the backward pass
//
// A row reads a product a b from below or above by the set's line mixed with McCormick's two planes
// at the bounds of a and b: every convex mix of bounds is a bound. The mixed plane is widened by
// the rounding of its terms (docs/nn_verification.md, "A product's planes").
//
// Syntax:
//           ProductPlanes P = priv_product_planes(lc, uc, sl, bl, bu, lam, mix, side);
//
// Inputs:
//           lc - the lower bounds of the pairs (a, b) (B, 2*m)
//           uc - their upper bounds (B, 2*m)
//           sl - the slope of the set's line (B, 2*m)
//           bl - its offset below (B, 2*m)
//           bu - its offset above (B, 2*m)
//           lam - the rows' coefficients of the products (B, R, 2*m)
//           mix - the share of McCormick's planes, clamped into [0, 1] (B, R, m)
//           side - the share of the first of the two, clamped into [0, 1] (B, R, m)
//
// Outputs:
//           P - the plane of each row and product, with the planes it mixes
//
// See also: priv_zono_batch.h, priv_crown_planes.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has no product of two values
// CORA.cpp: coracpp/neuralNetwork/product_planes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set's line and McCormick's planes, mixed per row.
ProductPlanes aux_product_planes(const Tensor &lc, const Tensor &uc, const Tensor &sl,
                                 const Tensor &bl, const Tensor &bu, const Tensor &lam,
                                 const Tensor &mix, const Tensor &side) {
    const auto e = [](const Tensor &t) { return priv_halves(t).first.expand_dims(1); };
    const auto f = [](const Tensor &t) { return priv_halves(t).second.expand_dims(1); };
    // McCormick's planes only where the four bounds are finite
    const Tensor ok = lc.isfinite().multiply(uc.isfinite());
    const Tensor both = e(ok).multiply(f(ok)), zero = lc.zeros_like({1});
    const Tensor la = Tensor::where(both, e(lc), zero), ua = Tensor::where(both, e(uc), zero);
    const Tensor lb = Tensor::where(both, f(lc), zero), ub = Tensor::where(both, f(uc), zero);
    ProductPlanes P;
    P.ly = priv_halves(lam).first;
    const Tensor up = P.ly.less(zero); // the rows that read a plane above
    // McCormick's two planes below (above): docs/nn_verification.md, "A product's planes"
    P.p1a = Tensor::where(up, ub, lb);
    P.p1b = la;
    P.o1 = Tensor::where(up, la.multiply(ub), la.multiply(lb)).negative();
    P.p2a = Tensor::where(up, lb, ub);
    P.p2b = ua;
    P.o2 = Tensor::where(up, ua.multiply(lb), ua.multiply(ub)).negative();
    P.za = e(sl);
    P.zb = f(sl);
    P.zo = Tensor::where(up, e(bu), e(bl));
    P.mix = Tensor::where(both, mix.maximum(0.0).minimum(1.0), zero);
    const Tensor s = side.maximum(0.0).minimum(1.0);
    const auto blend = [&](const Tensor &z, const Tensor &p1, const Tensor &p2) {
        return z + P.mix.multiply(p2 + s.multiply(p1 - p2) - z);
    };
    P.sa = blend(P.za, P.p1a, P.p2a);
    P.sb = blend(P.zb, P.p1b, P.p2b);
    // the rounding of the mixed slopes and offsets: 16 ulps of the planes' sizes, outward
    const Tensor wa = la.abs() + ua.abs(), wb = lb.abs() + ub.abs();
    const Tensor size = wa.multiply(wb + P.za.abs()) + wb.multiply(P.zb.abs()) + P.zo.abs();
    const Tensor widen = P.mix.multiply(size) * (16.0 * machine_eps(lc.dtype()));
    const Tensor off = blend(P.zo, P.o1, P.o2);
    P.off = Tensor::where(up, off + widen, off - widen);
    return P;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProductPlanes priv_product_planes(const Tensor &lc, const Tensor &uc, const Tensor &sl,
                                  const Tensor &bl, const Tensor &bu, const Tensor &lam,
                                  const Tensor &mix, const Tensor &side) {
    // 1. the planes mixed per row
    return aux_product_planes(lc, uc, sl, bl, bu, lam, mix, side);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
