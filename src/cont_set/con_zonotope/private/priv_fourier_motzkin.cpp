// priv_fourier_motzkin - the factor bounds of systems A x <= b in an interval (ICLR Prop. 3)
//
// Each pass bounds every factor by every row from the least value of the row's other terms over
// the interval the pass starts from (Jacobi), and intersects; the passes stop when no bound moves
// by more than `tighter` (a crossed bound, an empty member, also stops). Two orders of the sum of
// the other terms: "cora" takes the row's sum minus the term (O(p q) per pass); "coralean" sums the
// other terms one by one, the rows in order (O(p q^2)), which on the lean backend is the oracle's
// bit for bit. A row with the offset +inf bounds nothing.
//
// Syntax:
//           auto [lower, upper] = priv_fourier_motzkin(A, b, bl, bu, passes, order, tighter);
//
// Inputs:
//           A - the constraint matrices (M, p, q)
//           b - the constraint offsets (M, p)
//           bl - lower end of the interval to start from (M, q)
//           bu - upper end of the interval to start from (M, q)
//           passes - the most passes
//           order - the order of the sum of the other terms of a row: cora or coralean
//           tighter - a pass that moves no bound by more than this ends the passes
//
// Outputs:
//           lower - lower bounds of the factors (M, q)
//           upper - upper bounds of the factors (M, q)
//
// See also: approximate_bounds.cpp, cora/nn/neural_network/verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: contSet/@conZonotope/approximateBoundsWithGPU.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Extremes ----------------------------------------------------------------------------------------

/// The maximum and the minimum of tensors, as aux_vmax and aux_vmin of floats: b where a <= b, else
/// a (and a, else b).
Tensor aux_vmax(const Tensor &a, const Tensor &b) { return Tensor::where(a.less_equal(b), b, a); }
Tensor aux_vmin(const Tensor &a, const Tensor &b) { return Tensor::where(a.less_equal(b), a, b); }


// The order of cora -------------------------------------------------------------------------------

/// The parts of A that every pass in the order `cora` reads: the signs and A with ones for zeros.
struct CoraParts {
    Tensor positive, negative, safe;
};

CoraParts aux_cora_parts(const Tensor &A) {
    const Tensor zero = A.zeros_like();
    // a row without a coefficient bounds nothing: divide by one, the quotient is not used
    return {A.greater(zero), A.less(zero), Tensor::where(A.equal(zero), A.ones_like(), A)};
}

/// One pass in the order `cora`: the bound of each factor by each row, the tightest over the rows.
std::pair<Tensor, Tensor> aux_pass_cora(const Tensor &A, const CoraParts &parts, const Tensor &b,
                                        const Tensor &bl, const Tensor &bu) {
    const Tensor low = bl.expand_dims(1), up = bu.expand_dims(1);
    // the least value of each term a_ij x_j (zero for a zero a_ij) and of the others in its row
    const Tensor terms = A.multiply(Tensor::where(parts.positive, low, up));
    const Tensor others = terms.sum(-1, true) - terms;
    const Tensor implied = (b.expand_dims(-1) - others).divide(parts.safe).maximum(low).minimum(up);
    // a negative coefficient gives a lower bound, a positive one an upper bound
    return {Tensor::where(parts.negative, implied, low).max(1),
            Tensor::where(parts.positive, implied, up).min(1)};
}


// The order of coralean ---------------------------------------------------------------------------

/// One pass in the order `coralean`: each row contracts the starting interval, the
/// sum of the other terms nested to the right, and the result is intersected with the running
/// interval.
std::pair<Tensor, Tensor> aux_pass_coralean(const Tensor &A, const Tensor &b, const Tensor &bl,
                                            const Tensor &bu) {
    const int64_t p = A.shape()[1], q = A.shape()[2];
    const Tensor eye = A.eye_like(q).reshape({1, q, q});
    Tensor Jl = bl, Ju = bu;
    for (int64_t i = 0; i < p; ++i) {
        const Tensor a = A.slice(1, i, i + 1).squeeze(1), d = b.slice(1, i, i + 1);
        // s_j: the sum over k != j of max(-a_k sup_k, -a_k inf_k), a zero in place of term j
        const Tensor term = aux_vmax(a.negative().multiply(bu), a.negative().multiply(bl));
        const Tensor s = Tensor::where(eye, eye.zeros_like(), term.expand_dims(1)).sum(-1);
        const Tensor c = d + s, zero = a.zeros_like();
        const Tensor inf =
            Tensor::where(a.less(zero), aux_vmax(bl, c.divide(a.negative()).negative()), bl);
        const Tensor sup = Tensor::where(zero.less(a), aux_vmin(bu, c.divide(a)), bu);
        Jl = aux_vmax(Jl, inf);
        Ju = aux_vmin(Ju, sup);
    }
    return {Jl, Ju};
}

/// One pass of the given order: the new bounds of the factors.
std::pair<Tensor, Tensor> aux_pass(FmOrder order, const Tensor &A, const CoraParts &parts,
                                   const Tensor &b, const Tensor &bl, const Tensor &bu) {
    switch (order) {
    case FmOrder::cora:
        return aux_pass_cora(A, parts, b, bl, bu);
    case FmOrder::coralean:
        return aux_pass_coralean(A, b, bl, bu);
    default:
        CORA_FAIL(Error::wrong_value, "fourier_motzkin: an unknown order");
    }
}

/// Whether a pass moved a bound of a member with a point (lower <= upper) by more than tighter.
bool aux_moved(const std::pair<Tensor, Tensor> &next, const Tensor &bl, const Tensor &bu,
               double tighter) {
    const Tensor lower_moved = (bl + tighter).less(next.first);
    const Tensor upper_moved = next.second.less(bu - tighter);
    return lower_moved.maximum(upper_moved)
               .multiply(next.first.less_equal(next.second))
               .max()
               .item() > 0;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_fourier_motzkin(const Tensor &A, const Tensor &b, Tensor bl,
                                               Tensor bu, int64_t passes, FmOrder order,
                                               double tighter) {
    // 1. the signs of A and A with ones for zeros, which the order `cora` reads in every pass
    const CoraParts parts = order == FmOrder::cora ? aux_cora_parts(A) : CoraParts{};
    // 2. passes, each tightening every factor bound by every row, until no bound moves
    for (int64_t pass = 0; pass < passes; ++pass) {
        // 2.a the bounds after one pass
        const std::pair<Tensor, Tensor> next = aux_pass(order, A, parts, b, bl, bu);
        // 2.b whether a bound of a member with a point moved
        const bool moved = aux_moved(next, bl, bu, tighter);
        // 2.c the tightened bounds
        bl = next.first;
        bu = next.second;
        if (!moved) {
            break;
        }
    }
    // 3. the bounds
    return {bl, bu};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
