// priv_contains_exact - which points a polytope in halfspace form holds, decided exactly
//
// Every row is decided in exact arithmetic: a_i x <= b_i and ae_i x = be_i, so that both answers
// are proofs: a point on the boundary is inside, one that misses a row by less than any tolerance
// is outside. The same code on every backend. Polytope::contains takes it for points at the
// tolerance 0; "inside" within a larger tolerance carries no certificate.
//
// Syntax:
//           std::vector<double> flags = priv_contains_exact(H, points);
//
// Inputs:
//           H - a single polytope in halfspace form, finite numbers
//           points - rows of n finite numbers
//
// Outputs:
//           flags - per point 1 if it lies in the polytope, else 0
//
// See also: Polytope::contains

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance
// CORALean: ContSet/HPolytope/Float/Operations/ContainsPoint.lean (without error boxes)
// CORA.cpp: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sign of a x - b in exact arithmetic.
int aux_sign(const Row &a, const Row &x, double b, ExactSum &sum) {
    sum.clear();
    sum.add(-b);
    for (std::size_t j = 0; j < x.size(); ++j) {
        sum.add_product(a[j], x[j]);
    }
    return sum.sign();
}

/// Whether x satisfies every inequality and every equality of H.
bool aux_holds(const HostH &H, const Row &x, ExactSum &sum) {
    for (std::size_t i = 0; i < H.b.size(); ++i) {
        if (aux_sign(H.A[i], x, H.b[i], sum) > 0) {
            return false;
        }
    }
    for (std::size_t i = 0; i < H.be.size(); ++i) {
        if (aux_sign(H.Ae[i], x, H.be[i], sum) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The flags of the points (N, n), one per row, against the halfspaces up to tol: 1 where the
/// offsets of the rows are at most tol and those of the equalities at most tol in magnitude
/// (A x on columns). At the tolerance 0 the rows are decided in exact arithmetic.
Tensor priv_flags_in_halfspaces(const Polytope::Constraints &C, const Tensor &points, double tol) {
    // 1. without a tolerance in exact arithmetic
    if (tol == 0) {
        return Tensor::like(points, priv_contains_exact(priv_host_h(C), priv_host_points(points)),
                            Shape{points.size(0)});
    }
    // 2. else the points as columns, each in until a row has it out
    const Tensor p = points.matrix_transpose();
    Tensor flags = points.full_like(Shape{points.size(0)}, 1.0);
    // 3. the inequalities
    if (C.b.numel() > 0) {
        flags = flags.minimum((C.A.matmul(p) - C.b.expand_dims(-1))
                                  .scalar_op(Tensor::Binary::less_equal, tol)
                                  .min(-2));
    }
    // 4. the equalities
    if (C.be.numel() > 0) {
        flags = flags.minimum((C.Ae.matmul(p) - C.be.expand_dims(-1))
                                  .abs()
                                  .scalar_op(Tensor::Binary::less_equal, tol)
                                  .min(-2));
    }
    // 5. the flags
    return flags;
}

std::vector<double> priv_contains_exact(const HostH &H, const Rows &points) {
    // 1. one exact sum, cleared per row
    ExactSum sum;
    // 2. a flag per point
    std::vector<double> flags;
    flags.reserve(points.size());
    // 3. decided row by row
    for (const Row &x : points) {
        flags.push_back(aux_holds(H, x, sum) ? 1.0 : 0.0);
    }
    // 4. the flags
    return flags;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
