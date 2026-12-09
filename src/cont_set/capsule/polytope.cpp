// polytope - a polytope that is the capsule, or contains it
//
// A point, a segment, a capsule in one dimension and the empty capsule are polytopes. Otherwise
// "outer" is the interval enclosure of the capsule in an orthonormal basis whose first vector is
// the direction of the generator (the identity for g = 0). Its offsets are the support values a'c +
// |a'g| + r |a|. A batch is refused.
//
// Syntax:
//           P = C.polytope();
//           P = C.polytope(method);
//
// Inputs:
//           C - a capsule of dimension n, not a batch
//           method - which polytope is returned for a capsule that is none (optional):
//             "exact" (default)   Error::no_exact_alg, a capsule with radius is no polytope
//             "outer"             the interval enclosure of the capsule in the basis of its segment
//             "inner"             Error::not_supported
//             a point, a segment and dimension 1 give the same polytope for every value
//
// Outputs:
//           P - the polytope
//
// See also: zonotope, ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The Gram-Schmidt basis of [g, the unit vectors but the one of the largest |g_i|]: orthonormal
/// columns, the first along g; the identity for g = 0.
Tensor aux_basis(const Tensor &g, const Tensor &eye) {
    const std::vector<double> gs = g.abs().data();
    const auto pivot = std::max_element(gs.begin(), gs.end()) - gs.begin();
    if (gs[static_cast<std::size_t>(pivot)] == 0.0) {
        return eye;
    }
    std::vector<Tensor> columns{g};
    for (int64_t j = 0; j < eye.shape().back(); ++j) {
        if (j != pivot) {
            columns.push_back(eye.slice(-1, j, j + 1));
        }
    }
    std::vector<Tensor> basis;
    for (const Tensor &b : columns) {
        // v = b - sum_l (q_l'b) q_l, the sum nested to the right
        Tensor v = b;
        if (!basis.empty()) {
            const Tensor Q = Tensor::concat(basis, -1);
            v = b - Q.matmul(Q.matrix_transpose().matmul(b));
        }
        basis.push_back(v.divide(priv_norm(v)));
    }
    return Tensor::concat(basis, -1);
}

/// Whether all entries of x are zero up to the machine precision.
bool aux_zero(const Tensor &x) {
    return priv_all(within_tol(x, x.zeros_like(), machine_eps(x.dtype())));
}

/// The interval of a capsule of dimension 1: |x - c| <= |g| + r.
Polytope aux_interval_polytope(const Capsule &C) {
    const Tensor reach =
        C.generator().expand_dims(-1).abs().add(C.r().expand_dims(-1).expand_dims(-1));
    return {Tensor::like(C.c().expand_dims(-1), {1.0, -1.0}, {2, 1}),
            Tensor::concat({C.c().expand_dims(-1) + reach, reach - C.c().expand_dims(-1)}, 0)
                .squeeze(-1)};
}

/// The polytope of a capsule without radius, B the orthonormal basis along g: the segment
/// |b1'x| <= |g|, and b'x = 0 for the other columns, shifted by c.
Polytope aux_segment_polytope(const Capsule &C, const Tensor &B) {
    const Tensor Bt = B.matrix_transpose();
    const Tensor A1 = Bt.slice(0, 0, 1), Ae = Bt.slice(0, 1, C.dim());
    const Tensor length = priv_norm(C.generator().expand_dims(-1)).reshape({1, 1});
    // the offsets on columns, then the polytope's vectors
    return {Tensor::concat({A1, A1.negative()}, 0),
            (Tensor::concat({length, length}, 0) +
             Tensor::concat({A1, A1.negative()}, 0).matmul(C.c().expand_dims(-1)))
                .squeeze(-1),
            Ae, Ae.matmul(C.c().expand_dims(-1)).squeeze(-1)};
}

/// The outer polytope of a capsule, B the orthonormal basis along g: the faces of the interval
/// enclosure of B, each at its support value a'c + |a'g| + r |a|, computed in this order.
Polytope aux_outer_polytope(const Capsule &C, const Tensor &B) {
    // the negated rows as 0 - B', so that a zero stays +0
    const Tensor Bt = B.matrix_transpose(), A = Tensor::concat({Bt, Bt.zeros_like() - Bt}, 0);
    const Tensor length = priv_norm(A.matrix_transpose()).reshape({2 * C.dim(), 1});
    return {A, (A.matmul(C.c().expand_dims(-1)) + A.matmul(C.generator().expand_dims(-1)).abs() +
                C.r().expand_dims(-1).expand_dims(-1).multiply(length))
                   .squeeze(-1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::polytope are wrong.
void aux_check_inputs(const std::string &method, const Capsule &self) {
    if (!(method == "exact" || method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "polytope: the method must be 'exact', 'outer' or 'inner', got '" + method + "'");
    }
    if (!(self.c().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: it supports a single capsule, not a batch"));
    }
    // a point, an interval and a segment are polytopes whatever the method
    if (self.is_empty() || self.dim() == 1 || aux_zero(self.r())) {
        return;
    }
    if (!(method != "exact")) {
        CORA_FAIL(Error::no_exact_alg,
                  std::string("polytope: a capsule is no polytope, use 'outer'"));
    }
    if (!(method != "inner")) {
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: the method 'inner' is not supported"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Capsule::polytope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, *this);
    }

    // 1. the empty capsule is the empty polytope
    if (is_empty()) {
        return Polytope::empty(dim());
    }
    // 2. in one dimension: an interval
    if (dim() == 1) {
        return aux_interval_polytope(*this);
    }
    // 3. a point: its own polytope
    if (aux_zero(gc()) && aux_zero(rc())) {
        return Polytope(c_.expand_dims(0));
    }
    // 4. orthonormal basis, its first column along the generator
    const Tensor B = aux_basis(gc(), cc().eye_like(dim()));
    // 5. without radius: a segment
    if (aux_zero(rc())) {
        return aux_segment_polytope(*this, B);
    }
    // 6. outer polytope: the interval enclosure of the basis, widened by the radius
    return aux_outer_polytope(*this, B);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
