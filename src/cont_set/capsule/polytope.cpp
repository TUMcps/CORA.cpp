// polytope - a polytope of a capsule, as CORA's capsule.polytope
//
// Exact for the empty capsule, one dimension, a point and a segment; else "outer" is the box around
// the capsule in an orthonormal basis whose first vector is the generator's direction. The basis
// is CORA's Gram-Schmidt, the identity for g = 0 where CORA divides by 0 (cora-differences.md). The
// offsets are the support values a'c + |a'g| + r |a|, as CORALean's boundDotUp.
//
// Syntax:
//           P = C.polytope();   P = C.polytope(method);
//
// Inputs:
//           method - "exact" (default), "outer" or "inner"
//
// Outputs:
//           P - the polytope
//
// See also: zonotope, ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

#include <algorithm>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's gramSchmidt of [g, the unit vectors but the one of the largest |g_i|]: orthonormal
/// columns, the first along g; the identity for g = 0.
Tensor aux_basis(const Tensor &g, const Tensor &eye) {
    const std::vector<double> gs = g.abs().data();
    const auto pivot = std::max_element(gs.begin(), gs.end()) - gs.begin();
    if (gs[static_cast<std::size_t>(pivot)] == 0.0) return eye;
    std::vector<Tensor> columns{g};
    for (int64_t j = 0; j < eye.shape().back(); ++j)
        if (j != pivot) columns.push_back(eye.slice(-1, j, j + 1));
    std::vector<Tensor> basis;
    for (const Tensor &b : columns) {
        // v = b - sum_l (q_l'b) q_l, the sum nested to the right as CORALean's sumUp
        Tensor v = b;
        if (!basis.empty()) {
            const Tensor Q = Tensor::concat(basis, -1);
            v = b - Q.matmul(Q.matrix_transpose().matmul(b));
        }
        basis.push_back(v.divide(priv_norm(v)));
    }
    return Tensor::concat(basis, -1);
}

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::polytope are wrong.
void aux_check_inputs(const std::string &method, const Tensor &cc) {
    if (!(method == "exact" || method == "outer" || method == "inner"))
        CORA_FAIL(Error::wrong_value,
                  "polytope: the method must be 'exact', 'outer' or 'inner', got '" + method + "'");
    if (!(cc.ndim() == 2))
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: it supports a single capsule, not a batch"));
}

/// Raises if the inputs of Capsule::polytope are wrong.
void aux_check_late(const std::string &method) {
    if (!(method != "exact"))
        CORA_FAIL(Error::no_exact_alg,
                  std::string("polytope: a capsule is no polytope, use 'outer'"));
    if (!(method != "inner"))
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: the method 'inner' is not supported"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Capsule::polytope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(method, cc());

    const int64_t n = dim();
    if (is_empty()) return Polytope::empty(n);
    const double eps = machine_eps(cc().dtype());
    const auto zero = [&](const Tensor &x) { return priv_all(within_tol(x, x.zeros_like(), eps)); };
    if (n == 1) {
        // an interval: |x - c| <= |g| + r
        const Tensor reach = gc().abs().add(rc());
        return {Tensor::like(cc(), {1.0, -1.0}, {2, 1}),
                Tensor::concat({cc() + reach, reach - cc()}, 0).squeeze(-1)};
    }
    if (zero(gc()) && zero(rc())) return Polytope(c_.expand_dims(0));
    // the orthonormal basis B, its first column along g
    const Tensor B = aux_basis(gc(), cc().eye_like(n));
    // the negated rows as 0 - B', so that a zero stays +0 as CORALean prints it
    const Tensor Bt = B.matrix_transpose(), A = Tensor::concat({Bt, Bt.zeros_like() - Bt}, 0);
    if (zero(rc())) {
        // the segment: |b1'x| <= |g|, and b'x = 0 for the other columns, shifted by c
        const Tensor A1 = Bt.slice(0, 0, 1), Ae = Bt.slice(0, 1, n);
        const Tensor length = priv_norm(gc()).reshape({1, 1});
        // the offsets on CORA's columns, then the polytope's vectors
        return {Tensor::concat({A1, A1.negative()}, 0),
                (Tensor::concat({length, length}, 0) +
                 Tensor::concat({A1, A1.negative()}, 0).matmul(cc()))
                    .squeeze(-1),
                Ae, Ae.matmul(cc()).squeeze(-1)};
    }

    if (checks.on()) aux_check_late(method);

    // the support values a'c + |a'g| + r |a| of the rows, in this order as CORALean's boundDotUp
    const Tensor length = priv_norm(A.matrix_transpose()).reshape({2 * n, 1});
    return {A, (A.matmul(cc()) + A.matmul(gc()).abs() + rc().multiply(length)).squeeze(-1)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
