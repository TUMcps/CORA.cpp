// lplus - ellipsoids for the Minkowski sum of ellipsoids in given directions
//
// For each direction l, the ellipsoid that touches the sum in l: "outer" the ellipsoid that
// contains the sum, with the shape (sum_i s_i) sum_i Q_i / s_i, s_i = sqrt(l' Q_i l) (terms with
// s_i zero are left out); "inner" the ellipsoid inside the sum, with the shape (sum_i T_i
// Q_i^(1/2))' (sum_i T_i Q_i^(1/2)), T_i the orthogonal matrix that turns Q_i^(1/2) l to the
// direction of Q_1^(1/2) l. The intersection of the outer ones over all directions is an outer
// approximation of the sum, the first inner one an inner approximation. A single ellipsoid is
// returned as it is.
//
// Syntax:
//           std::vector<Ellipsoid> E = Ellipsoid::lplus(list, L);
//           std::vector<Ellipsoid> E = Ellipsoid::lplus(list, L, method);
//
// Inputs:
//           list - ellipsoids of dimension n, single and not empty; at least one
//           L - directions (k, n), one per row, of any length
//           method - which ellipsoids are returned (optional):
//             "outer" (default)   each contains the sum
//             "inner"             each lies in the sum
//
// Outputs:
//           E - the ellipsoid of every direction, in the order of the rows of L
//
// Guarantee: outer
//
// See also: plus, lmink_diff
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal Toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_lplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The symmetric square root of the positive semidefinite Q.
Tensor aux_root(const Tensor &Q) {
    const auto eig = Q.eigh();
    return eig.second.multiply(eig.first.maximum(0.0).sqrt().matrix_transpose())
        .matmul(eig.second.matrix_transpose());
}

/// The ellipsoid that contains the sum in the direction l (n, 1): the sum of the centers and
/// (sum s_i) sum Q_i / s_i.
Ellipsoid aux_outer(const std::vector<Ellipsoid> &list, const Tensor &l) {
    const Tensor &first = list.front().Q();
    Tensor center = first.zeros_like({list.front().dim()}), shape = first.zeros_like(first.shape());
    double total = 0.0;
    for (const Ellipsoid &E : list) {
        const double s = l.matrix_transpose().matmul(E.Q()).matmul(l).sqrt().item();
        center = center + E.q();
        total += s;
        shape = within_tol(s, 0.0, E.tol()) ? shape : shape + E.Q() / s;
    }
    return {center, shape * total, list.front().tol()};
}

/// The ellipsoid inside the sum in the direction l (n, 1).
Ellipsoid aux_inner(const std::vector<Ellipsoid> &list, const Tensor &l) {
    const Tensor x = aux_root(list.front().Q()).matmul(l);
    Tensor center = list.front().q().zeros_like(), factor = list.front().Q().zeros_like();
    for (const Ellipsoid &E : list) {
        const Tensor root = aux_root(E.Q());
        center = center + E.q();
        factor = factor + priv_vecalign(x, root.matmul(l)).matmul(root);
    }
    return {center, factor.matrix_transpose().matmul(factor), list.front().tol()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::lplus are wrong.
void aux_check_inputs(const std::vector<Ellipsoid> &list, const Tensor &L,
                      const std::string &method) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(!list.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("the list of ellipsoids is empty"));
    }
    if (!(L.defined() && L.ndim() == 2 && L.shape()[1] == list.front().dim())) {
        CORA_FAIL(Error::wrong_value, "L must have " + std::to_string(list.front().dim()) +
                                          " columns, one row per direction");
    }
    for (const Ellipsoid &E : list) {
        priv_check_pair(list.front(), E);
    }
}

/// The ellipsoid of each row of the directions L.
std::vector<Ellipsoid> aux_per_direction(const std::vector<Ellipsoid> &list, const Tensor &L,
                                         const std::string &method) {
    std::vector<Ellipsoid> out;
    out.reserve(std::size_t(L.shape()[0]));
    for (int64_t i = 0; i < L.shape()[0]; ++i) {
        const Tensor l = L.slice(0, i, i + 1).matrix_transpose();
        out.push_back(method == "outer" ? aux_outer(list, l) : aux_inner(list, l));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Ellipsoid> Ellipsoid::lplus(const std::vector<Ellipsoid> &list, const Tensor &L,
                                        const std::string &method) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(list, L, method);
    }

    // 1. one ellipsoid is its own sum
    if (list.size() == 1) {
        return std::vector<Ellipsoid>(std::size_t(L.shape()[0]), list.front());
    }
    // 2. the ellipsoid of each direction
    return aux_per_direction(list, L, method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
