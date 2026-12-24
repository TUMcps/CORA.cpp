// priv_enclosing_parallelotope - a parallelotope around the intersection of zonotopes
//
// The directions are the columns of a basis. Every member is mapped by the inverse basis, the boxes
// of the images are intersected, and the box of the intersection is mapped back as a zonotope with
// one generator per direction. A basis without a certified inverse is replaced by the axes. No
// linear program: the box of the intersection of the members' boxes, which may be wider than the
// intersection of the members.
//
// Syntax:
//           rows = priv_longest_rows(G);
//           Z = priv_enclosing_parallelotope(members, rows);
//           [inverse, ok] = priv_checked_inverse(A, left);
//
// Inputs:
//           G - generators as rows (h, n)
//           members - zonotopes of dimension n, not a batch
//           rows - the directions as rows (n, n)
//           A - a matrix (n, n)
//           left - whether the residual is |I - inverse A|, else |I - A inverse|
//
// Outputs:
//           Z - a zonotope that holds the intersection of the members
//
// Guarantee: outer
//
// See also: ZonoBundle::reduce_combined, ZonoBundle::shrink

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA bounds the intersection by linear programs (parallelotope of a polytope).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// priv_basis_inverse of a tensor (n, n): computed on the host, a constant of the gradient.
Tensor aux_host_inverse(const Tensor &A) {
    const int64_t n = A.shape()[0];
    const std::vector<double> data = A.detach().data();
    std::vector<std::vector<double>> rows(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        rows[i].assign(data.begin() + i * n, data.begin() + (i + 1) * n);
    }
    std::vector<double> flat;
    flat.reserve(data.size());
    for (const std::vector<double> &row : priv_basis_inverse(std::move(rows))) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return Tensor::like(A, flat, {n, n});
}

/// The bounds of the intersection of the boxes of the members mapped by M.
std::pair<Tensor, Tensor> aux_common_box(const std::vector<Zonotope> &members, const Tensor &M) {
    const Interval first = members.front().linear_map(M).interval();
    Tensor lower = first.inf(), upper = first.sup();
    for (std::size_t i = 1; i < members.size(); ++i) {
        const Interval next = members[i].linear_map(M).interval();
        lower = lower.maximum(next.inf());
        upper = upper.minimum(next.sup());
    }
    return {lower, upper};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_longest_rows(const Tensor &G) {
    // 1. the lengths of the generators
    const int64_t h = G.shape()[0], n = G.shape()[1], k = std::min(h, n);
    const std::vector<double> length = G.detach().square().sum(-1).sqrt().data();
    // 2. the generators, longest first, equal lengths in their order
    std::vector<int64_t> order(static_cast<std::size_t>(h));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return length[a] > length[b] || (length[a] == length[b] && a < b);
    });
    // 3. the first n of them, zero rows after them
    order.resize(static_cast<std::size_t>(k));
    return Tensor::concat({G.take(order, -2), G.zeros_like({n - k, n})}, 0);
}

std::pair<Tensor, bool> priv_checked_inverse(const Tensor &A, bool left) {
    // 1. the inverse
    const Tensor inverse = aux_host_inverse(A);
    // 2. the row sums of the residual
    const Tensor product = left ? inverse.matmul(A) : A.matmul(inverse);
    const std::vector<double> residual = (A.eye_like(A.shape()[0]) - product).abs().sum(-1).data();
    // 3. a NaN fails
    return {inverse,
            std::all_of(residual.begin(), residual.end(), [](double r) { return r <= 0.5; })};
}

Zonotope priv_enclosing_parallelotope(const std::vector<Zonotope> &members, const Tensor &rows) {
    // 1. the basis (columns) and its inverse, the axes without a certified inverse
    const Tensor given = rows.matrix_transpose(), axes = rows.eye_like(rows.shape()[0]);
    const auto [inverse, certified] = priv_checked_inverse(given, false);
    const Tensor basis = certified ? given : axes, back = certified ? inverse : axes;
    // 2. the members' boxes in its coordinates, intersected (the bounds cross where that is empty)
    const auto [lower, upper] = aux_common_box(members, back);
    // 3. the box, one generator per direction, mapped by the basis
    const Tensor c = (lower + upper) * 0.5, r = (upper - c).maximum(c - lower);
    return Zonotope(c, r.expand_dims(-1).diag()).linear_map(basis);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
