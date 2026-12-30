// priv_reduce_helpers - the generators that a reduction keeps and those it boxes, and its boxes
//
// The zero generators are dropped. With more than n * order of them, the (count - n (order - 1))
// generators of smallest Girard metric ||g||_1 - ||g||_inf are picked to be reduced (the smallest
// first, a tie to the first), the others stay in their order; otherwise all stay.
//
// Syntax:
//           auto [unreduced, picked] = priv_picked_generators(G, order);
//           Tensor nonzero = priv_nonzero_generators(G);
//           std::vector<int64_t> ind = priv_smallest(values, k);
//           std::vector<int64_t> rest = priv_complement(count, ind);
//           Tensor box = priv_box_in_directions(P, Gred);
//           Tensor stacked = priv_stack_rows(A, B);
//           Tensor centers = priv_kmeans_filter(G, rem);
//           Rotation r = priv_evaluate_rotations(V, delta_angle);
//
// Inputs:
//           G - generators, one per row (m, n)
//           values - numbers on the host
//           order - the order of the reduced zonotope, at least 1
//           k - how many indices
//           count - the number of rows
//           ind - indices in [0, count)
//           P - n generators as rows (n, n), the directions of a parallelotope
//           Gred - the generators to enclose, one per row (r, n)
//           A - generators, one per row, may have no rows
//           B - generators, one per row, may have no rows
//           rem - how many generators remain
//           V - points, one per row (N, n)
//           delta_angle - the angle of the rotations in radians
//
// Outputs:
//           unreduced - the generators that stay (k, n)
//           picked - the generators to reduce (r, n), no rows if there are few enough
//           nonzero - the rows of G that are not zero
//           ind - the indices of the k smallest values, the smallest first, a tie to the first
//           rest - the indices in [0, count) that are not in ind, in order
//           box - the generators diag(d) P (n, n) of the parallelotope in the directions P that
//             contains the zonotope of Gred: d is the sum of |Gred P^+| over the generators
//           stacked - the rows of A, then those of B
//           centers - the centers of rem k-means clusters of the generators (rem, n)
//           r - the plane (0-based first coordinate of the pair of neighbouring coordinates), the
//             relative reduction of the volume of the box and the direction (1 or -1) of the
//             rotation of V that shrinks the box of the points most
//
// See also: Zonotope::reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceGirard.m
// CORA: contSet/@zonotope/private/priv_kmeansFilter.m
// CORA: contSet/@zonotope/private/priv_evaluateRotations.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/kmeans.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The indices of the rows of G (m, n) that are not zero.
std::vector<int64_t> aux_nonzero_rows(const Tensor &G) {
    const std::vector<double> size = G.detach().abs().sum(-1).data();
    std::vector<int64_t> keep;
    for (std::size_t j = 0; j < size.size(); ++j) {
        if (size[j] > 0) {
            keep.push_back(int64_t(j));
        }
    }
    return keep;
}

/// The Girard metric ||g||_1 - ||g||_inf of each row of G (m, n).
std::vector<double> aux_metric(const Tensor &G) {
    const Tensor values = G.detach().abs();
    return (values.sum(-1) - values.max(-1)).data();
}


// Boxes -----------------------------------------------------------------------------------------

/// The volume of the box around the points (N, n).
double aux_box_volume(const Tensor &points) {
    return (points.max(0) - points.min(0)).prod(-1).item();
}

/// The indices in [0, count) that are not in ind, in order.
std::vector<int64_t> aux_unlisted(int64_t count, const std::vector<int64_t> &ind) {
    std::vector<bool> listed(static_cast<std::size_t>(count), false);
    for (const int64_t j : ind) {
        listed[std::size_t(j)] = true;
    }
    std::vector<int64_t> rest;
    for (int64_t j = 0; j < count; ++j) {
        if (!listed[std::size_t(j)]) {
            rest.push_back(j);
        }
    }
    return rest;
}

/// The rotation by `angle` in the plane of the coordinates i and i + 1 of n, as a matrix (n, n).
Tensor aux_plane_rotation(const Tensor &like, int64_t n, int64_t i, double angle) {
    std::vector<double> R(std::size_t(n * n), 0.0);
    for (int64_t k = 0; k < n; ++k) {
        R[std::size_t(k * n + k)] = 1.0;
    }
    R[std::size_t(i * n + i)] = std::cos(angle);
    R[std::size_t(i * n + i + 1)] = -std::sin(angle);
    R[std::size_t((i + 1) * n + i)] = std::sin(angle);
    R[std::size_t((i + 1) * n + i + 1)] = std::cos(angle);
    return Tensor::like(like, R, {n, n});
}

/// The volumes of the box of the points turned by `angle` in each plane of two neighbours.
std::vector<double> aux_turned_volumes(const Tensor &V, double angle) {
    const int64_t n = V.shape()[1];
    std::vector<double> volumes;
    for (int64_t i = 0; i + 1 < n; ++i) {
        const Tensor turned = V.matmul(aux_plane_rotation(V, n, i, angle).matrix_transpose());
        volumes.push_back(aux_box_volume(turned));
    }
    return volumes;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_products(const Tensor &G) {
    // 1. the largest entry
    const double largest = G.numel() > 0 ? G.detach().abs().max().item() : 0.0;
    // 2. out of the range of products of two or more entries
    if (largest > 0x1p500 || (largest > 0 && largest < 0x1p-500)) {
        CORA_FAIL(Error::wrong_value,
                  "the generators are beyond 2^500 or all below 2^-500, where the products of "
                  "this method overflow or vanish; use reduce('girard', order)");
    }
}

Tensor priv_nonzero_generators(const Tensor &G) {
    // 1. the rows that are not zero
    return G.take(aux_nonzero_rows(G), -2);
}

std::pair<Tensor, Tensor> priv_picked_generators(const Tensor &G, int order) {
    // 1. the nonzero generators
    const Tensor nonzero = priv_nonzero_generators(G);
    // 2. how many there are, and the dimension
    const int64_t count = nonzero.shape()[0], n = nonzero.shape()[1];
    // 3. few enough: none is reduced
    if (count <= n * order) {
        return {nonzero, nonzero.take(std::vector<int64_t>{}, -2)};
    }
    // 4. the picked: the smallest metric first, all above the unreduced ones
    const std::vector<int64_t> picked = priv_smallest(aux_metric(nonzero), count - n * (order - 1));
    // 5. the others stay in their order
    return {nonzero.take(priv_complement(count, picked), -2), nonzero.take(picked, -2)};
}

std::vector<int64_t> priv_smallest(const std::vector<double> &values, int64_t k) {
    // 1. the indices of the values
    std::vector<int64_t> index(values.size());
    std::iota(index.begin(), index.end(), int64_t(0));
    // 2. the smallest value first, a tie to the first
    std::sort(index.begin(), index.end(), [&](int64_t a, int64_t b) {
        const double x = values[std::size_t(a)], y = values[std::size_t(b)];
        return x < y || (x == y && a < b);
    });
    // 3. the first k
    index.resize(std::size_t(std::min<int64_t>(k, int64_t(index.size()))));
    return index;
}

std::vector<int64_t> priv_complement(int64_t count, const std::vector<int64_t> &ind) {
    // 1. the indices that are not listed, in order
    return aux_unlisted(count, ind);
}

Tensor priv_box_in_directions(const Tensor &P, const Tensor &Gred) {
    // 1. the generators in the coordinates of the directions (Gred P^+, one per row)
    const Tensor coordinates = Gred.matmul(P.pinv());
    // 2. the box of them: one radius per direction
    const Tensor radius = coordinates.abs().sum(-2).expand_dims(-1);
    // 3. the directions scaled by their radii
    return P.multiply(radius);
}

Tensor priv_stack_rows(const Tensor &A, const Tensor &B) {
    // 1. a side without rows is the other
    if (A.shape()[0] == 0) {
        return B;
    }
    // 2. the rows of A, then those of B
    return B.shape()[0] == 0 ? A : Tensor::concat({A, B}, -2);
}

Tensor priv_kmeans_filter(const Tensor &G, int64_t rem) {
    // 1. the centers of rem clusters
    return kmeans(G, rem).centers;
}

Rotation priv_evaluate_rotations(const Tensor &V, double delta_angle) {
    // 1. the volume of the box of the points, and of the points turned each way in each plane
    const double original = aux_box_volume(V);
    const std::vector<double> up = aux_turned_volumes(V, delta_angle);
    const std::vector<double> down = aux_turned_volumes(V, -delta_angle);
    // 2. the smallest volume of each way, the positive rotation first on a tie
    const int64_t up_axis = priv_smallest(up, 1)[0], down_axis = priv_smallest(down, 1)[0];
    const bool positive = up[std::size_t(up_axis)] < down[std::size_t(down_axis)];
    // 3. the plane, the relative reduction and the direction
    const int64_t axis = positive ? up_axis : down_axis;
    const double best = positive ? up[std::size_t(axis)] : down[std::size_t(axis)];
    return {axis, (original - best) / original, positive ? 1 : -1};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
