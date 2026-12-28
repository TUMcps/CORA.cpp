// priv_plus_ellipsoid_oa - the least ellipsoid of a family that contains a Minkowski sum
//
// For lambda_i > 0 with sum_i lambda_i = 1 the ellipsoid of the center sum_i q_i and the shape
//
//           Q = sum_i Q_i / lambda_i
//
// contains the sum of the ellipsoids (Cauchy-Schwarz). The weights of least volume solve [1]
//
//           max log det A   s.t.   [ I, A G; (A G)', diag(lambda_i I) ] psd,   sum_i lambda_i <= 1,
//
// G = [G_1, ..., G_N] the generators. Only the weights are taken from the solver: the result
// contains the sum for any of them, so its accuracy costs volume, never the enclosure.
//
// Syntax:
//           Ellipsoid E = priv_plus_ellipsoid_oa(list);
//
// Inputs:
//           list - nonempty ellipsoids of dimension n, at least one; points and flat ones too
//
// Outputs:
//           E - an ellipsoid that contains the sum, flat where the sum is
//
// Guarantee: outer
//
// See also: Ellipsoid::plus
//
// References:
//    [1] S. Boyd, L. El Ghaoui, E. Feron, V. Balakrishnan. "Linear Matrix Inequalities in System
//        and Control Theory", SIAM, 1994, Sec. 3.7.4.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoidOA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators (n, r_i) of the ellipsoids that are no points.
std::vector<Tensor> aux_generators(const std::vector<Ellipsoid> &list) {
    std::vector<Tensor> G;
    for (const Ellipsoid &E : list) {
        const Tensor Gi = priv_range_factor(E);
        if (Gi.shape()[1] > 0) {
            G.push_back(Gi);
        }
    }
    return G;
}

/// The sum of the centers.
Tensor aux_center(const std::vector<Ellipsoid> &list) {
    Tensor q = list.front().q();
    for (std::size_t i = 1; i < list.size(); ++i) {
        q = q + list[i].q();
    }
    return q;
}

/// The weights lambda_i of least volume, positive with the sum 1, for the generators (r, r_i).
std::vector<double> aux_weights(const std::vector<Tensor> &G) {
    // 1. the variables A and lambda
    const int64_t r = G.front().shape()[0], count = int64_t(G.size());
    SemidefVariables v(G.front(), r * (r + 1) / 2 + count);
    const Tensor A = v.symmetric(r);
    std::vector<Tensor> lambda, diagonal;
    Tensor rest = v.constant(A.ones_like({1, 1}));
    for (const Tensor &Gi : G) {
        lambda.push_back(v.scalar());
        rest = rest - lambda.back();
        diagonal.push_back(lambda.back().multiply(Gi.ones_like({1, Gi.shape()[1]})));
    }
    // 2. the program
    const Tensor AG = A.matmul(Tensor::concat(G, 1)), I = v.constant(A.eye_like(r));
    const Tensor weights = Tensor::concat(diagonal, -1).multiply(A.eye_like(AG.shape()[2]));
    const Tensor block = block_matrix({{I, AG}, {AG.matrix_transpose(), weights}});
    const SemidefProgResult result =
        semidefprog_optimal(v.minimize({}, {{A, 1.0}, {block}, {rest}}));
    // 3. the weights, scaled to the sum 1
    std::vector<double> values;
    values.reserve(lambda.size());
    for (const Tensor &l : lambda) {
        values.push_back(std::max(SemidefVariables::value(l, result).item(), machine_eps()));
    }
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    for (double &value : values) {
        value /= sum;
    }
    return values;
}

/// The shape sum_i G_i G_i' / lambda_i with the best weights, those of the coordinates of the hull
/// of all generators.
Tensor aux_shape(const std::vector<Tensor> &G) {
    // one ellipsoid keeps its shape
    if (G.size() == 1) {
        return G.front().matmul(G.front().matrix_transpose());
    }
    const Tensor all = Tensor::concat(G, 1);
    const HullFrame frame = priv_hull_frame(all.zeros_like({all.shape()[0], 1}), all);
    std::vector<Tensor> inside;
    inside.reserve(G.size());
    for (const Tensor &Gi : G) {
        inside.push_back(frame.N.matmul(Gi));
    }
    // the member of the family
    const std::vector<double> lambda = aux_weights(inside);
    Tensor Q = all.zeros_like({all.shape()[0], all.shape()[0]});
    for (std::size_t i = 0; i < G.size(); ++i) {
        Q = Q + G[i].matmul(G[i].matrix_transpose()) * (1.0 / lambda[i]);
    }
    return Q;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_plus_ellipsoid_oa(const std::vector<Ellipsoid> &list) {
    // 1. the center, exact, and the generators
    const Tensor q = aux_center(list);
    const std::vector<Tensor> G = aux_generators(list);
    // 2. points only: their sum
    if (G.empty()) {
        return {q, list.front().Q().zeros_like(), list.front().tol()};
    }
    // 3. the member of the family with the best weights
    return {q, aux_shape(G), list.front().tol()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
