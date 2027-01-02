// reduce_cluster - fewer generators for a zonotope, the picked generators clustered by direction
//
// The picked generators (smallest Girard metric) are turned to the same half-space and clustered
// into n clusters by their direction (k-means with the cosine distance, fixed seed, k-means++
// seeding). The cluster centers, scaled to the mean squared length of their cluster, are the
// directions P; the picked generators are enclosed by the box in these directions, the others stay.
// If the directions are dependent, Girard's method is used. Only option 1 (k-means) is supported.
// The result contains the zonotope and has at most order * n generators. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_cluster();
//           Zred = Z.reduce_cluster(order);
//           Zred = Z.reduce_cluster(order, option);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//           option - the clustering method; only 1 (k-means) is available, optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_meth_c
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Anna Kopetzki
// CORA: contSet/@zonotope/private/priv_reduceCluster.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include "global/kmeans.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The generators G (r, n) with each one negated whose first nonzero entry is negative.
Tensor aux_same_half_space(const Tensor &G) {
    const std::vector<double> flat = G.detach().data();
    const int64_t n = G.shape()[1];
    std::vector<double> sign(std::size_t(G.shape()[0]), 1.0);
    for (std::size_t i = 0; i < sign.size(); ++i) {
        for (int64_t k = 0; k < n; ++k) {
            const double v = flat[i * std::size_t(n) + std::size_t(k)];
            if (v != 0.0) {
                sign[i] = v < 0 ? -1.0 : 1.0;
                break;
            }
        }
    }
    return G.multiply(Tensor::like(G, sign, {G.shape()[0], 1}));
}

/// The directions of the clusters (n, n), each scaled by the mean squared length of its cluster.
Tensor aux_directions(const Tensor &G, int64_t n) {
    // 1. the clusters of the generators by their direction
    cora::KMeansOptions options;
    options.distance = "cosine";
    options.seed = 1;
    const cora::KMeans clusters = cora::kmeans(aux_same_half_space(G).detach(), n, options);
    // 2. the mean squared length of the members of each cluster, 1 for an empty cluster
    const std::vector<double> squared = G.detach().square().sum(-1).data();
    std::vector<double> sum(std::size_t(n), 0.0), count(std::size_t(n), 0.0);
    for (std::size_t i = 0; i < squared.size(); ++i) {
        sum[std::size_t(clusters.labels[i])] += squared[i];
        count[std::size_t(clusters.labels[i])] += 1.0;
    }
    std::vector<double> weight(std::size_t(n), 1.0);
    for (std::size_t k = 0; k < weight.size(); ++k) {
        weight[k] = count[k] > 0 ? sum[k] / count[k] : 1.0;
    }
    // 3. the centers scaled by them
    return clusters.centers.multiply(Tensor::like(G, weight, {n, 1}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_cluster are wrong.
void aux_check_inputs(const Tensor &G, int order, int option) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
    if (!(option == 1)) {
        CORA_FAIL(Error::not_supported, "the cluster method " + std::to_string(option) +
                                            " is not available, only 1 (k-means)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_cluster(int order, int option) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order, option);
    }

    // 1. the generators that stay and those that are reduced
    const auto [unreduced, picked] = priv_picked_generators(G_, order);
    // 2. nothing to reduce
    if (picked.shape()[0] == 0) {
        return *this;
    }
    // 3. the directions of the clusters; dependent ones cannot be inverted
    const Tensor P = aux_directions(picked, dim());
    // 4. dependent directions: Girard's method
    if (P.detach().matrix_rank() < dim()) {
        return reduce(order);
    }
    // 5. the picked generators in the box of those directions, after the ones that stay
    return priv_kept_and_box(*this, unreduced, priv_box_in_directions(P, picked));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
