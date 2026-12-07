// kmeans - k-means clustering of points, k-means++ seeding and Lloyd's iteration
//
// The clustering of the conformance constraints (recursive "unsico") and of the local models of
// hybrid identification. The distances of all points to all centers are one tensor operation, so
// the clustering runs on the device of the points; the seeding draws from a seeded Rng, so it is
// deterministic. The best of several replicates (the least sum of distances) is kept.
//
// Syntax:
//           KMeans c = kmeans(points, k);
//           KMeans c = kmeans(points, k, {.replicates = 10});
//
// References:
//    [1] S. P. Lloyd. "Least squares quantization in PCM", IEEE Transactions on Information
//        Theory 28(2), 1982, pp. 129-137.
//    [2] D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
//        pp. 1027-1035.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's kmeans, which CORA calls, is not part of CORA.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora {

/// The options: the replicates, the most iterations of each, the seed, and the distance
/// ("sqeuclidean", or "cosine": the points and centers normalized first).
struct KMeansOptions {
    int replicates = 10;
    int iterations = 100;
    uint64_t seed = 0;
    std::string distance = "sqeuclidean";
};

/// The clusters: the label of every point (N), the centers (k, d) and the sum of the distances.
struct KMeans {
    std::vector<int64_t> labels;
    Tensor centers;
    double cost = 0;
};

/// The k clusters of the points (N, d), k <= N.
KMeans kmeans(const Tensor &points, int64_t k, const KMeansOptions &options = {});

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
