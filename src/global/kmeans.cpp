// kmeans - k-means clustering of points, k-means++ seeding and Lloyd's iteration
//
// Each replicate seeds its centers by k-means++ [2] (the first uniformly, each next one with a
// probability proportional to the squared distance to the nearest center so far), then alternates
// the assignment of every point to its nearest center and the mean of every cluster [1] until no
// label changes. A cluster that empties keeps its center. The distances are tensor operations;
// only the labels and the draws are on the host.
//
// Syntax:
//           KMeans c = kmeans(points, k);
//           KMeans c = kmeans(points, k, options);
//
// Inputs:
//           points - the points (N, d), one per row
//           k - the number of clusters
//           options - KMeansOptions: replicates, iterations, seed and distance; optional
//
// Outputs:
//           c - the labels (N), the centers (k, d) and the sum of the distances
//
// See also: global/kmeans.h
//
// References:
//    [1] S. P. Lloyd. "Least squares quantization in PCM", IEEE Transactions on Information
//        Theory 28(2), 1982, pp. 129-137.
//    [2] D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
//        pp. 1027-1035.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's kmeans, which CORA calls, is not part of CORA.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/kmeans.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/error.h"
#include "cora/global/rng.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Distances ---------------------------------------------------------------------------------------

/// The squared distances (N, k) of the points (N, d) to the centers (k, d).
Tensor aux_distances(const Tensor &points, const Tensor &centers) {
    return (points.expand_dims(1) - centers.expand_dims(0)).square().sum(2);
}

/// The rows divided by their norm (zero rows stay zero).
Tensor aux_normalized(const Tensor &rows) {
    const Tensor norm = rows.square().sum(1, true).sqrt();
    return rows.divide(Tensor::where(norm.equal(norm.zeros_like()), norm.ones_like(), norm));
}


// Seeding and Iteration ---------------------------------------------------------------------------

/// The k-means++ centers (k, d) of the points.
Tensor aux_seed(const Tensor &points, int64_t k, Rng &rng) {
    const int64_t N = points.shape()[0];
    double u = 0;
    rng.uniform(&u, 1, 0, 1);
    std::vector<int64_t> chosen{std::min<int64_t>(N - 1, int64_t(u * double(N)))};
    while (int64_t(chosen.size()) < k) {
        // the squared distance to the nearest chosen center, then a draw weighted by it
        const std::vector<double> d = aux_distances(points, points.take(chosen, 0)).min(1).data();
        double total = 0;
        for (const double x : d) {
            total += x;
        }
        rng.uniform(&u, 1, 0, total);
        int64_t next = 0;
        double acc = 0;
        for (; next < N - 1; ++next) {
            acc += d[std::size_t(next)];
            if (acc > u && d[std::size_t(next)] > 0) {
                break;
            }
        }
        // all points coincide with the centers: any further point
        if (total == 0) {
            next = int64_t(chosen.size()) % N;
        }
        chosen.push_back(next);
    }
    return points.take(chosen, 0);
}

/// One replicate: Lloyd's iteration from the seeded centers.
KMeans aux_replicate(const Tensor &points, int64_t k, int iterations, Rng &rng) {
    const int64_t N = points.shape()[0];
    KMeans c;
    c.centers = aux_seed(points, k, rng);
    for (int it = 0; it <= iterations; ++it) {
        // the nearest center of every point
        const Tensor dist = aux_distances(points, c.centers);
        const std::vector<double> lab = dist.argmin(1).data();
        std::vector<int64_t> labels(lab.size());
        std::transform(lab.begin(), lab.end(), labels.begin(), [](double l) { return int64_t(l); });
        const bool changed = labels != c.labels;
        c.labels = labels;
        c.cost = dist.min(1).sum().item();
        if (!changed || it == iterations) {
            break;
        }
        // the mean of every cluster, the old center for an empty one
        std::vector<double> onehot(std::size_t(N * k), 0.0), counts(std::size_t(k), 0.0);
        for (int64_t i = 0; i < N; ++i) {
            onehot[std::size_t(labels[std::size_t(i)] * N + i)] = 1.0;
            counts[std::size_t(labels[std::size_t(i)])] += 1.0;
        }
        const Tensor S = Tensor::like(points, onehot, {k, N}).matmul(points);
        std::vector<double> inv(static_cast<std::size_t>(k)), empty(static_cast<std::size_t>(k));
        for (int64_t j = 0; j < k; ++j) {
            inv[std::size_t(j)] = counts[std::size_t(j)] > 0 ? 1.0 / counts[std::size_t(j)] : 0.0;
            empty[std::size_t(j)] = counts[std::size_t(j)] > 0 ? 0.0 : 1.0;
        }
        c.centers = S.multiply(Tensor::like(points, inv, {k, 1})) +
                    c.centers.multiply(Tensor::like(points, empty, {k, 1}));
    }
    return c;
}

// Raises if the points are no matrix (N, d), k is not in 1..N, or the distance is unknown.
void aux_check_kmeans(const Tensor &points, int64_t k, const KMeansOptions &options) {
    const int64_t N = points.ndim() == 2 ? points.shape()[0] : 0;
    if (points.ndim() != 2 || k < 1 || k > N) {
        CORA_FAIL(Error::wrong_value, "kmeans: needs points (N, d) and 1 <= k <= N");
    }
    if (options.distance != "sqeuclidean" && options.distance != "cosine") {
        CORA_FAIL(Error::wrong_value, "kmeans: distance must be 'sqeuclidean' or 'cosine'");
    }
}

// The clustering of least cost among the replicates; the first one wins a tie.
KMeans aux_best_replicate(const Tensor &X, int64_t k, const KMeansOptions &options, Rng &rng) {
    KMeans best;
    best.cost = std::numeric_limits<double>::infinity();
    for (int r = 0; r < std::max(1, options.replicates); ++r) {
        KMeans c = aux_replicate(X, k, options.iterations, rng);
        if (c.cost < best.cost) {
            best = std::move(c);
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

KMeans kmeans(const Tensor &points, int64_t k, const KMeansOptions &options) {
    // 1. the points and the options are valid
    aux_check_kmeans(points, k, options);
    // 2. cosine distance clusters the normalized points
    const Tensor X = options.distance == "cosine" ? aux_normalized(points) : points;
    // 3. the starting points of the replicates
    Rng rng(options.seed);
    // 4. the replicate of least cost
    return aux_best_replicate(X, k, options, rng);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
