// test_kmeans - k-means clustering: separated clusters, determinism, the cosine distance
//
// Three well-separated clusters of random points (fixed seed) are found exactly (up to the order
// of the labels) and their centers are the means; the same seed gives the same clustering; one
// cluster is the mean of all points; the cosine distance groups points by direction; wrong
// arguments are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "global/kmeans.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 3 clusters of 20 points each around (0, 0), (10, 0) and (0, 10), the label of every point.
std::pair<Tensor, std::vector<int64_t>> aux_points(Rng &rng) {
    std::vector<double> pts;
    std::vector<int64_t> truth;
    const double centers[3][2] = {{0, 0}, {10, 0}, {0, 10}};
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 20; ++i) {
            double e[2];
            rng.normal(e, 2, 0.5);
            pts.push_back(centers[c][0] + e[0]);
            pts.push_back(centers[c][1] + e[1]);
            truth.push_back(c);
        }
    }
    return {test::vec(pts).reshape(Shape{60, 2}), truth};
}

/// Finds separated clusters.
void finds_separated_clusters(const std::string &b) {
    Rng rng(3);
    const auto [X, truth] = aux_points(rng);
    const KMeans c = kmeans(X, 3, {.seed = 5});
    // the labels equal the truth up to a permutation: each true cluster has one label
    bool same = true;
    for (int t = 0; t < 3; ++t) {
        std::set<int64_t> labels;
        for (std::size_t i = 0; i < truth.size(); ++i) {
            if (truth[i] == t) {
                labels.insert(c.labels[i]);
            }
        }
        same = same && labels.size() == 1;
    }
    check(same, b + ": the clusters are found");
    // every center is the mean of its points
    bool means = true;
    for (int64_t j = 0; j < 3; ++j) {
        std::vector<int64_t> mine;
        for (std::size_t i = 0; i < c.labels.size(); ++i) {
            if (c.labels[i] == j) {
                mine.push_back(int64_t(i));
            }
        }
        means = means && test::close(c.centers.slice(0, j, j + 1).squeeze(0),
                                     X.take(mine, 0).mean(0), 1e-12);
    }
    check(means, b + ": the centers are the means");
    // the same seed, the same clustering; one cluster is the mean of all
    check(kmeans(X, 3, {.seed = 5}).labels == c.labels, b + ": deterministic");
    check(test::close(kmeans(X, 1).centers.squeeze(0), X.mean(0), 1e-12), b + ": one cluster");
}

/// The cosine distance groups by direction.
void cosine_groups_by_direction(const std::string &b) {
    // points along (1, 0) and along (0, 1) at very different lengths
    const Tensor X = test::vec({1, 0.01, 100, 2, 0.01, 1, 3, 200, 50, 0.4}).reshape(Shape{5, 2});
    const KMeans c = kmeans(X, 2, {.distance = "cosine"});
    check(c.labels[0] == c.labels[1] && c.labels[1] == c.labels[4] && c.labels[2] == c.labels[3] &&
              c.labels[0] != c.labels[2],
          b + ": by direction");
}

/// Wrong arguments are refused.
void wrong_arguments_are_refused(const std::string &b) {
    const Tensor X = test::vec({0, 1, 2}).reshape(Shape{3, 1});
    check(test::raises([&] { kmeans(X, 4); }, Error::wrong_value), b + ": more clusters");
    check(test::raises([&] { kmeans(X, 0); }, Error::wrong_value), b + ": no cluster");
    check(test::raises([&] { kmeans(X, 2, {.distance = "taxicab"}); }, Error::wrong_value),
          b + ": the distance");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        finds_separated_clusters(b);
        cosine_groups_by_direction(b);
        wrong_arguments_are_refused(b);
    });
    return test::finish("kmeans");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
