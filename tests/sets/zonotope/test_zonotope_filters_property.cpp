// test_zonotope_filters_property - the filters and rotations of zonotopes on random data
//
// The length filter keeps the longest generators, the volume filters the subsets of the largest
// determinant and then of the least enclosing volume, which is never below the volume of the
// zonotope. The k-means filter gives the means of separated groups, the rotation is the one of the
// smallest box, and the vertex enumeration accepts a zonotope that is inside by construction and
// refuses one that leaves the other.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonotope/private/priv_lengthFilter.m
// CORA: contSet/@zonotope/private/priv_generatorVolumeFilter.m
// CORA: contSet/@zonotope/private/priv_volumeFilter.m
// CORA: contSet/@zonotope/private/priv_kmeansFilter.m
// CORA: contSet/@zonotope/private/priv_evaluateRotations.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_vertexEnumeration.m
// PROPERTY: contSet/@zonotope/private/priv_lengthFilter.m
// PROPERTY: contSet/@zonotope/private/priv_generatorVolumeFilter.m
// PROPERTY: contSet/@zonotope/private/priv_volumeFilter.m
// PROPERTY: contSet/@zonotope/private/priv_kmeansFilter.m
// PROPERTY: contSet/@zonotope/private/priv_evaluateRotations.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_vertexEnumeration.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// The determinant of the columns a and b of the 2 x h matrix G, row by row.
double det2(const Vector &G, std::size_t h, std::size_t a, std::size_t b) {
    return G[a] * G[h + b] - G[b] * G[h + a];
}

/// The longest generators (columns) are kept, the subsets of the largest |det| shortlisted and the
/// one of the least volume picked.
void volume_filters_pick_the_best_subsets() {
    Rng rng(71);
    for (int t = 0; t < 10; ++t) {
        const std::size_t h = std::size_t(3 + t % 4);
        const Vector G = rng.uniform(2 * h, -1, 1);
        const Tensor Gt = Tensor::from_data(G, {2, int64_t(h)});
        // the length filter
        const int length = 2 + t % 3;
        const std::vector<double> kept = priv_longest_generators(Gt, length).data();
        const auto size = [&](std::size_t j) { return std::hypot(G[j], G[h + j]); };
        check(kept.size() == std::min<std::size_t>(std::size_t(length), h),
              "lengthFilter: how many are kept");
        for (std::size_t j = 0; j < h; ++j) {
            const bool is_kept = std::find(kept.begin(), kept.end(), double(j)) != kept.end();
            for (const double k : kept) {
                check(is_kept || size(j) <= size(std::size_t(k)), "lengthFilter: the longest");
            }
        }
        // the subsets of 2 of all, and their determinants
        const Tensor all = priv_longest_generators(Gt, int(h));
        const Tensor members = priv_subsets(all, 2);
        const int64_t number = members.shape()[0];
        check(number == int64_t(h * (h - 1) / 2), "generatorVolumeFilter: all pairs");
        const Vector m = members.data();
        Vector P;
        for (std::size_t s = 0; s < std::size_t(number); ++s) {
            const auto a = std::size_t(m[2 * s]), b = std::size_t(m[2 * s + 1]);
            P.insert(P.end(), {G[a], G[b], G[h + a], G[h + b]});
        }
        const Tensor candidates = Tensor::from_data(P, {number, 2, 2});
        const Vector best = priv_largest_volumes(candidates, 3, number).data();
        const auto volume = [&](std::size_t s) {
            return std::abs(det2(G, h, std::size_t(m[2 * s]), std::size_t(m[2 * s + 1])));
        };
        check(best.size() == std::min<std::size_t>(3, std::size_t(number)),
              "generatorVolumeFilter: the length of the shortlist");
        for (std::size_t s = 0; s < std::size_t(number); ++s) {
            const bool listed = std::find(best.begin(), best.end(), double(s)) != best.end();
            for (const double b : best) {
                check(listed || volume(s) <= volume(std::size_t(b)) + 1e-12,
                      "generatorVolumeFilter: the largest determinants");
            }
        }
        // the enclosing volume is at least the zonotope's, for directions of any length
        double zonotope = 0;
        for (std::size_t s = 0; s < std::size_t(number); ++s) {
            zonotope += volume(s);
        }
        const Vector scores = priv_volume_scores(candidates, Gt).data();
        const Vector scaled = priv_volume_scores(candidates * 3.0, Gt).data();
        for (std::size_t s = 0; s < std::size_t(number); ++s) {
            check(scores[s] >= zonotope * (1 - 1e-9), "volumeFilter: it encloses the zonotope");
            check(close(scores[s], scaled[s], 1e-9), "volumeFilter: the directions decide");
        }
        // the pick of the least volume among the shortlisted
        const Tensor shortlist = priv_largest_volumes(candidates, 3, number);
        const Vector picked = priv_least_volume(members, candidates, shortlist, Gt, 1).data();
        double least = std::numeric_limits<double>::infinity();
        std::size_t at = 0;
        for (const double b : best) {
            if (scores[std::size_t(b)] < least) {
                least = scores[std::size_t(b)];
                at = std::size_t(b);
            }
        }
        check(picked.size() == 2 && picked[0] == m[2 * at] && picked[1] == m[2 * at + 1],
              "volumeFilter: the least volume of the shortlist");
    }
    // a singular basis has no finite volume
    const Vector inf =
        priv_volume_scores(Tensor::from_data({1, 2, 2, 4}, {1, 2, 2}), Tensor::eye(2)).data();
    check(std::isinf(inf[0]), "volumeFilter: a singular basis");
}

/// k-means gives the means of groups that lie far apart.
void kmeans_gives_the_group_means() {
    Rng rng(72);
    for (int t = 0; t < 6; ++t) {
        const int groups = 2 + t % 2, each = 3 + t % 3;
        Vector points, means;
        for (int g = 0; g < groups; ++g) {
            double x = 0, y = 0;
            for (int k = 0; k < each; ++k) {
                const double a = 20.0 * g + rng.uniform(-1, 1), b = rng.uniform(-1, 1);
                points.insert(points.end(), {a, b});
                x += a / each;
                y += b / each;
            }
            means.insert(means.end(), {x, y});
        }
        const Vector c =
            priv_kmeans_filter(Tensor::from_data(points, {groups * each, 2}), groups).data();
        // every group mean is one of the centers
        for (std::size_t g = 0; g < std::size_t(groups); ++g) {
            bool found = false;
            for (std::size_t k = 0; k < std::size_t(groups); ++k) {
                found = found || (close(c[2 * k], means[2 * g], 1e-9) &&
                                  close(c[2 * k + 1], means[2 * g + 1], 1e-9));
            }
            check(found, "kmeansFilter: the mean of a group");
        }
    }
}

/// The area of the box around the points (N, 3), turned by `angle` in the plane of i and i + 1.
double turned_box(const Vector &V, std::size_t i, double angle) {
    double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
    for (std::size_t k = 0; 3 * k < V.size(); ++k) {
        double p[3] = {V[3 * k], V[3 * k + 1], V[3 * k + 2]};
        const double a = p[i], b = p[i + 1];
        p[i] = std::cos(angle) * a - std::sin(angle) * b;
        p[i + 1] = std::sin(angle) * a + std::cos(angle) * b;
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], p[d]);
            hi[d] = std::max(hi[d], p[d]);
        }
    }
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
}

/// The rotation returned is the one of the smallest box among both directions of every plane.
void rotations_are_the_best_ones() {
    Rng rng(73);
    for (int t = 0; t < 12; ++t) {
        const Vector V = rng.uniform(3 * 6, -1, 1);
        const double delta = rng.uniform(0.05, 0.5);
        const Rotation r = priv_evaluate_rotations(Tensor::from_data(V, {6, 3}), delta);
        double best = std::numeric_limits<double>::infinity();
        for (const std::size_t i : {0U, 1U}) {
            best = std::min({best, turned_box(V, i, delta), turned_box(V, i, -delta)});
        }
        const double original = turned_box(V, 0, 0.0);
        check(close(turned_box(V, std::size_t(r.axis), r.direction * delta), best, 1e-12),
              "evaluateRotations: the smallest box");
        check(close(r.improvement, (original - best) / original, 1e-12),
              "evaluateRotations: the relative reduction");
    }
}

/// Zonotopes built inside are accepted; the same enlarged beyond the outer one is refused.
void vertex_enumeration_decides_containment() {
    Rng rng(74);
    for (int t = 0; t < 12; ++t) {
        const std::size_t n = 2, m = 3, k = 2;
        const HostZonotope outer{int64_t(n), int64_t(m), rng.uniform(n, -1, 1),
                                 rng.uniform(n * m, -1, 1)};
        // (c_in - c, G_in) = G W with sum_j |W_ij| <= 0.9 in every row i
        const Vector W = rng.uniform(m * (k + 1), -0.3, 0.3);
        HostZonotope inner{int64_t(n), int64_t(k), outer.c, Vector(n * k, 0.0)};
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t i = 0; i < m; ++i) {
                inner.c[r] += outer.G[r * m + i] * W[i * (k + 1)];
                for (std::size_t j = 0; j < k; ++j) {
                    inner.G[r * k + j] += outer.G[r * m + i] * W[i * (k + 1) + 1 + j];
                }
            }
        }
        check(priv_containment_vertex_enumeration(inner, outer, 1e-9),
              "vertexEnumeration: inside by construction");
        // a generator longer than the outer set is wide
        double wide = 0;
        for (std::size_t i = 0; i < m; ++i) {
            wide += std::abs(outer.G[i]);
        }
        HostZonotope large = inner;
        large.G[0] = 2.5 * wide;
        check(!priv_containment_vertex_enumeration(large, outer, 1e-9),
              "vertexEnumeration: a set that leaves it");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    volume_filters_pick_the_best_subsets();
    kmeans_gives_the_group_means();
    rotations_are_the_best_ones();
    vertex_enumeration_decides_containment();
    return test::finish("zonotope filters");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
