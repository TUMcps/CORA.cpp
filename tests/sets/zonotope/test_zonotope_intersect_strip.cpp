// test_zonotope_intersect_strip - zonotope intersect_strip: an enclosure of the intersection with
//
// strips

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m
// PROPERTY: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::column;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit square cut by the strip |x1 - 0.25| <= 0.5.
struct Strip {
    Zonotope Z{vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})};
    Tensor C = Tensor({{1.0, 0.0}}), phi = vec({0.5}), y = vec({0.25});
};

/// Hand-computed for the gain (1, 0), by "normGen" (0.8, 0) and "alamo-FRad" (the same for one
/// strip), "bravo" (the candidate of least volume) and "wang-FRad" (gain (0.5, 0)).
void strip_known(const std::string &b) {
    const Strip s;
    const Zonotope A = s.Z.intersect_strip(s.C, s.phi, s.y, Tensor::from_data({1.0, 0.0}, {2, 1}));
    check(close(A.center(), std::vector<double>{0.25, 0}, 1e-14), b + ": gain (1, 0): center");
    check(close(A.generators(), std::vector<double>{0, 0, 0, 1, 0.5, 0}, 1e-14),
          b + ": gain (1, 0): generators");

    const Zonotope N = s.Z.intersect_strip(s.C, s.phi, s.y);
    check(close(N.center(), std::vector<double>{0.2, 0}, 1e-14),
          b + ": normGen: center 0.8 * 0.25");
    check(close(N.generators(), std::vector<double>{0.2, 0, 0, 1, 0.4, 0}, 1e-14),
          b + ": normGen: generators");
    const Zonotope F = s.Z.intersect_strip(s.C, s.phi, s.y, "alamo-FRad");
    check(close(F.generators(), N.generators(), 1e-14) && close(F.center(), N.center(), 1e-14),
          b + ": alamo-FRad for one strip");
    const Zonotope R = s.Z.intersect_strip(s.C, s.phi, s.y, "bravo");
    check(close(R.center(), std::vector<double>{0.25, 0}, 1e-14), b + ": bravo: center");
    check(close(R.generators(), std::vector<double>{0.5, 0, 0, 1}, 1e-14),
          b + ": bravo: the candidate of volume 0.25");
    const Zonotope::StripObserver obs{Tensor::zeros({2, 1}), column({1.0}), Tensor::eye(2), s.C};
    const Zonotope W = s.Z.intersect_strip(s.C, s.phi, s.y, obs);
    // the center and generators of wang-FRad
    check(close(W.center(), std::vector<double>{0.125, 0}, 1e-14), b + ": wang-FRad: center");
    check(close(W.generators(), std::vector<double>{0.5, 0, 0, 1, 0.25, 0}, 1e-14),
          b + ": wang-FRad: generators");
    // CORALean intersectStrip_wangFRadCora_counterexample: gain 1/2 for <0, 1>, CORA 4/5
    const Zonotope P(vec({0.0}), Tensor({{1.0}}));
    const Zonotope::StripObserver wang{Tensor::zeros({1, 1}), column({1.0}), Tensor({{2.0}}),
                                       Tensor({{1.0}})};
    const Zonotope Q = P.intersect_strip(Tensor({{1.0}}), vec({1.0}), vec({0.0}), wang);
    check(close(Q.generators(), std::vector<double>{0.5, 0.5}, 1e-14),
          b + ": wang-FRad: the gain of a predicted set");
}

/// Stated property: for every gain the points of Z inside the strips are in the result.
void strip_encloses_the_intersection(const std::string &b) {
    cora::Rng rng(33);
    const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 5);
    const Tensor C = Tensor({{1.0, 0.5, 0.0}, {0.0, -1.0, 2.0}});
    const Tensor phi = vec({0.8, 1.5}),
                 y = C.matmul(Z.center().expand_dims(-1)).squeeze(-1) + vec({0.3, -0.2});
    const Tensor points = Z.rand_point(3000, rng).matrix_transpose(); // as columns (n, N)
    // the points of Z inside all strips of (C, phi, y)
    const auto inside = [&](const Tensor &C_, const Tensor &phi_, const Tensor &y_) {
        const Tensor excess = (C_.matmul(points) - y_.expand_dims(-1)).abs() - phi_.expand_dims(-1);
        return excess.max(0, true).less_equal(excess.max(0, true).zeros_like()).data();
    };
    const auto check_all = [&](const Zonotope &result, const std::vector<double> &keep,
                               const std::string &what) {
        int count = 0;
        for (int k = 0; k < 3000; ++k) {
            if (keep[k] == 0) {
                continue;
            }
            ++count;
            check(result.contains(points.slice(-1, k, k + 1).matrix_transpose(), "exact", 1e-9),
                  b + ": " + what + ": a point of the intersection leaves the result");
        }
        check(count > 100, b + ": " + what + ": the strips keep part of the zonotope");
    };
    const std::vector<double> both = inside(C, phi, y);
    check_all(Z.intersect_strip(C, phi, y), both, "normGen");
    check_all(Z.intersect_strip(C, phi, y, Tensor::zeros({3, 2})), both, "gain 0");
    check_all(Z.intersect_strip(C, phi, y, "bravo"),
              inside(C.slice(0, 0, 1), phi.slice(0, 0, 1), y.slice(0, 0, 1)), "bravo");
    // a single strip
    const Tensor C1 = C.slice(0, 0, 1), phi1 = phi.slice(0, 0, 1), y1 = y.slice(0, 0, 1);
    check_all(Z.intersect_strip(C1, phi1, y1, "alamo-FRad"), inside(C1, phi1, y1), "alamo-FRad");
    check_all(Z.intersect_strip(C1, phi1, y1, "alamo-volume"), inside(C1, phi1, y1),
              "alamo-volume");
}

/// CORA's test_zonotope_intersectStrip_volumeOptimum: the gain of "alamo-volume" gives a volume
/// within 1% of the least over the gains of the grid [-1, 1]^2 of step 0.1.
void strip_volume_optimum() {
    const Zonotope Z(
        vec({-0.0889, -0.2158}),
        Tensor({{-0.5526, 1.6579}, {-1.2237, 3.6711}, {-0.0184, -0.0447}, {-0.1200, 0.0200}}));
    const Tensor C = Tensor({{-2.0, 1.0}}), sigma = vec({0.2}), y = vec({4.83});
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i <= 20; ++i) {
        for (int j = 0; j <= 20; ++j) {
            const Tensor lambda = Tensor({{-1.0 + 0.1 * i}, {-1.0 + 0.1 * j}});
            least = std::min(least, Z.intersect_strip(C, sigma, y, lambda).volume().item());
        }
    }
    const double best = Z.intersect_strip(C, sigma, y, "alamo-volume").volume().item();
    check(best < 1.01 * least, "intersect_strip: 'alamo-volume' has the least volume");
    // a single zonotope only
    check(test::raises(
              [&] { (void)Zonotope::stack({Z, Z}).intersect_strip(C, sigma, y, "alamo-volume"); },
              Error::not_supported),
          "intersect_strip: 'alamo-volume' of a batch");
}

/// "svd" and "radius": the gain of least size is at least as good as that of every other method,
/// and the result still holds the intersection.
void strip_optimal_gains() {
    const Strip s;
    const auto nuclear = [](const Zonotope &Z) { return Z.generators().svd()[1].sum().item(); };
    for (const char *method : {"svd", "radius"}) {
        const Zonotope R = s.Z.intersect_strip(s.C, s.phi, s.y, method);
        for (const char *other : {"normGen", "alamo-FRad"}) {
            const Zonotope O = s.Z.intersect_strip(s.C, s.phi, s.y, other);
            const bool better = std::string(method) == "svd"
                                    ? nuclear(R) <= nuclear(O) + 1e-5
                                    : R.ball_radius().item() <= O.ball_radius().item() + 1e-5;
            check(better, std::string("intersect_strip: ") + method + " beats " + other);
        }
        cora::Rng rng(5);
        const Tensor P = s.Z.rand_point(400, "standard", rng);
        // a point is in the strips if it is in every one
        const Tensor rows = (P.matmul(s.C.matrix_transpose()) - s.y).abs().less_equal(s.phi);
        const Tensor inside = (rows.sum(-1) + (1.0 - double(s.C.shape()[0]))).maximum(0.0);
        const Tensor kept = R.contains(P, "exact", 1e-8).tensor();
        check(inside.sum().item() > 0 && (kept - inside).min().item() >= 0,
              std::string("intersect_strip: ") + method + " holds the points of the strip");
    }
}

/// Wrong inputs, and the call with the checks off.
void strip_refuses() {
    const Strip s;
    check(test::raises([&] { s.Z.intersect_strip(s.C, s.phi, s.y, "other"); }, Error::wrong_value),
          "intersect_strip: unknown method");
    check(test::raises([&] { s.Z.intersect_strip(s.C, s.phi, s.y, "wang-FRad"); },
                       Error::wrong_value),
          "intersect_strip: wang without matrices");
    check(test::raises([&] { s.Z.intersect_strip(Tensor({{1.0, 0.0, 0.0}}), s.phi, s.y); },
                       Error::dimension_mismatch),
          "intersect_strip: C columns");
    check(test::raises([&] { s.Z.intersect_strip(s.C, vec({0.5, 0.5}), s.y); },
                       Error::dimension_mismatch),
          "intersect_strip: phi rows");
    check(test::raises([&] { s.Z.intersect_strip(s.C, s.phi, vec({0.5, 0.5})); },
                       Error::dimension_mismatch),
          "intersect_strip: y rows");
    // gain columns
    check(test::raises([&] { s.Z.intersect_strip(s.C, s.phi, s.y, Tensor::zeros({2, 2})); },
                       Error::dimension_mismatch),
          "intersect_strip: gain columns");
    const Tensor C2 = Tensor({{1.0, 0.0}, {0.0, 1.0}});
    check(test::raises(
              [&] { s.Z.intersect_strip(C2, vec({1.0, 1.0}), vec({0.0, 0.0}), "alamo-FRad"); },
              Error::special_error),
          "intersect_strip: alamo-FRad with two strips");
    check(
        test::raises([&] { Zonotope::stack({s.Z, s.Z}).intersect_strip(s.C, s.phi, s.y, "bravo"); },
                     Error::not_supported),
        "intersect_strip: bravo on a batch");
    const Tensor on = s.Z.intersect_strip(s.C, s.phi, s.y).generators();
    ChecksScope off(false);
    check(close(s.Z.intersect_strip(s.C, s.phi, s.y).generators(), on, 0),
          "intersect_strip: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        strip_known(b);
        strip_optimal_gains();
        strip_encloses_the_intersection(b);
    });
    strip_refuses();
    strip_volume_optimum();
    return test::finish("zonotope intersect_strip");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
