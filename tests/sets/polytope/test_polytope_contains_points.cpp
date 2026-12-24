// test_polytope_contains_points - the flags of a cloud of points are those of the exact test
//
// On every backend and in both precisions: random clouds and points on the faces up to rounding,
// one double beside a face, extreme scales, rows of zeros, equalities, no points; and only the
// points near a face are left to the exact arithmetic.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cloud_testing.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random polytopes: far points need no exact test, points on the faces do.
void aux_random(Rng &rng, DType dtype) {
    for (const int n : {1, 2, 5, 20}) {
        const Polytope P = test::random_polytope(rng, n, 7);
        const auto C = test::halfspaces(P.A().to(dtype), P.b().to(dtype));
        const std::string what = "random, n = " + std::to_string(n);
        test::check(test::check_cloud(C, test::normal(rng, 500, n).to(dtype), what) == 0,
                    what + ": no point is open");
        const int open = test::check_cloud(C, test::cloud_near(rng, C, 300), what + ", near");
        test::check((dtype == DType::float32 || open >= 10) && open <= 200,
                    what + ": the points near a face are open, " + std::to_string(open));
    }
}

/// A box: points on a facet are inside, one number beside it decides; only these are open.
void aux_facets(DType dtype) {
    const auto next = [dtype](double x, double to) {
        return dtype == DType::float32 ? double(std::nextafterf(float(x), float(to)))
                                       : std::nextafter(x, to);
    };
    const Tensor eye = Tensor::eye(2);
    const auto C = test::halfspaces(Tensor::concat({eye, eye * -1.0}, 0).to(dtype),
                                    (Tensor::ones({4}) * 2.0).to(dtype));
    const double above = next(2.0, 3.0), below = next(2.0, 1.0);
    const Tensor X =
        Tensor({{2.0, 0.0}, {above, 0.0}, {below, 0.0}, {-2.0, 2.0}, {0.5, 0.0}, {0.0, 3.0}})
            .to(dtype);
    test::check(priv_contains_points(C, X).data() == std::vector<double>{1, 0, 1, 1, 1, 0},
                "on a facet inside, one number beyond it outside");
    const int open = test::check_cloud(C, X, "facets");
    test::check(dtype == DType::float32 ? open == 2 : open == 4, "only the points at a facet open");
}

/// Scales whose products are subnormal, vanish or overflow, for the rows, the offsets, the points.
void aux_scales(Rng &rng) {
    const Polytope P = test::random_polytope(rng, 3, 5);
    const auto near = test::halfspaces(P.A(), P.b());
    const Tensor X = Tensor::concat({test::normal(rng, 30, 3), test::cloud_near(rng, near, 60)}, 0);
    const std::vector<double> scales{1e-320, 1e-300, 1e-160, 1.0, 1e160, 1e300};
    for (const double a : scales) {
        for (const double b : scales) {
            for (const double x : scales) {
                test::check_cloud(test::halfspaces(P.A() * a, P.b() * b), X * x,
                                  "scales " + std::to_string(std::log10(a)) + ", " +
                                      std::to_string(std::log10(b)) + ", " +
                                      std::to_string(std::log10(x)));
            }
        }
    }
    // a sum that overflows on the way, and offsets that are not finite
    const double big = 0.7 * std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    test::check_cloud(test::halfspaces(Tensor({{1.0, 1.0, -1.0}}), Tensor::ones({1})),
                      Tensor({{big, big, big}, {big, -big, big}, {-big, -big, -big}}), "overflow");
    test::check_cloud(test::halfspaces(Tensor::eye(3), Tensor::from_data({inf, 1.0, 1.0}, {3})), X,
                      "an infinite offset");
}

/// A row whose offset overflows (NaN in units of its bound) leaves the points open wherever it is
/// among rows that clearly hold.
void aux_overflowing_row() {
    const Tensor X = Tensor::ones({5, 1}) * 1e300;
    for (const std::size_t rows : {3U, 9U}) {
        for (const std::size_t at : {std::size_t(0), rows / 2, rows - 1}) {
            for (const double a : {-1e300, 1e300}) {
                std::vector<double> A(rows, 1e-300);
                A[at] = a;
                const auto C = test::halfspaces(Tensor::from_data(A, {int64_t(rows), 1}),
                                                Tensor::ones({int64_t(rows)}) * 10.0);
                test::check(test::check_cloud(C, X, "an overflowing row") == 5,
                            "row " + std::to_string(at) + " of " + std::to_string(rows) +
                                " overflows: the points stay open");
            }
        }
    }
}

/// Rows of zeros, equalities with and without inequalities, and no points.
void aux_forms(Rng &rng) {
    const Tensor X = test::normal(rng, 40, 2), none = Tensor::zeros({0, 2}),
                 no = Tensor::zeros({0});
    for (const double b : {-1.0, -1e-320, 0.0, 1e-320, 1.0}) {
        const Tensor zeros = Tensor::zeros({1, 2}), offset = Tensor::from_data({b}, {1});
        test::check_cloud({zeros, offset, none, no}, X, "0 <= b");
        test::check_cloud({none, no, zeros, offset}, X, "0 = b");
    }
    // the points (k, 1 - k) on x + y = 1, and random ones beside it
    const Tensor on({{0.0, 1.0}, {0.25, 0.75}, {3.0, -2.0}, {0.1, 0.9}});
    const Tensor cloud = Tensor::concat({X, on}, 0), one = Tensor::ones({1});
    const Tensor row = Tensor::ones({1, 2});
    test::check(test::check_cloud({none, no, row, one}, cloud, "x + y = 1") == 4,
                "only the points on the equality are open");
    // x <= 1 in addition: the point (3, -2) is outside without the exact test
    test::check(test::check_cloud({Tensor({{1.0, 0.0}}), one, row, one}, cloud, "both") == 3,
                "a point beyond an inequality is outside");
    test::check(priv_contains_points(test::halfspaces(row, one), none).shape() == Shape{0},
                "no points, no flags");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    std::vector<std::string> names = test::backends();
    names.emplace_back("lean");
    for (const std::string &name : names) {
        const BackendScope scope(name);
        Rng rng(7);
        aux_random(rng, DType::float64);
        aux_facets(DType::float64);
        if (name != "lean") {
            aux_random(rng, DType::float32);
            aux_facets(DType::float32);
        }
        aux_scales(rng);
        aux_overflowing_row();
        aux_forms(rng);
    }
    return test::finish("polytope contains points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
