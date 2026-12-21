// test_lean_ellipsoid_norms - the bounds that CORALean proves of an ellipsoid hold for its points
//
// A point of E is q + L u with L the Cholesky factor of Q and |u|_2 <= 1. The oracle's norm is an
// upper bound of |x|_2, its radius one of the largest semi-axis (the ball radius of CORA.cpp), and
// its zonotope holds every point; the wire form of an ellipsoid is exact unless an error is set,
// and the empty ellipsoid survives it.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random positive definite ellipsoid of n dimensions: Q = A A' + I/2 (symmetric to the bit).
Ellipsoid aux_ellipsoid(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n);
    const Tensor Q = A.matmul(A.matrix_transpose()) + A.eye_like(n) * 0.5;
    return {rnd.vector(n).squeeze(-1), (Q + Q.matrix_transpose()) * 0.5};
}

/// Boundary points of the ellipsoid, as host vectors q + L u with |u|_2 = 1.
std::vector<std::vector<double>> aux_points(const Ellipsoid &E, oracle::Random &rnd, int count) {
    const int64_t n = E.dim();
    const std::vector<double> L = E.Q().cholesky().data(), q = E.q().data();
    std::vector<std::vector<double>> points;
    for (int k = 0; k < count; ++k) {
        std::vector<double> u(n);
        double norm = 0;
        for (double &x : u) {
            x = rnd.scalar();
            norm += x * x;
        }
        std::vector<double> x(q);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                x[i] += L[i * n + j] * u[j] / std::sqrt(norm);
            }
        }
        points.push_back(x);
    }
    return points;
}

/// The trace of Q: its root bounds every semi-axis from above.
double aux_trace(const Ellipsoid &E) {
    const int64_t n = E.dim();
    const std::vector<double> Q = E.Q().data();
    double s = 0;
    for (int64_t i = 0; i < n; ++i) {
        s += Q[i * n + i];
    }
    return s;
}

double aux_norm(const std::vector<double> &x) {
    double s = 0;
    for (double v : x) {
        s += v * v;
    }
    return std::sqrt(s);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the bound of the norm holds for the points, and is below |q| plus the root of the trace
    oracle::run("ellipsoid.norm", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 5}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            const double bound = lean::Ellipsoid(E).norm();
            double largest = 0;
            for (const std::vector<double> &x : aux_points(E, rnd, 50)) {
                largest = std::max(largest, aux_norm(x));
            }
            test::check(bound >= largest, "ellipsoid.norm: bounds the points");
            test::check(bound >= aux_norm(E.q().data()), "ellipsoid.norm: at least |q|");
            test::check(bound <= (aux_norm(E.q().data()) + std::sqrt(aux_trace(E))) * (1 + 1e-9),
                        "ellipsoid.norm: at most |q| + the root of the trace");
        }
    });
    // the radius bounds the semi-axes from above, tightly
    oracle::run("ellipsoid.radius", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 5}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            const double radius = lean::Ellipsoid(E).radius();
            const double ball = E.ball_radius().item();
            test::check(radius >= ball * (1 - 1e-9), "ellipsoid.radius: not below the ball radius");
            test::check(radius <= std::sqrt(aux_trace(E)) * (1 + 1e-9),
                        "ellipsoid.radius: at most the root of the trace");
        }
    });
    // the parallelotope holds the boundary points, up to rounding
    oracle::run("ellipsoid.zonotope", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            const Zonotope Z = lean::Ellipsoid(E).zonotope().nominal().gather().first;
            std::vector<double> flat;
            for (const std::vector<double> &x : aux_points(E, rnd, 20)) {
                flat.insert(flat.end(), x.begin(), x.end());
            }
            test::check(Z.contains(Tensor::from_data(flat, {20, n}), "exact", 1e-9).all(),
                        "ellipsoid.zonotope: holds the boundary points");
        }
    });
    // an ellipsoid is exact if its error interval is zero (in any nesting), not if one entry is not
    oracle::run("ellipsoid.center", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        const lean::Ellipsoid L(E);
        test::check(L.exact(), "an ellipsoid of CORA.cpp has no error");
        Json j = L.to_json();
        const std::pair<const char *, bool> errors[] = {
            {R"({"lo": ["0*2^0", "0*2^3"], "hi": ["0*2^0", "0*2^0"]})", true},
            {R"({"lo": ["0*2^0", "1*2^-9"], "hi": ["0*2^0", "0*2^0"]})", false},
            {R"(["0*2^0", [0, "0*2^1"]])", true},
            {R"(["0*2^0", {"x": "5*2^0"}])", false}};
        for (const auto &[text, zero] : errors) {
            j.set("E", Json::parse(text));
            test::check(lean::Ellipsoid::from_json(L.dtype(), j).exact() == zero,
                        std::string("the error interval ") + text);
        }
        // the empty ellipsoid of the wire form comes back empty
        const lean::Ellipsoid empty(Ellipsoid::empty(3));
        test::check(empty.nominal().is_empty(), "the empty ellipsoid returns empty");
    });
    return test::finish("lean ellipsoid norms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
