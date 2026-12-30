// test_lean_specification_robustness - the robustness of points in the set against CORALean
//
// For a point inside an untimed safe or unsafe halfspace polytope, the value of CORA.cpp's
// robustness is its distance to the boundary, positive for a safe and negative for an unsafe set:
// specification.robustness accepts it, shrunk and widened by 2^-30, only if the ball of the smaller
// radius keeps every row and a row is tight within the larger one (ballInRows_sound), in exact
// arithmetic. The oracle takes CORA.cpp's value, the theorem holding for any value. Points outside
// (the distance to the set), equalities and time windows are not checked.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/@specification/robustness.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the oracle accepts v as the distance of x to the boundary of the set.
bool aux_accepts(const Polytope &P, const Tensor &x, double v) {
    return lean::ask("specification.robustness",
                     {{"set", lean::Polytope(P)},
                      {"x", lean::Tensor(x)},
                      {"v", lean::Tensor::encode(v)},
                      {"tol", lean::Tensor::encode(std::ldexp(1, -30))}})
        .get<bool>("value");
}

void aux_robustness(oracle::Random &rnd) {
    for (int trial = 0; trial < 20; ++trial) {
        const int64_t n = 2 + trial % 2, m = 5;
        // random rows, each offset beyond the point by a random slack
        const Tensor A = rnd.matrix(m, n), x = rnd.point(n);
        const std::vector<double> a = A.data(), p = x.data();
        std::vector<double> b;
        for (std::size_t i = 0; i < std::size_t(m); ++i) {
            double value = rnd.uniform(0.01, 2.0);
            for (std::size_t j = 0; j < std::size_t(n); ++j) {
                value += a[i * std::size_t(n) + j] * p[j];
            }
            b.push_back(value);
        }
        const Polytope P(A, Tensor::from_data(b, {m}));
        const bool safe = trial % 4 < 2;
        const Specification spec = safe ? Specification::safe_set(P) : Specification::unsafe_set(P);
        // the value of the one point, its sign by the kind of the set
        const double v = robustness(spec, x.reshape({1, n})).data()[0];
        test::check(safe ? v > 0 : v < 0, "robustness: the sign of a point inside");
        test::check(aux_accepts(P, x, std::abs(v)), "robustness: the distance to the boundary");
        test::check(!aux_accepts(P, x, 1.001 * std::abs(v)), "robustness: a larger ball leaves");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("specification.robustness")) {
        return test::finish("lean specification robustness");
    }
    oracle::run("specification.robustness", aux_robustness);
    return test::finish("lean specification robustness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
