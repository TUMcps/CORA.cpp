// test_lean_interval_project_vertices - Interval::project and Interval::vertices against CORALean
//
// The corners are the same doubles; CORA.cpp lists them in Gray code order (counter-clockwise from
// the lower left in the plane), the oracle in its own order, so the two lists are compared as sets
// of corners, each bit for bit, in two, three and five dimensions.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/project.m
// ORACLE: contSet/@interval/vertices_.m
// ORACLE: contSet/@contSet/project.m
// ORACLE: contSet/@contSet/vertices.m
// ORACLE: contSet/@contSet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Corner = std::vector<double>;

/// The corners of the oracle's (n, k) matrix, in a canonical order.
std::vector<Corner> aux_corners(const Tensor &V, std::size_t n) {
    const std::vector<double> d = V.data();
    const std::size_t k = d.size() / n;
    std::vector<Corner> corners(k, Corner(n));
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t r = 0; r < n; ++r) {
            corners[i][r] = d[r * k + i];
        }
    }
    std::sort(corners.begin(), corners.end());
    return corners;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.project", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5}) {
            const Interval I = rnd.box(n);
            for (const std::vector<int64_t> &dims : {std::vector<int64_t>{0}, {n - 1, 0}, {1, 0}}) {
                test::oracle::check(I.project(dims).as<Interval>(),
                                    lean::Interval(I).project(dims));
            }
        }
    });
    // the corners of an interval, compared as sets: CORA.cpp lists them in Gray code order
    test::oracle::run("interval.vertices", [](test::oracle::Random &rnd) {
        for (const int n : {2, 3, 5}) {
            const Interval I = rnd.box(n);
            std::vector<Corner> mine = test::vertex_rows(I.vertices());
            std::sort(mine.begin(), mine.end());
            const std::vector<Corner> theirs =
                aux_corners(lean::Interval(I).vertices().V.gather(), std::size_t(n));
            test::check(mine == theirs, "interval.vertices: the same corners, bit for bit");
        }
    });
    return test::finish("lean interval project vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
