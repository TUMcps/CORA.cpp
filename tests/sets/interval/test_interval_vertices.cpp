// test_interval_vertices - interval vertices: the corners in any dimension and of a batch

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void vertices_are_the_corners(const std::string &b) {
    const Interval I(test::vec({-1, 2}), test::vec({1, 5}));
    check(close(I.vertices(), {-1, 2, 1, 2, 1, 5, -1, 5}, 0) && I.vertices().shape() == Shape{4, 2},
          b + ": lower left, lower right, upper right, upper left");
}

/// The 2^n corners in space (Gray code order), each once.
void the_corners_of_a_box(const std::string &b) {
    const Interval I(test::vec({0, -1, 2}), test::vec({1, 3, 5}));
    const std::vector<std::vector<double>> V = test::vertex_rows(I.vertices());
    check(V.size() == 8, b + ": eight corners of one interval");
    for (double x : {0.0, 1.0}) {
        for (double y : {-1.0, 3.0}) {
            for (double z : {2.0, 5.0}) {
                const std::vector<double> c = {x, y, z};
                check(std::count(V.begin(), V.end(), c) == 1, b + ": the corner is there once");
            }
        }
    }
    const Interval I5(test::vec({0, 0, 0, 0, 0}), test::vec({1, 1, 1, 1, 1}));
    check(I5.vertices().shape() == Shape{32, 5}, b + ": 32 corners in five dimensions");
}

/// A coordinate of width zero is not doubled; a batch pads.
void degenerate_and_batched_intervals(const std::string &b) {
    const Interval flat(test::vec({0, 1, 0}), test::vec({1, 1, 2}));
    check(flat.vertices().shape() == Shape{4, 3}, b + ": a flat box has four corners");
    const Interval point(test::vec({3}), test::vec({3}));
    check(close(point.vertices(), {3}, 0), b + ": a point is its own vertex");
    const Interval batch(Tensor({{0.0, 0.0}, {1.0, 1.0}}), Tensor({{1.0, 1.0}, {1.0, 2.0}}));
    const Tensor V = batch.vertices();
    check(V.shape() == Shape{2, 4, 2}, b + ": a batch of a box and a segment");
    check(close(V, {0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 2, 1, 2, 1, 2}, 0),
          b + ": the segment repeats its last vertex");
}

/// A matrix interval is refused; with the checks off the corners are the same.
void checks_and_their_switch() {
    const Interval M =
        Interval::matrix(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{1.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { M.vertices(); }, Error::not_supported), "vertices: a matrix set");
    const Interval S = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const Tensor on = S.vertices();
    ChecksScope off(false);
    check(close(S.vertices(), on, 0), "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_are_the_corners(b);
        the_corners_of_a_box(b);
        degenerate_and_batched_intervals(b);
    });
    checks_and_their_switch();
    return test::finish("interval vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
