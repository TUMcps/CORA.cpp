// test_polytope_lift - Polytope::lift: a polytope in a larger space
//
// Property: a point is in the lifted set exactly if its chosen coordinates are in the set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/lift_.m
// PROPERTY: contSet/@polytope/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "polytope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows keep their columns at the chosen positions; the others are free.
void lifts(const std::string &b) {
    const Polytope P = test::square_h().lift(3, {2, 0});
    check(close(P.A(), {0, 0, 1, 1, 0, 0, 0, 0, -1, -1, 0, 0}),
          b + ": the columns move to 2 and 0");
    check(P.dim() == 3 && P.contains(vec({0.5, 100.0, 0.5})) && !P.contains(vec({2.0, 0.0, 0.5})),
          b + ": the free coordinate is free");
    // N = n permutes a vertex set: coordinate j goes to dims[j]
    check(close(test::square_v().lift(2, {1, 0}).V(), {0, 0, 0, 1, 1, 1, 1, 0}),
          b + ": vertices, N = n");
    // vertices of a larger space are unbounded: the halfspaces are returned
    check(test::square_v().lift(3, {0, 1}).is_h_rep(), b + ": vertices lifted to more dimensions");
}

/// New free coordinates after the old (the default positions) or before them, as the removed
/// pad_left and pad_right did: zero columns in every row, the offsets kept.
void padding(const std::string &b) {
    // after the old: the default positions 0, ..., n - 1
    const Polytope after = test::square_h().lift(3);
    check(close(after.A(), {1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0}, 0.0) &&
              close(after.b(), {1, 1, 0, 0}, 0.0) && after.dim() == 3,
          b + ": the new coordinate after the old");
    const Polytope E = Polytope::equalities(Tensor({{1.0, 2.0}}), vec({3.0})).lift(4);
    check(close(E.Ae(), {1, 2, 0, 0}, 0.0) && close(E.be(), {3}, 0.0) && E.A().shape() == Shape{0, 4},
          b + ": equalities, no inequality rows");
    // before the old: the positions k, ..., k + n - 1
    const Polytope before = test::square_h().lift(3, {1, 2});
    check(close(before.A(), {0, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1}, 0.0) && before.dim() == 3,
          b + ": the new coordinate before the old");
    // no new coordinate: the same rows
    check(close(test::square_h().lift(2).A(), test::square_h().A(), 0.0), b + ": k = 0");
    check(test::square_v().lift(2).is_v_rep(), b + ": k = 0 keeps the vertices");
    // no rows at all, and a set of no coordinate
    const Polytope none(Tensor::zeros({0, 2}), Tensor::zeros({0}));
    check(none.lift(3).A().shape() == Shape{0, 3}, b + ": no row");
    check(Polytope::empty(0).lift(2).dim() == 2, b + ": n = 0");
    // a batch lifts each member
    const Polytope B(Tensor::ones({2, 1, 2}), Tensor::ones({2, 1}));
    check(B.lift(3).A().shape() == Shape{2, 1, 3} && B.lift(3, {1, 2}).A().shape() == Shape{2, 1, 3},
          b + ": a batch");
    // the empty set stays empty, also the empty members of a batch
    check(Polytope::empty(2).lift(3).empty_mask().all() && Polytope::empty(2).lift(3).dim() == 3,
          b + ": the empty set stays empty");
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0}));
    const Polytope mixed(Interval::stack({I, I.intersect(I + 5.0)}));
    const Polytope lifted = mixed.lift(4, {2, 3});
    check(lifted.empty_mask().flags(lifted.batch_shape()) == std::vector<uint8_t>({0, 1}),
          b + ": the empty members of a batch stay empty");
    check(Polytope::empty(2).lift(2, {1, 0}).empty_mask().all(), b + ": empty, N = n");
}

/// (x, y) is in the set with new coordinates y after the old exactly if x is in P; the new
/// coordinates are free.
void free_coordinates(const std::string &b) {
    Rng rng(7);
    const Polytope P = test::random_polytope(rng, 2, 4), after = P.lift(4), before = P.lift(4, {2, 3});
    bool same = true;
    for (int k = 0; k < 30; ++k) {
        const std::vector<double> x = test::random_direction(rng, 2);
        const std::vector<double> y = test::random_direction(rng, 2);
        same = same && after.contains(vec({x[0], x[1], 9 * y[0], 9 * y[1]})) == P.contains(vec(x)) &&
               before.contains(vec({9 * y[0], 9 * y[1], x[0], x[1]})) == P.contains(vec(x));
    }
    check(same, b + ": the new coordinates are free");
}

/// Points of the lifted set are exactly those whose chosen coordinates are in P.
void properties(const std::string &b) {
    Rng rng(4);
    bool same = true;
    const Polytope P = test::random_polytope(rng, 2, 4);
    const Polytope L = P.lift(4, {3, 1});
    for (int k = 0; k < 40; ++k) {
        std::vector<double> x = test::random_direction(rng, 4);
        same = same && L.contains(vec(x)) == P.contains(vec({x[3], x[1]}));
    }
    check(same, b + ": x in lift(P) exactly if (x3, x1) in P");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        lifts(b);
        padding(b);
        properties(b);
        free_coordinates(b);
    });
    check(test::raises([] { test::square_h().lift(1, {0, 1}); }, Error::wrong_value),
          "lift: the larger space is not smaller");
    check(test::raises([] { test::square_h().lift(3, {0}); }, Error::wrong_value),
          "lift: one position per dimension");
    check(test::raises([] { test::square_h().lift(1); }, Error::wrong_value),
          "lift: the larger space is not smaller, default positions");
    check(test::raises([] { test::square_h().lift(3, {1, 1}); }, Error::wrong_value),
          "lift: a repeated position");
    ChecksScope off(false);
    check(test::square_h().lift(3, {0, 1}).dim() == 3 && test::square_h().lift(3).dim() == 3,
          "lift: the same with the checks off");
    return test::finish("polytope lift");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
