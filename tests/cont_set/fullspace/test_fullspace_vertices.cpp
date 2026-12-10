// test_fullspace_vertices - fullspace vertices: the corners of the unbounded interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/vertices_.m
// PROPERTY: contSet/@fullspace/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_corners_are_at_infinity(const std::string &b) {
    for (const int n : {2, 3}) {
        const std::vector<std::vector<double>> V = test::vertex_rows(Fullspace(n).vertices());
        check(V.size() == (std::size_t{1} << n), b + ": 2^n corners");
        std::set<std::vector<double>> signs;
        for (const std::vector<double> &p : V) {
            check(std::all_of(p.begin(), p.end(), [](double x) { return std::isinf(x); }),
                  b + ": every coordinate infinite");
            signs.insert(p);
        }
        check(signs.size() == V.size(), b + ": every sign combination occurs once");
    }
}

/// The corners are those of the interval hull, and the space contains the vertices of random
/// zonotopes of a fixed seed (the vertices of a subset lie in the set).
void the_corners_are_those_of_the_box(const std::string &b) {
    check(Fullspace(2).vertices().data() == Fullspace(2).interval().vertices().data(),
          b + ": as interval(fs)");
    Rng rng(13);
    for (int trial = 0; trial < 10; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        for (const std::vector<double> &p : test::vertex_rows(Z.vertices())) {
            check(Fullspace(2).contains(Interval(test::vec(p), test::vec(p))),
                  b + ": a vertex of a zonotope is in the whole space");
        }
    }
}

/// R^0 has no vertex list; with the checks off the result is the same.
void checks_and_their_switch() {
    check(test::raises([] { Fullspace(0).vertices(); }, Error::not_supported), "vertices: R^0");
    ChecksScope off(false);
    check(Fullspace(2).vertices().size(-2) == 4, "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_corners_are_at_infinity);
    test::for_each_backend(the_corners_are_those_of_the_box);
    checks_and_their_switch();
    return test::finish("fullspace vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
