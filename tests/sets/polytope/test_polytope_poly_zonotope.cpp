// test_polytope_poly_zonotope - the polynomial zonotope of a bounded polytope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polytope/polyZonotope.m
// CORA: contSet/@polyZonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of P at every corner of its factor box.
std::vector<std::vector<double>> aux_corners(const PolyZonotope &P) {
    const std::vector<int64_t> &ids = P.ids();
    std::vector<std::vector<double>> out;
    for (std::size_t bits = 0; bits < (std::size_t(1) << ids.size()); ++bits) {
        std::map<int64_t, double> alpha;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            alpha[ids[i]] = (bits >> i) % 2 == 0 ? -1.0 : 1.0;
        }
        out.push_back(test::point(P, alpha, {}));
    }
    return out;
}

/// Every vertex is a value at a corner of the factors, and random points stay in the polytope.
void vertices_are_reached(const std::string &b) {
    // a pentagon, given by its vertices
    const Tensor V({{0.0, 0.0}, {2.0, 0.0}, {3.0, 1.0}, {1.0, 3.0}, {0.0, 1.0}});
    const Polytope P(V);
    const PolyZonotope hull = P.poly_zonotope();
    const std::vector<std::vector<double>> corners = aux_corners(hull);
    const std::vector<double> v = V.data();
    bool reached = true;
    for (std::size_t k = 0; k < 5; ++k) {
        bool found = false;
        for (const std::vector<double> &x : corners) {
            found = found || (close(x[0], v[2 * k], 1e-12) && close(x[1], v[2 * k + 1], 1e-12));
        }
        reached = reached && found;
    }
    check(reached, b + ": every vertex");
    Rng rng(5);
    const Tensor points = test::sample(hull, rng, 40);
    check(P.contains(points, "exact", 1e-9).all(), b + ": inside the polytope");
}

/// Hand-checked values: an interval, a point, the empty set.
void known_values(const std::string &b) {
    // the rows x <= 3 and -x <= -1
    const PolyZonotope line =
        Polytope(Tensor({{1.0}, {-1.0}}), Tensor({3.0, -1.0})).poly_zonotope();
    check(close(line.center(), {2.0}, 1e-12) && line.num_dependent() == 1 &&
              close(line.generators().abs(), {1.0}, 1e-12),
          b + ": the interval [1, 3]");
    const PolyZonotope point = Polytope(Tensor({{1.0, 2.0}})).poly_zonotope();
    check(close(point.center(), {1.0, 2.0}) && point.num_dependent() == 0, b + ": a point");
    check(test::raises([&] { Polytope::empty(3).poly_zonotope(); }, Error::empty_set),
          b + ": the empty set has none");
    // the constructor is the same conversion
    const PolyZonotope made{Polytope(Tensor({{1.0, 2.0}}))};
    check(close(made.center(), {1.0, 2.0}), b + ": the constructor");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Polytope::inf(2).poly_zonotope(); }, Error::special_error),
          b + ": the whole space");
    const Polytope open(Tensor({{1.0, 0.0}}), Tensor({1.0}));
    check(test::raises([&] { open.poly_zonotope(); }, Error::special_error), b + ": unbounded");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_are_reached(b);
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Polytope(Tensor({{1.0, 2.0}})).poly_zonotope().dim() == 2, "with the checks off");
    return test::finish("polytope poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
