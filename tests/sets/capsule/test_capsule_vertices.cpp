// test_capsule_vertices - Capsule vertices: a circumscribed polygon in the plane, a zonotope beyond

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/vertices_.m
// CORA: contSet/@capsule/plot3D.m
// PROPERTY: contSet/@capsule/vertices_.m
// PROPERTY: contSet/@capsule/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "testing.h"

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A point gives one vertex; the outline of a planar capsule lies just outside it, at the radius
/// over the cosine of half the angle step, and its hull contains the capsule.
void vertices_in_the_plane(const std::string &b) {
    check(Capsule(vec({1.0, 2.0})).vertices().size(-2) == 1, b + ": a point");
    Rng rng(73);
    const double out = 1 / std::cos(std::numbers::pi / 499 / 2);
    for (int k = 0; k < 3; ++k) {
        const Capsule C = test::random_capsule(rng, 2);
        const Tensor V = C.vertices();
        check(V.size(-2) == 1000, b + ": two half circles of 500 points");
        bool on = true;
        for (const std::vector<double> &p : test::vertex_rows(V)) {
            on = on && close(test::axis_distance(C, p), out * C.r().item(), 1e-9);
        }
        check(on, b + ": every vertex is just outside the radius");
        check(test::vertices_enclose(C, V, rng), b + ": the hull contains the capsule");
    }
}

/// In space and in four dimensions the vertices of a zonotope around the capsule.
void vertices_beyond_the_plane(const std::string &b) {
    Rng rng(79);
    for (const int n : {1, 3, 4}) {
        const Capsule C = test::random_capsule(rng, n);
        check(test::vertices_enclose(C, C.vertices(), rng),
              b + ": the hull contains the capsule in " + std::to_string(n) + "D");
    }
    const Capsule batch(Tensor({{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}),
                        Tensor({{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}), Tensor({0.5, 0.0}));
    const Tensor V = batch.vertices();
    check(V.ndim() == 3 && V.size(0) == 2, b + ": one tensor for a batch");
    check(test::vertex_rows(V, 1).back() == std::vector<double>{1, 1, 1},
          b + ": the point pads with itself");
}

/// A set of dimension zero is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    const Tensor on = C.vertices();
    check(test::raises([&] { Capsule::empty(0).vertices(); }, Error::not_supported),
          "vertices: dimension 0 is refused");
    ChecksScope off(false);
    check(close(C.vertices(), on, 0), "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_in_the_plane(b);
        vertices_beyond_the_plane(b);
    });
    checks_and_their_switch();
    return test::finish("capsule vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
