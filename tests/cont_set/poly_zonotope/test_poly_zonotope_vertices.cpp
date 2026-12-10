// test_poly_zonotope_vertices - PolyZonotope vertices: points whose hull contains the set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// pZ = {(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t}: generators on a and a b, one independent.
PolyZonotope known() {
    return {vec({1.0, 0.0}),
            Tensor::from_data({1, 1, 0, 2}, {2, 2}),
            Tensor::from_data({0, 1}, {1, 2}),
            {{1, 0}, {1, 1}},
            {1, 2}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(5);
        // in the plane a polygon around the set, tighter than the zonotope's
        const Tensor V = known().vertices();
        check(V.ndim() == 2 && V.size(-1) == 2, b + ": vertices (p, 2)");
        check(test::vertices_enclose(known(), V, rng), b + ": the hull contains the set");
        const Tensor Z = known().zonotope().vertices();
        bool tighter = true;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            tighter = tighter && test::vertex_support(V, d) <= test::vertex_support(Z, d) + 1e-9;
        }
        check(tighter, b + ": no wider than the zonotope");
        // the sample points of the set are inside the hull of the vertices
        const Tensor P = known().rand_point(50, rng);
        check(test::vertices_enclose(Polytope(P), V, rng), b + ": random points inside");
    });
    // beyond the plane the zonotope's vertices
    const PolyZonotope S3(vec({0.0, 0.0, 0.0}), Tensor::eye(3), Tensor::zeros({0, 3}),
                          {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {1, 2, 3});
    check(test::close(S3.vertices(), S3.zonotope().vertices(), 0),
          "vertices: the zonotope's in 3D");
    check(test::raises([] { PolyZonotope::empty(0).vertices(); }, Error::not_supported),
          "vertices: dimension zero");
    ChecksScope off(false);
    check(known().vertices().size(-2) > 0, "vertices: valid with the checks off");
    return test::finish("poly_zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
