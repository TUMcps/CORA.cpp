// test_lean_zonotope_vertices - the corners of a planar Zonotope against the CORALean oracle
//
// CORALean's polygon lists the 2 (h + 1) corners of the sorted walk, the first and the last corner
// of its second half repeated (they are the last and the first of the first half); CORA.cpp lists
// each corner once. The 2 h corners are compared bit for bit, in order, with those repeats dropped,
// also where generators are parallel (both lists keep the points on an edge). None vanishes. A
// batch whose members have different numbers of corners is compared member by member: the oracle's
// corners of each, then the last one repeated up to the count of the largest (priv_vertex_tensor).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       12-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/vertices_.m
// CORA.cpp: coracpp/contSet/vertex_tensor
// ORACLE: contSet/@contSet/vertices.m
// ORACLE: contSet/@contSet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's corners without the two repeated ones: columns 1 .. h of the second half.
Tensor aux_without_repeats(const Tensor &V, int64_t h) {
    const Tensor first = V.slice(-1, 0, h + 1), second = V.slice(-1, h + 2, 2 * h + 1);
    return Tensor::concat({first, second}, -1);
}

/// The corners of Z, one row each, as the oracle lists them.
Tensor aux_corners(const Zonotope &Z, int64_t h) {
    const Tensor theirs = lean::Zonotope(Z).vertices().V.gather();
    return aux_without_repeats(theirs, h).matrix_transpose();
}

/// The batch of Z1 (m generators) and of Z2 (m - 1 generators, padded by a zero one).
void aux_batch(oracle::Random &rnd, int64_t m) {
    const Zonotope Z1 = rnd.zonotope(2, m), Z2 = rnd.zonotope(2, m - 1);
    const Tensor G2 = Tensor::concat({Z2.generators(), Z2.generators().zeros_like({1, 2})}, -2);
    const Zonotope batch(
        Tensor::concat({Z1.center().expand_dims(0), Z2.center().expand_dims(0)}, 0),
        Tensor::concat({Z1.generators().expand_dims(0), G2.expand_dims(0)}, 0));
    const Tensor V = batch.vertices();
    test::check(V.size(-2) == 2 * m, "batch: the count of the larger member");
    const Tensor mine1 = V.slice(0, 0, 1).squeeze(0), mine2 = V.slice(0, 1, 2).squeeze(0);
    const Tensor theirs1 = aux_corners(Z1, m), theirs2 = aux_corners(Z2, m - 1);
    const Tensor last = theirs2.slice(-2, 2 * (m - 1) - 1, 2 * (m - 1));
    oracle::check("batch, member 1", mine1, theirs1);
    oracle::check("batch, member 2", mine2, Tensor::concat({theirs2, last, last}, -2));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("zonotope.vertices", [](oracle::Random &rnd) {
        for (const int m : {1, 2, 3, 5, 12, 40}) {
            const Zonotope Z = rnd.zonotope(2, m);
            // CORA.cpp's rows (p, 2) as the oracle's columns (2, p)
            const Tensor mine = Z.vertices().matrix_transpose();
            const Tensor theirs = lean::Zonotope(Z).vertices().V.gather();
            oracle::check("m = " + std::to_string(m), mine, aux_without_repeats(theirs, m));
        }
        for (const int64_t m : {3, 5, 12}) {
            aux_batch(rnd, m);
        }
        // a generator along -x, one of length 2^-60 and two directions 2^-45 apart
        for (const Tensor &G :
             {Tensor({{-2.0, 0.0}, {1.0, 1.0}}), Tensor({{1.0, 0.0}, {0.0, 0x1p-60}, {1.0, 1.0}}),
              Tensor({{1.0, 0x1p-45}, {1.0, 0.0}, {0.0, 1.0}}),
              // parallel generators, also opposite ones, in the order given
              Tensor({{1.0, 0.5}, {2.0, 1.0}, {0.0, 1.0}}),
              Tensor({{2.0, 1.0}, {0.0, 1.0}, {-1.0, -0.5}, {0.0, 3.0}})}) {
            const Zonotope Z(Tensor({0.5, -1.0}), G);
            oracle::check(Z.vertices().matrix_transpose(),
                          aux_without_repeats(lean::Zonotope(Z).vertices().V.gather(), G.size(-2)));
        }
    });
    // no oracle for 4-D corners: the 16 of a box are points of the oracle's polytope
    oracle::run("zonotope.vertices", [](oracle::Random &) {
        const Tensor r = Tensor({1.0, 2.0, 3.0, 4.0});
        const Tensor G = Tensor::eye(4).multiply(r);
        const cora::sets::Polytope box(Tensor::concat({Tensor::eye(4), Tensor::eye(4) * -1.0}, 0),
                                       Tensor::concat({r, r}, 0));
        const Tensor V = Zonotope(Tensor::zeros({4}), G).vertices();
        test::check(V.size(0) == 16, "vertices: 16 corners in four dimensions");
        for (int64_t k = 0; k < V.size(0); ++k) {
            test::check(lean::Polytope(box).contains_point(V.slice(0, k, k + 1).matrix_transpose()),
                        "vertices: a corner is a point of the box");
        }
    });
    return test::finish("lean zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
