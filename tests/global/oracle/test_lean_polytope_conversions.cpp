// test_lean_polytope_conversions - the conversions of a polytope against the CORALean oracle
//
// The constrained zonotope ("exact:supportFunc") and the constrained polynomial zonotope with the
// interval hull of the polytope as the box the oracle encloses the rows in, and the polynomial
// zonotope of a vertex form, bit for bit at nearest. The conversions are called by their
// constructors, which are the methods con_zonotope, con_poly_zono and poly_zonotope. Random
// polytopes with equality rows too; vertex forms of one to seven vertices in convex position, so
// that every vertex is extreme. A constrained zonotope and a bundle are compared through the
// vertices CORA.cpp computes for them. The oracle's factors are numbered anew.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/conZonotope.m
// ORACLE: contSet/@polytope/conPolyZono.m
// ORACLE: contSet/@polytope/polyZonotope.m
// ORACLE: contSet/@conZonotope/polyZonotope.m
// ORACLE: contSet/@zonoBundle/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A bounded polytope of dimension n: the rows of the box [-2, 2]^n and two random cuts that keep
/// the origin, with one random equality through it if asked for.
Polytope aux_bounded(oracle::Random &rnd, int64_t n, bool equality) {
    const Tensor I = Tensor::eye(n), A = Tensor::concat({I, I.negative(), rnd.matrix(2, n)}, 0);
    std::vector<double> b(std::size_t(2 * n), 2.0);
    for (int i = 0; i < 2; ++i) {
        b.push_back(rnd.uniform(0.1, 1.0));
    }
    const Tensor offsets = Tensor::from_data(b, {2 * n + 2});
    if (!equality) {
        return Polytope(A, offsets);
    }
    return Polytope(A, offsets, rnd.matrix(1, n), Tensor::zeros({1}));
}

/// The constrained zonotope and the constrained polynomial zonotope of P against the oracle's.
void aux_halfspaces(const Polytope &P) {
    const Interval box = P.interval();
    const lean::Reply reply = lean::ask("polytope.conZonotopeBox",
                                        {{"P", lean::Polytope(P)}, {"B", lean::Interval(box)}});
    oracle::check(ConZonotope(P), reply.get<lean::ConZonotope>("cZ"));
    oracle::check(ConPolyZono(P), lean::ConPolyZono::from_polytope(P, box));
}

/// The polynomial zonotope of the vertices V (k, n), in their order, against the oracle's.
void aux_vertices(const Tensor &V) {
    const Polytope P(V);
    const lean::Reply reply = lean::ask("polytope.polyZonotope", {{"P", lean::Polytope(P)}});
    oracle::check_renamed(PolyZonotope(P), reply.get<lean::PolyZonotope>("P"));
}

/// The polynomial zonotope of a set that goes through its vertices: the oracle's of the vertices
/// CORA.cpp computes.
void aux_through_vertices(const PolyZonotope &pz, const Polytope &P) {
    const lean::Reply reply =
        lean::ask("polytope.polyZonotope", {{"P", lean::Polytope(Polytope(P.vertices()))}});
    oracle::check_renamed(pz, reply.get<lean::PolyZonotope>("P"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polytope.polyZonotope")) {
        return 0;
    }
    oracle::run("polytopeHalfspaceConversions", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            aux_halfspaces(aux_bounded(rnd, n, false));
            aux_halfspaces(aux_bounded(rnd, n, n > 1));
        }
        // long rows: the sums of the products run in the same order
        aux_halfspaces(aux_bounded(rnd, 9, true));
        aux_halfspaces(aux_bounded(rnd, 17, false));
    });
    oracle::run("polytopeVertexConversions", [](oracle::Random &rnd) {
        // one point, two points, and points on a circle, on a sphere cap and on a line
        aux_vertices(rnd.matrix(1, 3));
        aux_vertices(rnd.matrix(2, 4));
        aux_vertices(Tensor({{-1.0}, {2.5}}));
        for (int64_t k = 3; k <= 7; ++k) {
            std::vector<double> circle;
            for (int64_t i = 0; i < k; ++i) {
                const double angle = (double(i) + rnd.uniform(0.0, 0.5)) * 6.0 / double(k);
                circle.push_back(std::cos(angle));
                circle.push_back(std::sin(angle));
            }
            aux_vertices(Tensor::from_data(circle, {k, 2}));
        }
    });
    oracle::run("throughVerticesConversions", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            const ConZonotope cz(rnd.matrix(1, n).squeeze(0), rnd.matrix(n + 2, n),
                                 rnd.matrix(1, n + 2), Tensor::zeros({1}));
            aux_through_vertices(PolyZonotope(cz), cz.polytope());
            const Zonotope Z(Tensor::zeros({n}), rnd.matrix(n + 1, n));
            const ZonoBundle bundle({Z, Z + rnd.matrix(1, n).squeeze(0) * 0.1});
            aux_through_vertices(PolyZonotope(bundle), bundle.polytope());
        }
    });
    return test::finish("lean polytope conversions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
