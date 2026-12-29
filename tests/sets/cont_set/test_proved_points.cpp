// test_proved_points - points that are returned only if they are proved to lie in their set
//
// While the programs are checked, the vertices, centers and random points of the sets that a solver
// or a decomposition gives are proved; for ordinary sets, flat, small and large ones among them,
// they are the same points as without the check.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A normal matrix (rows, cols) times the scale.
Tensor aux_matrix(Rng &rng, int64_t rows, int64_t cols, double scale = 1.0) {
    return Tensor::from_data(rng.normal(std::size_t(rows * cols), scale), {rows, cols});
}

Tensor aux_vector(Rng &rng, int64_t n, double scale = 1.0) {
    return Tensor::from_data(rng.normal(std::size_t(n), scale), {n});
}

/// The points of f are the same while they are proved, up to a share of 1e-6 of their size: a
/// nearly singular ellipsoid gives those next to them. An error names the set.
template <class F>
void aux_same(const std::string &what, const F &f) {
    const Tensor plain = f();
    const double size = std::max(1.0, plain.abs().max().item());
    try {
        const LinProgCheckScope checked("on");
        check(test::close(f(), plain, 1e-6 * size), what + ": the same points");
    } catch (const std::exception &e) {
        check(false, what + ": " + e.what());
    }
}

/// The random points of the types, from the same start.
template <class S>
void aux_random(const std::string &what, const S &set, const std::vector<std::string> &types) {
    for (const std::string &type : types) {
        aux_same(what + ", " + type, [&] {
            Rng rng(3);
            return set.rand_point(5, type, rng);
        });
    }
}

/// Polytopes, constrained zonotopes and bundles of the size n and the scale.
void aux_linear_sets(const std::string &what, Rng &rng, int64_t n, double scale) {
    const Zonotope Z(aux_vector(rng, n, scale), aux_matrix(rng, n + 2, n, scale));
    const Polytope P = Z.polytope();
    aux_same(what + ": a polytope", [&] { return P.vertices(); });
    aux_random(what + ": a polytope", P, {"standard", "extreme"});
    // a constraint that the factors 0.5 hold
    const Tensor A = aux_matrix(rng, 1, n + 2);
    const ConZonotope cz(Z.center(), Z.generators(), A,
                         A.matmul((Tensor::ones({n + 2, 1}) * 0.5)).squeeze(-1));
    aux_same(what + ": a constrained zonotope", [&] { return cz.center(); });
    aux_same(what + ": a constrained zonotope", [&] { return cz.vertices(); });
    aux_random(what + ": a constrained zonotope", cz, {"standard", "extreme"});
    const ZonoBundle B({Z, Zonotope(Z.center(), aux_matrix(rng, n + 1, n, scale))});
    aux_same(what + ": a bundle", [&] { return B.center(); });
    // the proof may keep more points of a face than its corners
    {
        const int64_t corners = B.vertices().size(0);
        const LinProgCheckScope checked("on");
        check(B.vertices().size(0) >= corners, what + ": the vertices of a bundle");
    }
    aux_random(what + ": a bundle", B, {"standard", "extreme"});
}

/// Ellipsoids of full rank and flat ones, a constrained polynomial zonotope, a polygon and a
/// spectrahedral shadow.
void aux_curved_sets(const std::string &what, Rng &rng, int64_t n, double scale) {
    for (const int64_t rank : {n, n - 1}) {
        // a flat one is a set only while its rounding stays below an absolute tolerance
        const Tensor G = aux_matrix(rng, n, rank, rank < n ? std::min(scale, 1.0) : scale);
        const Tensor Q = G.matmul(G.matrix_transpose());
        const Ellipsoid E(aux_vector(rng, n, scale), (Q + Q.matrix_transpose()) * 0.5);
        aux_random(what + ": an ellipsoid of rank " + std::to_string(rank), E,
                   {"standard", "extreme"});
    }
    const ConPolyZono constrained(aux_vector(rng, n, scale), aux_matrix(rng, 3, n, scale),
                                  {{1, 0}, {0, 1}, {1, 1}}, Tensor({{1.0, 1.0}}), Tensor({0.5}),
                                  {{2, 0}, {0, 1}}, Tensor::zeros({0, n}), {0, 1});
    aux_random(what + ": a constrained polynomial zonotope", constrained, {"standard", "extreme"});
    const Zonotope flat(aux_vector(rng, 2, scale), aux_matrix(rng, 4, 2, scale));
    aux_random(what + ": a polygon", Polygon(flat.vertices()), {"standard"});
    const Zonotope Z(aux_vector(rng, n, scale), aux_matrix(rng, n + 1, n, scale));
    const SpectraShadow shadow = Z.polytope().spectra_shadow();
    aux_same(what + ": a shadow", [&] { return shadow.center(); });
    aux_random(what + ": a shadow", shadow, {"standard"});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (std::uint64_t seed = 0; seed < 3; ++seed) {
        Rng rng(seed);
        for (const int64_t n : {2, 3}) {
            for (const double scale : {0.01, 1.0, 100.0}) {
                const std::string what = "seed " + std::to_string(seed) +
                                         ", n = " + std::to_string(n) + ", scale " +
                                         std::to_string(scale);
                aux_linear_sets(what, rng, n, scale);
                aux_curved_sets(what, rng, n, scale);
            }
        }
    }
    return test::finish("proved points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
