// test_spectra_shadow_programs_property - the programs of random shadows against closed forms
//
//   PROPERTY   images, sums and hulls of random ellipsoids and zonotopes: their support functions
//              are sqrt(d'Qd) + d'q and d'c + |G'd|_1, added for a sum and the larger one for a
//              hull. Every program of the shadow is compared with these numbers, also while the
//              programs are checked, where no bound may be below them.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// PROPERTY: contSet/@spectraShadow/supportFunc_.m
// PROPERTY: contSet/@spectraShadow/interval.m
// PROPERTY: contSet/@spectraShadow/center.m
// PROPERTY: contSet/@spectraShadow/private/priv_findFeasiblePointSpectrahedron.m
// PROPERTY: contSet/@spectraShadow/contains_.m
// PROPERTY: contSet/@spectraShadow/isBounded.m
// PROPERTY: contSet/@spectraShadow/isFullDim.m
// PROPERTY: contSet/@spectraShadow/representsa_.m
// PROPERTY: contSet/@spectraShadow/randPoint_.m
// PROPERTY: contSet/@spectraShadow/zonotope.m
// PROPERTY: contSet/@spectraShadow/conZonotope.m
// PROPERTY: contSet/@spectraShadow/conPolyZono.m
// PROPERTY: contSet/@spectraShadow/polyZonotope.m
// PROPERTY: contSet/@spectraShadow/zonoBundle.m
// PROPERTY: contSet/@spectraShadow/polytope.m
// PROPERTY: contSet/@spectraShadow/plot.m
// PROPERTY: contSet/@spectraShadow/generateRandom.m
// CORA: contSet/@spectraShadow/supportFunc_.m
// CORA: contSet/@spectraShadow/interval.m
// CORA: contSet/@spectraShadow/center.m
// CORA: contSet/@spectraShadow/private/priv_findFeasiblePointSpectrahedron.m
// CORA: contSet/@spectraShadow/contains_.m
// CORA: contSet/@spectraShadow/isBounded.m
// CORA: contSet/@spectraShadow/isFullDim.m
// CORA: contSet/@spectraShadow/representsa_.m
// CORA: contSet/@spectraShadow/randPoint_.m
// CORA: contSet/@spectraShadow/zonotope.m
// CORA: contSet/@spectraShadow/conZonotope.m
// CORA: contSet/@spectraShadow/conPolyZono.m
// CORA: contSet/@spectraShadow/polyZonotope.m
// CORA: contSet/@spectraShadow/zonoBundle.m
// CORA: contSet/@spectraShadow/polytope.m
// CORA: contSet/@spectraShadow/plot.m
// CORA: contSet/@spectraShadow/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// A random set with its support function known: an ellipsoid and a zonotope, their sum or hull.
struct Known {
    SpectraShadow S;
    Vector q, L, c, G; ///< the ellipsoid {q + L u, |u| <= 1} and the zonotope (c, G), row-major
    int kind;          ///< 0: the sum, 1: the hull, 2: the ellipsoid, 3: the zonotope

    /// The closed form of the largest d'x.
    double value(const Vector &d) const {
        const std::size_t n = d.size();
        double e = 0, z = 0, square = 0;
        for (std::size_t i = 0; i < n; ++i) {
            e += d[i] * q[i];
            z += d[i] * c[i];
        }
        for (std::size_t j = 0; j < n; ++j) {
            double u = 0, g = 0;
            for (std::size_t i = 0; i < n; ++i) {
                u += L[i * n + j] * d[i];
                g += G[i * n + j] * d[i];
            }
            square += u * u;
            z += std::abs(g);
        }
        e += std::sqrt(square);
        return kind == 0 ? e + z : kind == 1 ? std::max(e, z) : kind == 2 ? e : z;
    }
};

/// The set of the seed, of dimension n.
Known aux_random(Rng &rng, int n, int kind) {
    const auto size = int64_t(n);
    const Vector q = rng.uniform(std::size_t(n), -2.0, 2.0), c = rng.uniform(std::size_t(n), -2, 2);
    Vector L = rng.uniform(std::size_t(n) * std::size_t(n), -1.0, 1.0);
    Vector G = rng.uniform(std::size_t(n) * std::size_t(n), -0.5, 0.5);
    for (int i = 0; i < n; ++i) {
        // away from a flat set, in which a walk hardly moves
        L[std::size_t(i) * std::size_t(n + 1)] +=
            L[std::size_t(i) * std::size_t(n + 1)] > 0 ? 0.8 : -0.8;
        G[std::size_t(i) * std::size_t(n + 1)] +=
            G[std::size_t(i) * std::size_t(n + 1)] > 0 ? 0.8 : -0.8;
    }
    const Tensor root = Tensor::from_data(L, {size, size});
    const SpectraShadow E(Ellipsoid(vec(q), root.matmul(root.matrix_transpose())));
    const SpectraShadow Z(Zonotope(vec(c), Tensor::from_data(G, {size, size}).matrix_transpose()));
    const SpectraShadow S = kind == 0   ? E.plus(Z)
                            : kind == 1 ? E.convex_hull(Z)
                            : kind == 2 ? E
                                        : Z;
    return {S, q, L, c, G, kind};
}

/// A random direction of length 1.
Vector aux_direction(Rng &rng, int n) {
    Vector d = test::random_direction(rng, n);
    double square = 0;
    for (const double v : d) {
        square += v * v;
    }
    for (double &v : d) {
        v /= std::sqrt(square);
    }
    return d;
}

/// The inner product.
double aux_dot(const Vector &a, const Vector &b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// The proved bounds are never below the closed form, and near it.
void aux_proved(const Known &k, Rng &rng, const std::string &name) {
    const SpectraShadow &S = k.S;
    const Interval box = S.interval();
    const Zonotope Z = S.zonotope();
    const Polytope outer = S.polytope("outer", 40), inner = S.polytope("inner", 40);
    for (int t = 0; t < 10; ++t) {
        const Vector d = aux_direction(rng, int(S.dim()));
        // the closed form has rounding errors of its own
        const double h = k.value(d), low = h - 1e-14 * (1.0 + std::abs(h));
        const Tensor D = vec(d);
        const double rho = S.support_function(D).item();
        check(rho >= low && rho <= h + 1e-6, name + ": the proved support function");
        check(box.support_function(D).item() >= low && Z.support_function(D).item() >= low &&
                  outer.support_function(D).item() >= low,
              name + ": the proved sets around it");
        check(inner.support_function(D).item() <= h + 1e-6, name + ": the polytope inside");
    }
    check(S.is_bounded() && !S.representsa("emptySet") && !S.representsa("point"),
          name + ": the kind, proved");
}

/// The bounds, points and tests of one set against its closed form.
void aux_programs(const Known &k, Rng &rng, const std::string &name) {
    const int n = int(k.S.dim());
    const SpectraShadow &S = k.S;
    const Interval box = S.interval();
    const Polytope inner = S.polytope("inner", 40), outer = S.polytope("outer", 40);
    const Zonotope Z = S.zonotope();
    const Tensor V = S.vertices(), x = S.center();
    // random directions
    for (int t = 0; t < 4; ++t) {
        const Vector d = aux_direction(rng, n);
        const double h = k.value(d), tol = 1e-5;
        const Tensor D = vec(d);
        const double rho = S.support_function(D).item();
        check(rho >= h - 1e-9 && rho <= h + tol, name + ": support function");
        const SupportVector s = S.support_vector(D);
        check(std::abs(aux_dot(s.x.data(), d) - h) <= tol && S.contains(s.x, "exact", tol).all(),
              name + ": support vector");
        check(aux_dot(x.data(), d) <= h + 1e-6, name + ": center");
        check(outer.support_function(D).item() >= h - 1e-9 &&
                  inner.support_function(D).item() <= h + tol,
              name + ": polytopes");
        check(Z.support_function(D).item() >= h - 1e-9, name + ": zonotope");
        check(test::vertex_support(V, d) >= h - 1e-6, name + ": vertices");
        // a point beyond the bound is outside
        Vector p = s.x.data();
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] += 1e-3 * d[i];
        }
        check(!S.contains(vec(p)).all(), name + ": a point outside");
    }
    for (int i = 0; i < n; ++i) {
        Vector e(std::size_t(n), 0.0);
        e[std::size_t(i)] = 1;
        // the interval against the closed form in the direction of the axis
        check(box.sup().data()[std::size_t(i)] >= k.value(e) - 1e-9 &&
                  box.sup().data()[std::size_t(i)] <= k.value(e) + 1e-5,
              name + ": interval");
    }
    // what kind of set it is
    check(S.is_bounded() && S.is_full_dim() && !S.representsa("emptySet") &&
              !S.representsa("point") && S.contains(x).all(),
          name + ": kinds");
}

/// Random points of every type lie in the set and spread over it.
void aux_points(const Known &k, Rng &rng, const std::string &name) {
    const int n = int(k.S.dim());
    for (const std::string type :
         {"standard", "extreme", "uniform:ballWalk", "uniform:billiardWalk"}) {
        const Tensor P = k.S.rand_point(12, type, rng);
        for (int t = 0; t < 4; ++t) {
            const Vector d = aux_direction(rng, n);
            Vector minus = d;
            for (double &v : minus) {
                v = -v;
            }
            const double high = k.value(d), low = -k.value(minus);
            const double top = test::vertex_support(P, d), bottom = -test::vertex_support(P, minus);
            check(top <= high + 1e-6 && bottom >= low - 1e-6, name + ": inside, " + type);
            check(top - bottom >= 0.15 * (high - low), name + ": spread, " + type);
        }
    }
}

/// An image on a line, a set cut away by a halfspace, and a zonotope of the classes that start
/// from the zonotope.
void aux_derived(const Known &k, Rng &rng, const std::string &name) {
    const int n = int(k.S.dim());
    const Vector d = aux_direction(rng, n);
    const Tensor D = vec(d);
    const double h = k.value(d);
    // d'x >= h + 0.01 leaves nothing, d'x >= h - 0.01 something
    const Tensor A = D.expand_dims(0) * -1.0;
    check(k.S.intersect(SpectraShadow(Polytope(A, vec({-h - 0.01})))).representsa("emptySet"),
          name + ": cut away");
    check(!k.S.intersect(SpectraShadow(Polytope(A, vec({-h + 0.01})))).representsa("emptySet"),
          name + ": a part left");
    if (n > 1) {
        // the image d d' x is a segment along d
        const Tensor M = D.expand_dims(-1).matmul(D.expand_dims(0));
        const auto [full, X] = k.S.linear_map(M).is_full_dim_subspace();
        check(!full && X.size(1) == 1 && std::abs(std::abs(aux_dot(X.data(), d)) - 1) <= 1e-5,
              name + ": the span of an image");
    }
    check(ConZonotope(k.S).support_function(D).item() >= h - 1e-6 &&
              PolyZonotope(k.S).interval().support_function(D).item() >= h - 1e-6 &&
              ConPolyZono(k.S).interval().support_function(D).item() >= h - 1e-6 &&
              k.S.zono_bundle().zonotopes()[0].support_function(D).item() >= h - 1e-6,
          name + ": the conversions");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (const int seed : {1, 2, 3, 4}) {
        for (int kind = 0; kind < 4; ++kind) {
            const int n = 1 + (seed + kind) % 3;
            const Known k = aux_random(rng, n, kind);
            const std::string name = "seed " + std::to_string(seed) + ", kind " +
                                     std::to_string(kind) + ", n " + std::to_string(n);
            test::run_case(name, [&] {
                aux_programs(k, rng, name);
                aux_derived(k, rng, name);
                if (seed == 1) {
                    aux_points(k, rng, name);
                }
                // with proofs
                const LinProgCheckScope checked("on");
                Rng directions(seed);
                aux_proved(k, directions, name);
            });
        }
    }
    // the random sets have the properties asked for
    for (const int seed : {1, 2, 3}) {
        test::run_case("generate_random " + std::to_string(seed), [&] {
            const SpectraShadow flat = SpectraShadow::generate_random(
                rng, 3, std::nullopt, std::nullopt, "uniform", true, true);
            check(flat.is_bounded() && !flat.is_full_dim(), "bounded and degenerate");
            const SpectraShadow open = SpectraShadow::generate_random(
                rng, 2, std::nullopt, std::nullopt, "uniform", false, true);
            check(!open.is_bounded() && !open.is_full_dim(), "unbounded and degenerate");
            const SpectraShadow full = SpectraShadow::generate_random(rng, 2);
            check(full.is_bounded() && full.is_full_dim(), "bounded and full");
        });
    }
    return test::finish("spectra_shadow programs property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
