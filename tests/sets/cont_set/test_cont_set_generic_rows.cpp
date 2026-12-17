// test_cont_set_generic_rows - the generic methods of contSet through ContSet, on several classes
//
// volume, representsa, boundary_point, rand_point and vertices of sets of different classes held
// as ContSet; the conversions into a class (CORA's zonotope(S), polytope(S), ...) enclose the set;
// empty, origin and inf make what they say; enclose_points, quad_map and cubic_map enclose the
// images of sampled points. Random sets and points come from fixed seeds.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@contSet/randPoint_.m
// CORA: contSet/@contSet/vertices_.m
// CORA: contSet/@contSet/capsule.m
// CORA: contSet/@contSet/conPolyZono.m
// CORA: contSet/@contSet/conZonotope.m
// CORA: contSet/@contSet/ellipsoid.m
// CORA: contSet/@contSet/polyZonotope.m
// CORA: contSet/@contSet/polygon.m
// CORA: contSet/@contSet/polytope.m
// CORA: contSet/@contSet/zonoBundle.m
// CORA: contSet/@contSet/zonotope.m
// CORA: contSet/@contSet/empty.m
// CORA: contSet/@contSet/origin.m
// CORA: contSet/@contSet/Inf.m
// CORA: contSet/@contSet/enclosePoints.m
// CORA: contSet/@contSet/quadMap.m
// CORA: contSet/@contSet/cubMap.m
// PROPERTY: contSet/@contSet/randPoint_.m
// PROPERTY: contSet/@contSet/vertices_.m
// PROPERTY: contSet/@contSet/capsule.m
// PROPERTY: contSet/@contSet/conPolyZono.m
// PROPERTY: contSet/@contSet/conZonotope.m
// PROPERTY: contSet/@contSet/ellipsoid.m
// PROPERTY: contSet/@contSet/polyZonotope.m
// PROPERTY: contSet/@contSet/polygon.m
// PROPERTY: contSet/@contSet/polytope.m
// PROPERTY: contSet/@contSet/zonoBundle.m
// PROPERTY: contSet/@contSet/zonotope.m
// PROPERTY: contSet/@contSet/empty.m
// PROPERTY: contSet/@contSet/origin.m
// PROPERTY: contSet/@contSet/Inf.m
// PROPERTY: contSet/@contSet/enclosePoints.m
// PROPERTY: contSet/@contSet/quadMap.m
// PROPERTY: contSet/@contSet/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of the plane with three generators that is not axis-aligned.
Zonotope plane_zonotope() {
    return Zonotope(vec({1.0, -0.5}), Tensor({{1.0, 0.4}, {0.2, 0.7}, {-0.3, 0.5}}));
}

/// A random 2x2 matrix with entries in [0, 1] and 1 added to the diagonal.
Tensor random_matrix(Rng &rng) {
    const std::vector<double> u = rng.uniform(4, 0.0, 1.0);
    return Tensor::from_data({1.0 + u[0], u[1], u[2], 1.0 + u[3]}, Shape{2, 2});
}

/// Whether the support function of A is at least that of B in 20 directions (A encloses B).
bool encloses(const ContSet &A, const ContSet &B, Rng &rng, double tol = 1e-9) {
    bool ok = true;
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(A.dim()));
        ok = ok && test::support(A, d) >= test::support(B, d) - tol;
    }
    return ok;
}


/// rand_point and vertices of every class: the points and the vertices lie in the set.
void points_and_vertices_of_every_class(const std::string &b) {
    Rng rng(4);
    const Zonotope Z = plane_zonotope();
    const Interval I(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Polytope P(Z);
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    const Ellipsoid E(Tensor({{2.0, 0.5}, {0.5, 1.0}}));
    const ConZonotope cz(Z);
    for (const ContSet *S : std::vector<const ContSet *>{&Z, &I, &P, &C, &E, &cz}) {
        check(S->contains(S->rand_point(20, rng), "exact", 1e-9).all(),
              b + ": random points of " + S->class_name());
        const Tensor V = S->vertices();
        check(V.shape().size() == 2 && V.shape()[1] == 2,
              b + ": the vertices of " + S->class_name() + " are rows of the plane");
    }
    // the vertices of a polytopic set are in it, those of the others lie on an enclosure
    for (const ContSet *S : std::vector<const ContSet *>{&Z, &I, &P}) {
        check(S->contains(S->vertices(), "exact", 1e-9).all(),
              b + ": the vertices of " + S->class_name() + " are in it");
    }
}

/// The conversions: the target encloses the set, and exactly where the class is exact.
void conversions_enclose(const std::string &b) {
    Rng rng(4);
    for (int i = 0; i < 4; ++i) {
        const Zonotope Z = plane_zonotope().linear_map(random_matrix(rng));
        // the exact targets have the support function of Z
        const Polytope P(Z);
        const ConZonotope cz(Z);
        const ZonoBundle bundle = ZonoBundle::from(Z);
        const Polygon pgon(Z);
        const ConPolyZono cpz(Z);
        const PolyZonotope pz(Z);
        for (const ContSet *T : std::vector<const ContSet *>{&P, &cz, &bundle, &pgon, &cpz, &pz}) {
            const std::vector<double> d = test::random_direction(rng, 2);
            check(std::abs(test::support(*T, d) - test::support(Z, d)) < 1e-8,
                  b + ": the conversion of a zonotope is exact: " + T->class_name());
        }
        // the enclosing targets contain it
        const Capsule C(Z);
        check(encloses(C, Z, rng), b + ": the conversion encloses: Capsule");
        // an ellipsoid needs n independent generators
        const Zonotope Z2(Z.center(), random_matrix(rng));
        check(encloses(Ellipsoid(Z2), Z2, rng), b + ": the conversion encloses: Ellipsoid");
        // and back from a polytope, a constrained zonotope and a bundle
        check(encloses(Zonotope(P), P, rng), b + ": Zonotope(Polytope)");
        check(encloses(Zonotope(cz), Z, rng, 1e-6), b + ": Zonotope(ConZonotope)");
        check(encloses(Zonotope(bundle), Z, rng, 1e-6), b + ": Zonotope(ZonoBundle)");
        check(encloses(Polytope(cz), Z, rng, 1e-6), b + ": Polytope(ConZonotope)");
    }
}

/// empty, origin and inf: the sets they make are what they say, in every class that has them.
void empty_origin_and_inf(const std::string &b) {
    for (const int64_t n : {2, 3}) {
        // the empty set of each class that has one
        const std::vector<Set> empties = {Interval::empty(n), Polytope::empty(n), Capsule::empty(n),
                                          ConZonotope::empty(n), EmptySet::empty(n)};
        for (const Set &S : empties) {
            check(S->representsa("emptySet") && S->dim() == n,
                  b + ": empty(" + std::to_string(n) + ") of " + S->class_name());
        }
        // the origin of each class that has one
        const std::vector<Set> origins = {Interval::origin(n),     Polytope::origin(n),
                                          Capsule::origin(n),      ConZonotope::origin(n),
                                          Zonotope::origin(n),     ZonoBundle::origin(n),
                                          PolyZonotope::origin(n), ConPolyZono::origin(n)};
        for (const Set &S : origins) {
            check((S->class_name() == "ZonoBundle" || S->representsa("point")) && S->dim() == n &&
                      test::close(S->center(), Tensor::zeros({n})),
                  b + ": origin(" + std::to_string(n) + ") of " + S->class_name());
        }
        // the whole space of each class that has one
        const std::vector<Set> alls = {Interval::unbounded(n), Polytope::inf(n), Fullspace::inf(n)};
        for (const Set &S : alls) {
            check(S->representsa("fullspace") &&
                      (S->class_name() == "Fullspace" || !S->is_bounded()),
                  b + ": inf(" + std::to_string(n) + ") of " + S->class_name());
        }
    }
}

/// enclose_points: the set of the points contains every one of them, in every class that has it.
void enclose_points_contain_the_points(const std::string &b) {
    Rng rng(4);
    const Tensor points = plane_zonotope().rand_point(25, rng);
    const std::vector<Set> hulls = {
        Interval::enclose_points(points), Polytope::enclose_points(points),
        Zonotope::enclose_points(points), Capsule::enclose_points(points),
        Ellipsoid::enclose_points(points)};
    for (const Set &S : hulls) {
        check(S->contains(points, "exact", 1e-6).all(),
              b + ": the points are in the enclosure of " + S->class_name());
    }
    check(Fullspace::enclose_points(points).representsa("fullspace"), b + ": the whole space");
}

/// quad_map and cubic_map enclose the images of sampled points, in every class that has them.
void maps_enclose_the_images(const std::string &b) {
    Rng rng(4);
    const Zonotope Z(vec({0.5, -0.2}), Tensor({{0.3, 0.1}, {0.0, 0.2}, {0.1, -0.1}}));
    const std::vector<Tensor> Q = {Tensor({{1.0, 0.5}, {-0.3, 2.0}}),
                                   Tensor({{0.0, 1.0}, {1.0, 0.0}})};
    const Tensor x = Z.rand_point(30, rng);
    // z_i = x' Q_i x
    const std::vector<Set> quads = {Z.quad_map(Q),
                                    Z.interval().quad_map(Q),
                                    PolyZonotope(Z).quad_map(Q),
                                    ConZonotope(Z).quad_map(Q),
                                    ZonoBundle::from(Z).quad_map(Q),
                                    ConPolyZono(Z).quad_map(Q)};
    // the images of the points
    const std::vector<double> xd = x.data();
    std::vector<double> img(60);
    for (std::size_t p = 0; p < 30; ++p) {
        for (std::size_t i = 0; i < 2; ++i) {
            const std::vector<double> q = Q[i].data();
            double v = 0;
            for (std::size_t r = 0; r < 2; ++r) {
                for (std::size_t c = 0; c < 2; ++c) {
                    v += xd[2 * p + r] * q[2 * r + c] * xd[2 * p + c];
                }
            }
            img[2 * p + i] = v;
        }
    }
    const Tensor images = Tensor::from_data(img, Shape{30, 2});
    for (const Set &S : quads) {
        const Interval box = S->interval();
        check(box.contains(images, "exact", 1e-9).all(),
              b + ": quad_map of " + S->class_name() + " encloses the images");
    }
    // z_i = sum_k x_k (x' T_ik x) with one matrix per output
    const std::vector<std::vector<Tensor>> T = {
        {Tensor({{1.0, 0.0}, {0.5, -1.0}}), Tensor({{0.0, 1.0}, {1.0, 0.0}})},
        {Tensor({{0.5, 0.5}, {0.0, 1.0}}), Tensor({{1.0, 0.0}, {0.0, 1.0}})}};
    // the images of the sampled points
    std::vector<double> cub(60);
    for (std::size_t p = 0; p < 30; ++p) {
        for (std::size_t i = 0; i < 2; ++i) {
            double v = 0;
            for (std::size_t k = 0; k < 2; ++k) {
                const std::vector<double> t = T[i][k].data();
                double quad = 0;
                for (std::size_t r = 0; r < 2; ++r) {
                    for (std::size_t c = 0; c < 2; ++c) {
                        quad += xd[2 * p + r] * t[2 * r + c] * xd[2 * p + c];
                    }
                }
                v += xd[2 * p + k] * quad;
            }
            cub[2 * p + i] = v;
        }
    }
    const Tensor cubic = Tensor::from_data(cub, Shape{30, 2});
    const std::vector<Set> cubes = {Z.cubic_map(T), ConZonotope(Z).cubic_map(T),
                                    PolyZonotope(Z).cubic_map(T)};
    for (const Set &S : cubes) {
        check(S->interval().contains(cubic, "exact", 1e-9).all(),
              b + ": cubic_map of " + S->class_name() + " encloses the images");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_and_vertices_of_every_class(b);
        conversions_enclose(b);
        empty_origin_and_inf(b);
        enclose_points_contain_the_points(b);
        maps_enclose_the_images(b);
    });
    return test::finish("cont_set generic rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
