// test_lean_zono_bundle - the operations of ZonoBundle that the CORALean oracle serves
//
// Bit for bit where CORALean builds the same set: and, cartProd, empty, enlarge, interval,
// isBounded, isIntersecting ("approx": the oracle tests the intervals; "exact": the certificate
// of a common point's linear program, op isIntersectingExact), isequal (members)
// lift and split (at a coordinate: CORALean cuts the box Lambda B along a generator, with Lambda =
// I and B the bundle's interval this is CORA.cpp's cut), reduceCombined and shrink (small bundles,
// one with fewer generators than dimensions, whose basis has no inverse). con_zonotope is compared
// with CORALean's form of the same set, con_poly_zono with it as conPolyZono.ofConZonotope, and
// representsa for the type "emptySet". enclose is in test_lean_zono_bundle_enclose: the oracle's
// `zonoBundle.enclose` takes all combinations of members, CORA's goes member by member.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonoBundle/and_.m
// ORACLE: contSet/@zonoBundle/cartProd_.m
// ORACLE: contSet/@zonoBundle/conPolyZono.m
// ORACLE: contSet/@zonoBundle/conZonotope.m
// ORACLE: contSet/@zonoBundle/empty.m
// ORACLE: contSet/@zonoBundle/enlarge.m
// ORACLE: contSet/@zonoBundle/interval.m
// ORACLE: contSet/@zonoBundle/isBounded.m
// ORACLE: contSet/@zonoBundle/isIntersecting_.m
// ORACLE: contSet/@zonoBundle/isequal.m
// ORACLE: contSet/@zonoBundle/representsa_.m
// ORACLE: contSet/@zonoBundle/lift_.m
// ORACLE: contSet/@zonoBundle/split.m
// ORACLE: contSet/@zonoBundle/reduceCombined.m
// ORACLE: contSet/@zonoBundle/shrink.m
// ORACLE: coracpp/zonoBundle/common_point
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m
// ORACLE: contSet/@contSet/conZonotope.m
// ORACLE: contSet/@contSet/empty.m
// ORACLE: contSet/@contSet/isequal.m
// ORACLE: contSet/@zonoBundle/polytope.m
// ORACLE: contSet/@contSet/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows [from, to) of a matrix.
Tensor aux_rows(const Tensor &T, int64_t from, int64_t to) { return T.slice(0, from, to); }

/// The bundle with every member shifted by `offset` (n): the same shape, far from the original.
ZonoBundle aux_shifted(const ZonoBundle &bundle, const Tensor &offset) {
    std::vector<Zonotope> members;
    for (const Zonotope &Z : bundle.zonotopes()) {
        members.push_back(Z + offset);
    }
    return ZonoBundle(std::move(members));
}

/// The constrained zonotope of a bundle of two members against CORALean's form: the same center and
/// generators, and the agreement of the points as the rows c1 + G1 x1 - c2 - G2 x2 <= 0 and >= 0
/// where CORA has equalities (as for conZonotope.and).
void aux_check_con_zonotope(const ConZonotope &mine, const lean::ConZonotope &theirs) {
    const ConZonotope their = theirs.nominal();
    const auto [A, b_ineq] = theirs.inequalities();
    const int64_t pe = their.A().shape()[0], n = mine.dim();
    oracle::check("conZonotope.c", mine.c().expand_dims(-1), their.c().expand_dims(-1));
    oracle::check("conZonotope.G", mine.generators().matrix_transpose(),
                  their.generators().matrix_transpose());
    oracle::check("conZonotope.A", aux_rows(mine.A(), pe, pe + n), aux_rows(A, 0, n));
    oracle::check("conZonotope.b", aux_rows(mine.b(), pe, pe + n),
                  aux_rows(b_ineq, 0, n).squeeze(-1));
    oracle::check("conZonotope.-A", -aux_rows(mine.A(), pe, pe + n), aux_rows(A, n, 2 * n));
    oracle::check("conZonotope.-b", -aux_rows(mine.b(), pe, pe + n),
                  aux_rows(b_ineq, n, 2 * n).squeeze(-1));
}

/// A bundle of two members of dimension n with m1 and m2 generators.
ZonoBundle aux_uneven(oracle::Random &rnd, int64_t n, int64_t m1, int64_t m2) {
    const Zonotope first = rnd.zonotope(n, m1);
    return ZonoBundle({first, rnd.zonotope(n, m2)});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonoBundle.and", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4), b = rnd.zono_bundle(3, 3, 2);
        oracle::check(a.intersect(b), lean::ZonoBundle(a).intersect(b));
        // an interval joins as the box's zonotope, written out in numbers without rounding
        const Interval I(Tensor({-1.0, -2.0, 0.0}), Tensor({1.0, 4.0, 0.5}));
        const Zonotope box(Tensor({0.0, 1.0, 0.25}),
                           Tensor({{1.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 0.25}}));
        oracle::check(a.intersect(I),
                      lean::ZonoBundle(a).intersect(ZonoBundle(std::vector<Zonotope>{box})));
    });
    oracle::run("zonoBundle.cartProd", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4), b = rnd.zono_bundle(2, 3, 2);
        oracle::check(a.cart_prod(b), lean::ZonoBundle(a).cart_prod(b));
    });
    oracle::run("zonoBundle.conZonotope", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
        aux_check_con_zonotope(a.con_zonotope(), lean::ZonoBundle(a).con_zonotope());
    });
    // the constrained zonotope above, its factors as identifiers
    oracle::run("conPolyZono.ofConZonotope", [](oracle::Random &rnd) {
        for (const ZonoBundle &a :
             {rnd.zono_bundle(3, 2, 4), rnd.zono_bundle(2, 3, 2), rnd.zono_bundle(1, 1, 3)}) {
            oracle::check("conPolyZono", a.con_poly_zono(),
                          lean::ConPolyZono::from_con_zonotope(a.con_zonotope()));
        }
    });
    // members that meet, that are apart, that touch, and a flat one
    oracle::run("zonoBundle.representsa", [](oracle::Random &rnd) {
        const auto agree = [](const ZonoBundle &a) {
            oracle::check(a.representsa("emptySet"),
                          lean::ask("zonoBundle.representsa",
                                    {{"zB", lean::ZonoBundle(a)}, {"type", "emptySet"}})
                              .get<bool>("value"));
        };
        const auto square = [](double x) {
            return Zonotope(Tensor({x, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        };
        for (int k = 0; k < 3; ++k) {
            agree(rnd.zono_bundle(2, 2, 3));
            const Zonotope Z = rnd.zonotope(2, 3);
            agree(ZonoBundle({Z, rnd.zonotope(2, 3) + Tensor({100.0, 0.0})}));
        }
        agree(ZonoBundle(std::vector<Zonotope>{square(0.0)}));
        agree(ZonoBundle({square(0.0), square(2.5)}));
        agree(ZonoBundle({square(0.0), square(2.0)}));
        agree(ZonoBundle({square(0.0), square(1.0), square(-1.5)}));
        agree(ZonoBundle({square(0.0), Zonotope(Tensor({1.5, 0.0}), Tensor({{0.0, 1.0}}))}));
        agree(ZonoBundle::empty(2));
    });
    oracle::run("zonoBundle.empty", [](oracle::Random &) {
        oracle::check(ZonoBundle::empty(3), lean::ZonoBundle::empty(3));
    });
    // the facets of the members, one after the other
    oracle::run("zonoBundle.polytope", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(2, 3, 4);
        oracle::check(a.polytope(),
                      lean::ask("zonoBundle.polytope", {{"zB", lean::ZonoBundle(a)}, {"p", 1}})
                          .get<lean::Polytope>("P"));
    });
    oracle::run("zonoBundle.enlarge", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 3, 4);
        const Tensor factor = rnd.point(3);
        // enlarge a bundle
        oracle::check(Set(a)->enlarge(factor).as<ZonoBundle>(),
                      lean::ZonoBundle(a).enlarge(factor));
    });
    oracle::run("zonoBundle.interval", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 3, 4);
        oracle::check(a.interval(), lean::ZonoBundle(a).interval());
    });
    oracle::run("zonoBundle.split", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
        // a member without extent along the last coordinate: the box is flat there
        const ZonoBundle flat =
            a.intersect(Zonotope(Tensor::zeros({3}), Tensor::eye(3).slice(0, 0, 2)));
        for (const ZonoBundle &bundle : {a, flat}) {
            const Interval I = bundle.interval();
            for (int64_t d = 0; d < 3; ++d) {
                oracle::check(bundle.split(d),
                              lean::ZonoBundle(bundle).split(Tensor::eye(3), lean::Interval(I), d));
            }
        }
    });
    // tiny bundles (the oracle's time grows steeply with the sizes), the last without an inverse
    oracle::run("zonoBundle.reduceCombined", [](oracle::Random &rnd) {
        for (const ZonoBundle &bundle : {rnd.zono_bundle(1, 3, 4), aux_uneven(rnd, 2, 3, 2),
                                         rnd.zono_bundle(3, 2, 2), rnd.zono_bundle(3, 2, 1)}) {
            oracle::check(bundle.reduce_combined(), lean::ZonoBundle(bundle).reduce_combined());
        }
    });
    // members with more generators than dimensions (reduced: n = 1 and 2) and not
    oracle::run("zonoBundle.shrink", [](oracle::Random &rnd) {
        for (const ZonoBundle &bundle : {rnd.zono_bundle(1, 3, 4), aux_uneven(rnd, 2, 3, 1),
                                         aux_uneven(rnd, 3, 3, 2), rnd.zono_bundle(3, 2, 1)}) {
            oracle::check(bundle.shrink(), lean::ZonoBundle(bundle).shrink());
        }
    });
    oracle::run("zonoBundle.isBounded", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
        oracle::check(a.is_bounded(), lean::ZonoBundle(a).is_bounded());
    });
    oracle::run("zonoBundle.isIntersecting", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4), b = rnd.zono_bundle(3, 2, 3);
        const ZonoBundle far = aux_shifted(b, Tensor::from_data({100.0, 100.0, 100.0}, {3}));
        oracle::check(a.is_intersecting(b, "approx", 0.0), lean::ZonoBundle(a).is_intersecting(b));
        oracle::check(a.is_intersecting(far, "approx", 0.0),
                      lean::ZonoBundle(a).is_intersecting(far));
    });
    // the exact test: apart, meeting, touching at a face and apart by one bit of the last place
    oracle::run("zonoBundle.isIntersectingExact", [](oracle::Random &rnd) {
        const auto agree = [](const ZonoBundle &x, const ZonoBundle &y) {
            oracle::check(x.is_intersecting(y), lean::ZonoBundle(x).is_intersecting_exact(y));
        };
        for (int k = 0; k < 4; ++k) {
            const ZonoBundle a = rnd.zono_bundle(3, 2, 4), b = rnd.zono_bundle(3, 2, 3);
            agree(a, b);
            agree(a, aux_shifted(b, Tensor::from_data({100.0, 100.0, 100.0}, {3})));
            agree(a, aux_shifted(a, Tensor::from_data({1.5, -1.0, 0.5}, {3})));
        }
        const auto box = [](double c, double r) {
            return ZonoBundle(
                std::vector<Zonotope>{{Tensor({c, 0.0}), Tensor({{r, 0.0}, {0.0, r}})}});
        };
        agree(box(0.0, 1.0), box(2.0, 1.0));
        agree(box(0.0, 1.0), box(2.0 + 0x1p-51, 1.0));
        agree(box(0.0, 1.0), ZonoBundle::empty(2));
        // a zonotope and an interval join the bundle as one more member
        const auto member = [](const ZonoBundle &x, const Zonotope &Z) {
            oracle::check(x.is_intersecting(Z), lean::ZonoBundle(x).is_intersecting_exact(
                                                    ZonoBundle(std::vector<Zonotope>{Z})));
        };
        for (const double at : {0.0, 2.0, 2.0 + 0x1p-51, 100.0}) {
            const Interval I(Tensor({at - 1.0, -1.0}), Tensor({at + 1.0, 1.0}));
            oracle::check(
                box(0.0, 1.0).is_intersecting(I),
                lean::ZonoBundle(box(0.0, 1.0))
                    .is_intersecting_exact(ZonoBundle(std::vector<Zonotope>{I.zonotope()})));
            member(box(0.0, 1.0), I.zonotope());
        }
        for (int k = 0; k < 4; ++k) {
            const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
            member(a, rnd.zonotope(3, 3));
            member(a, rnd.zonotope(3, 3) + Tensor({100.0, 100.0, 100.0}));
        }
    });
    oracle::run("zonoBundle.isequal", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4), b = rnd.zono_bundle(3, 2, 4);
        // isequal of bundles
        oracle::check(a.isequal(a), lean::ZonoBundle(a).isequal(a));
        oracle::check(a.isequal(b), lean::ZonoBundle(a).isequal(b));
    });
    oracle::run("zonoBundle.lift", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
        const std::vector<int64_t> dims{2, 0, 1};
        oracle::check(a.lift(3, dims), lean::ZonoBundle(a).lift(3, dims));
    });
    // nothing meets the empty interval
    oracle::run("zonoBundle.isIntersectingExact", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 4);
        test::check(!a.is_intersecting(Interval::empty(3)), "isIntersecting: the empty interval");
    });
    return test::finish("lean zono bundle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
