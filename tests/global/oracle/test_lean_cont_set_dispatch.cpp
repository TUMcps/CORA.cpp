// test_lean_cont_set_dispatch - the entries of the base class against CORALean
//
// lift, volume, boundary_point and representsa are called through `const ContSet &`, the entry that
// every set class shares; the classes answer with the operations that CORALean proves
// (`Zonotope.reindex_exact` and the like for lift, `Interval.volume_le` and `Capsule.volume_le` for
// the volume). The conversions into a class (Capsule(I), Ellipsoid(I)) and the factories
// enclose_points are the entries that CORA's contSet/capsule, ellipsoid and enclosePoints declare.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// ORACLE: contSet/@contSet/boundaryPoint.m [one-sided]
// ORACLE: contSet/@contSet/capsule.m [one-sided]
// ORACLE: contSet/@contSet/ellipsoid.m [one-sided]
// ORACLE: contSet/@contSet/enclosePoints.m [one-sided]
// ORACLE: contSet/@contSet/representsa_emptyObject.m [one-sided]
// ORACLE: contSet/@contSet/lift.m
// ORACLE: contSet/@contSet/lift_.m
// ORACLE: contSet/@contSet/volume.m [one-sided]
// ORACLE: contSet/@contSet/volume_.m [one-sided]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/empty_set.h"
#include "cora/global/oracle/fullspace.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The volume of the base class against the oracle's number.
void aux_volume(const ContSet &S, double theirs) {
    oracle::check("volume", S.volume(), Tensor::from_data({theirs}, {}));
}

/// boundary_point of a box through the base class: the oracle's interval holds the point.
void aux_boundary_point(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 5}) {
        const Interval I = rnd.box(n);
        const ContSet &S = I;
        const Tensor dir = rnd.vector(n).squeeze(-1), start = I.center();
        const Tensor x = S.boundary_point(dir);
        const std::optional<lean::Interval> box =
            lean::Interval(I).boundary_point(lean::Tensor::from(dir), lean::Tensor::from(start));
        oracle::check(std::optional<Interval>(Interval(x, x)), box);
    }
}

/// The capsule of a box: along its widest edge, the index of which the oracle takes.
void aux_capsule(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 5}) {
        const Interval I = rnd.box(n);
        const std::vector<double> width = (I.sup() - I.inf()).data();
        const int64_t k = std::max_element(width.begin(), width.end()) - width.begin();
        oracle::check(Capsule(I),
                      lean::ask("interval.capsule", {{"I", lean::Interval(I)}, {"k", k}})
                          .get<lean::Capsule>("C"));
    }
}

/// The ellipsoid of a box at the scaling sqrt(n) rounded up.
void aux_ellipsoid(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3, 6}) {
        double s = std::sqrt(double(n));
        s = s * s < double(n) ? std::nextafter(s, 2 * s) : s;
        const Interval I = rnd.box(n);
        const lean::Reply r =
            lean::ask("interval.ellipsoid", {{"I", lean::Interval(I)}, {"sigma", s}});
        const Ellipsoid mine(I), theirs = r.get<lean::Ellipsoid>("E").nominal();
        oracle::check("center", mine.q(), theirs.q());
        oracle::check("shape", mine.Q(), theirs.Q());
    }
}

/// enclose_points of the classes whose construction CORALean proves; points as rows here, as
/// columns for the oracle.
void aux_enclose_points(oracle::Random &rnd) {
    const Tensor points = rnd.matrix(3, 12), rows = points.matrix_transpose();
    oracle::check(Interval::enclose_points(rows),
                  lean::Interval::enclose_points(lean::Tensor::from(points)));
    oracle::check(Capsule::enclose_points(rows), lean::Capsule::enclose_points(points));
    oracle::check(Fullspace::enclose_points(rows), lean::Fullspace::enclose_points(points));
}

/// representsa of an empty set through the base class (CORA's representsa_emptyObject).
void aux_empty_object(oracle::Random &) {
    for (const int64_t n : {1, 3}) {
        const EmptySet empty(n);
        const Interval box = Interval::empty(n);
        const Capsule capsule = Capsule::empty(n);
        const ContSet &E = empty, &I = box, &C = capsule;
        for (const char *type : {"emptySet", "point", "origin"}) {
            oracle::check(E.representsa(type, 0.0), lean::EmptySet(n).representsa(type));
            oracle::check(I.representsa(type, 0.0), lean::Interval(box).representsa(type, 0));
        }
        for (const char *type : {"point", "origin"}) {
            oracle::check(C.representsa(type, 0.0), lean::Capsule(capsule).representsa(type));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<int64_t> dims{1, 2, 0};
    // lift through the base class
    oracle::run("zonotope.lift", [&](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(3, 4);
        const ContSet &S = Z;
        oracle::check(S.lift(3, dims).as<Zonotope>(), lean::Zonotope(Z).lift(3, dims));
    });
    oracle::run("conZonotope.lift", [&](oracle::Random &rnd) {
        const ConZonotope Z(rnd.zonotope(3, 4));
        const ContSet &S = Z;
        oracle::check(S.lift(3, dims).as<ConZonotope>(), lean::ConZonotope(Z).lift(3, dims));
    });
    oracle::run("capsule.lift", [&](oracle::Random &rnd) {
        const Capsule C = rnd.capsule(3);
        const ContSet &S = C;
        oracle::check(S.lift(3, dims).as<Capsule>(), lean::Capsule(C).lift(3, dims));
    });
    // volume through the base class
    oracle::run("capsule.volume", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            const Capsule C = rnd.capsule(n);
            aux_volume(C, lean::Capsule(C).volume());
        }
    });
    oracle::run("interval.volume", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            const Tensor a = rnd.point(n), b = rnd.point(n);
            const Interval I(a.minimum(b), a.maximum(b));
            const ContSet &S = I;
            oracle::check(S.volume(), lean::Interval(I).volume());
        }
    });
    // the sets of one constant volume, then the other entries of the base class
    oracle::run("emptySet.volume", [](oracle::Random &) {
        const EmptySet S(3);
        aux_volume(S, lean::EmptySet(3).volume());
    });
    oracle::run("fullspace.volume", [](oracle::Random &) {
        const Fullspace S(3);
        aux_volume(S, lean::Fullspace(3).volume());
    });
    oracle::run("interval.boundaryPoint", aux_boundary_point);
    oracle::run("interval.capsule", aux_capsule);
    oracle::run("interval.ellipsoid", aux_ellipsoid);
    oracle::run("interval.enclosePoints", aux_enclose_points);
    oracle::run("interval.representsa", aux_empty_object);
    return test::finish("lean cont set dispatch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
