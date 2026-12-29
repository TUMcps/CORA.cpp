// test_proved_verdicts - verdicts with a proof in exact arithmetic, on values checked by hand
//
// With the check of the programs on (LinProgCheckScope), membership, full dimension, the tests of
// ellipsoids and the programs of spectrahedral shadows answer with a proof on every backend; away
// from the boundary they agree with the answers without it.
//
// See also: ConZonotope::contains, ZonoBundle::is_full_dim, Ellipsoid::contains

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The segment from (1, 0) to (0, 1), and the square with one factor pinned.
void aux_con_zonotopes(const std::string &b) {
    const Tensor eye = Tensor::eye(2);
    const ConZonotope segment(vec({0.0, 0.0}), eye, Tensor({{1.0, 1.0}}), vec({1.0}));
    const Tensor points({{0.5, 0.5}, {1.0, 0.0}, {0.1, 0.9}, {0.5, 0.6}, {1.5, -0.5}});
    check(segment.contains(points).tensor().data() == std::vector<double>{1.0, 1.0, 1.0, 0.0, 0.0},
          b + ": points of a segment");
    check(!segment.is_full_dim() && ConZonotope(vec({0.0, 0.0}), eye).is_full_dim(),
          b + ": a segment and a square");
    const ConZonotope pinned(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                             Tensor({{0.0, 0.0, 1.0}}), vec({1.0}));
    check(pinned.is_full_dim(), b + ": a factor on its bound");
    // squares that overlap, and that share an edge
    const Zonotope square(vec({0.0, 0.0}), eye);
    check(ZonoBundle({square, Zonotope(vec({1.5, 0.0}), eye)}).is_full_dim() &&
              !ZonoBundle({square, Zonotope(vec({2.0, 0.0}), eye)}).is_full_dim(),
          b + ": bundles");
}

/// The set {(a + a b / 5, b + a b / 5)} and its part with |a - b| <= 1/2.
void aux_poly_zonotopes(const std::string &b) {
    const PolyZonotope S(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.2, 0.2}}),
                         Tensor::zeros({0, 2}), {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
    const Tensor points({{0.0, 0.0}, {0.55, 0.55}, {-0.45, -0.45}, {0.3, -0.6}, {1.3, 0.0}});
    check(S.contains(points, "approx").tensor().data() ==
              std::vector<double>{1.0, 1.0, 1.0, 1.0, 0.0},
          b + ": points of a polynomial zonotope");
    const ConPolyZono near(S.center(), S.generators(), {{1, 0, 0}, {0, 1, 0}, {1, 1, 0}},
                           Tensor({{1.0, -1.0, -0.5}}), vec({0.0}),
                           {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, Tensor::zeros({0, 2}), {1, 2, 3});
    check(near.contains(points, "approx").tensor().data() ==
              std::vector<double>{1.0, 1.0, 1.0, 0.0, 0.0},
          b + ": points with a constraint");
}

/// The unit disk and the ellipse with the half axes 2 and 1.
void aux_ellipsoids(const std::string &b) {
    const Ellipsoid disk(Tensor::eye(2)), ellipse(Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(disk.contains(Tensor({{0.6, 0.8}, {1.0, 0.0}, {0.8, 0.7}})).tensor().data() ==
              std::vector<double>{1.0, 1.0, 0.0},
          b + ": points of the disk");
    // the corner (1.2, 0.8) of the box: 0.36 + 0.64 = 1
    const Interval box(vec({-1.2, -0.8}), vec({1.2, 0.8})), wide(vec({-1.3, -0.8}), box.sup());
    check(ellipse.contains(box) && !ellipse.contains(wide), b + ": boxes in an ellipse");
    check(ellipse.contains(box * 0.5, "approx") && !ellipse.contains(wide, "approx"),
          b + ": boxes by the semidefinite bound");
    check(ellipse.contains(disk) && !disk.contains(ellipse), b + ": ellipsoids, one center");
    check(ellipse.contains(Ellipsoid(vec({1.0, 0.0}), Tensor::eye(2) * 0.25)) &&
              !ellipse.contains(Ellipsoid(vec({1.6, 0.0}), Tensor::eye(2) * 0.25)),
          b + ": a disk beside the center");
    check(disk.is_intersecting(Ellipsoid(vec({1.9, 0.0}), Tensor::eye(2))) &&
              !disk.is_intersecting(Ellipsoid(vec({2.1, 0.0}), Tensor::eye(2))),
          b + ": disks that meet and that do not");
    check(ellipse.is_bad_dir(disk, Tensor({{1.0, 0.0}, {0.0, 1.0}})) ==
              std::vector<bool>{true, false},
          b + ": directions");
}

/// A polytope with a redundant row, and a cut one.
void aux_polytopes(const std::string &b) {
    const Tensor A({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}, {1.0, 1.0}});
    const Polytope square(A.slice(0, 0, 4), Tensor::ones({4}));
    const Polytope redundant(A, vec({1.0, 1.0, 1.0, 1.0, 5.0}));
    const Polytope cut(A, vec({1.0, 1.0, 1.0, 1.0, 0.5}));
    check(square.isequal(redundant) && !square.isequal(cut), b + ": equal polytopes");
    check(square.contains(cut) && !cut.contains(square), b + ": a polytope in another");
    // rows in other units, off by less than the tolerance or by more, also over an unbounded set
    const Tensor row({{3.0, 5.0}}), one = vec({1.0});
    const auto moved = [&](double by) {
        return Polytope(Tensor({{3e6, 5e6 * (1.0 + by)}}), vec({1e6}));
    };
    check(Polytope(row, one).isequal(moved(1e-12), 1e-9) &&
              !Polytope(row, one).isequal(moved(1e-6), 1e-9) &&
              !Polytope(row, one).isequal(moved(1e-12), 0.0),
          b + ": halfplanes up to a tolerance");
    check(square.isequal(Polytope(A.slice(0, 0, 4), Tensor::ones({4}) * (1.0 + 1e-12)), 1e-9) &&
              !square.isequal(Polytope(A.slice(0, 0, 4), Tensor::ones({4}) * (1.0 + 1e-6)), 1e-9),
          b + ": squares up to a tolerance");
}

/// The bounds of the unit disk and of what is made of it: semidefinite constraints.
void aux_blocks(const SpectraShadow &disk, const std::string &b) {
    const double value = disk.support_function(Tensor({{3.0, 4.0}})).item();
    check(value >= 5.0 - 1e-14 && value < 5.0 + 1e-6, b + ": a support value of a disk");
    check(disk.is_bounded() && !disk.representsa("point") && !disk.representsa("emptySet") &&
              disk.zonotope().contains(Tensor({{0.6, 0.8}}), "exact", 1e-9).all(),
          b + ": the bounds of a disk");
    // units far from 1
    for (const double size : {1e-4, 1e4}) {
        const SpectraShadow scaled(Ellipsoid(Tensor::eye(2) * (size * size)));
        const double end = scaled.interval().sup().data()[0];
        check(end >= size * (1.0 - 1e-14) && end < size * (1.0 + 1e-3), b + ": a scaled disk");
    }
    // empty, a point and unbounded
    const auto at = [](double x) {
        return SpectraShadow(Ellipsoid(vec({x, 0.0}), Tensor::eye(2)));
    };
    check(disk.intersect(at(5.0)).representsa("emptySet"), b + ": two disks apart");
    check(!disk.intersect(at(1.0)).representsa("emptySet"), b + ": two disks that meet");
    check(SpectraShadow(Ellipsoid(Tensor::zeros({2, 2}))).representsa("origin"),
          b + ": the origin");
    check(!disk.cart_prod(SpectraShadow(Polytope(Tensor({{-1.0}}), vec({1.0})))).is_bounded(),
          b + ": a disk times a halfline");
}

/// Shadows of linear rows: a rectangle, a halfline, a point and the empty set; and a disk.
void aux_shadows(const std::string &b) {
    const SpectraShadow box = Interval(vec({-1.0, 0.0}), vec({3.0, 1.0})).spectra_shadow();
    const Tensor points({{3.0, 1.0}, {0.0, 0.5}, {3.1, 0.5}});
    check(box.contains(points).tensor().data() == std::vector<double>{1.0, 1.0, 0.0},
          b + ": points of a box");
    const double value = box.support_function(Tensor({{1.0, 2.0}})).item();
    check(std::abs(value - 5.0) < 1e-9, b + ": a support value");
    check(box.is_bounded() && box.is_full_dim() && !box.representsa("point"), b + ": a box");
    check(box.zonotope().contains(points.slice(0, 0, 1), "exact", 1e-9).all(),
          b + ": the zonotope around it");
    const SpectraShadow line(Polytope(Tensor({{-1.0}}), vec({1.0})));
    check(!line.is_bounded() && line.is_full_dim(), b + ": a halfline");
    check(test::raises([&] { (void)line.zonotope(); }, Error::not_supported),
          b + ": no zonotope around it");
    const SpectraShadow point(Interval(vec({2.0, 0.0}), vec({2.0, 0.0})));
    check(point.representsa("point") && !point.representsa("origin") && !point.is_full_dim(),
          b + ": a point");
    const SpectraShadow none(Polytope(Tensor({{1.0}, {-1.0}}), vec({1.0, -2.0})));
    check(none.representsa("emptySet") && !box.representsa("emptySet"), b + ": the empty set");
    // an inequality that keeps a block
    const SpectraShadow disk(Ellipsoid(Tensor::eye(2)));
    check(disk.contains(Tensor({{0.6, 0.8}, {0.0, 0.0}, {0.9, 0.8}})).tensor().data() ==
                  std::vector<double>{1.0, 1.0, 0.0} &&
              disk.is_full_dim(),
          b + ": a disk");
    aux_blocks(disk, b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const char *mode : {"on", "off"}) {
            const LinProgCheckScope scope(mode);
            const std::string name = b + ", check " + mode;
            aux_con_zonotopes(name);
            aux_poly_zonotopes(name);
            aux_ellipsoids(name);
            aux_polytopes(name);
            aux_shadows(name);
        }
    });
    return test::finish("proved verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
