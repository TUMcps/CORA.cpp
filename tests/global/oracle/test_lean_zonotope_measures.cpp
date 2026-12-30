// test_lean_zonotope_measures - exact_plus, is_bounded, is_full_dim, isequal, norm, enclose_points,
//
// enclose_many, lift, hausdorff_distance_to_box and the approx is_intersecting of Zonotope against
// the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   30-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// ORACLE: contSet/@zonotope/exactPlus.m
// ORACLE: contSet/@zonotope/isBounded.m
// ORACLE: contSet/@zonotope/isFullDim.m
// ORACLE: contSet/@zonotope/isIntersecting_.m
// ORACLE: contSet/@zonotope/isequal.m
// ORACLE: contSet/@zonotope/norm_.m
// ORACLE: contSet/@zonotope/enclosePoints.m
// ORACLE: contSet/@zonotope/encloseMany.m
// ORACLE: contSet/@zonotope/lift_.m
// ORACLE: contSet/@zonotope/dH2box.m [one-sided]
// ORACLE: contSet/@contSet/isequal.m
// ORACLE: contSet/@contSet/norm.m
// ORACLE: contSet/@contSet/norm_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 200}};

    // the bounds 'naive', 'wgreedy' and 'wopt': the oracle gives the square under the root
    oracle::run("zonotope.dH2box", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            for (const auto &[method, factor] :
                 {std::pair{"naive", 1.0}, {"wgreedy", 2.0}, {"wopt", 2.0}}) {
                const double sq =
                    lean::ask("zonotope.dH2box", {{"Z", lean::Zonotope(Z)}, {"method", method}})
                        .get<double>("sq");
                oracle::check(Z.hausdorff_distance_to_box(method),
                              Tensor::from_data({factor * std::sqrt(sq)}, {}));
            }
        }
    });

    oracle::run("zonotope.exactPlus", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m + 2);
            for (const int k : {0, 2, m + 5}) {
                oracle::check(Z.exact_plus(Z2, k),
                              lean::Zonotope(Z).exact_plus(lean::Zonotope(Z2), k));
            }
        }
    });

    oracle::run("zonotope.isBounded", [&](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(3, 5);
        oracle::check(Z.is_bounded(), lean::Zonotope(Z).is_bounded());
    });

    // approx: a zonotope or an interval below the set's interval enclosure in x0, apart by gap
    oracle::run("zonotope.isIntersectingApprox", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 5}, {5, 8}}) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            const std::vector<double> lo = Z.interval().inf().data();
            // the gaps at the end of the range only on lean, where both intervals are the same
            std::vector<double> gaps = {0.5, -0.5, 2.0};
            if (oracle::pass() == "lean") {
                gaps.insert(gaps.end(), {0.0, 0.25});
            }
            for (const double gap : gaps) {
                for (const double tol : {0.0, 0.25}) {
                    std::vector<double> inf(std::size_t(n), -1e3), sup(std::size_t(n), 1e3);
                    sup[0] = lo[0] - gap;
                    inf[0] = sup[0] - 1.0;
                    const Interval I(Tensor::from_data(inf, {n}), Tensor::from_data(sup, {n}));
                    test::check(Z.is_intersecting(I, "approx", tol) ==
                                    lean::Zonotope(Z).is_intersecting_approx(I, tol),
                                "isIntersecting: the interval's answer");
                }
            }
            // a zonotope near the set and one far from it
            const Zonotope far((Z2.center() * 40.0), Z2.generators());
            for (const Zonotope &S : {Z2, far}) {
                test::check(Z.is_intersecting(S, "approx", 0.0) ==
                                lean::Zonotope(Z).is_intersecting_approx(lean::Zonotope(S), 0.0),
                            "isIntersecting: the zonotope's answer");
            }
        }
    });

    oracle::run("zonotope.isFullDim", [&](oracle::Random &rnd) {
        // checked: CORALean's answer bit for bit, over sizes, scales and flat sets
        const LinProgCheckScope checked("on");
        for (const auto &[n, m] : {std::pair{1, 1}, {2, 3}, {3, 3}, {5, 11}, {4, 2}, {6, 8}}) {
            const Tensor G = rnd.zonotope(n, m).generators();
            const Tensor c = rnd.vector(n).squeeze(-1);
            // the last coordinate flat, and close to flat
            Tensor D = Tensor::ones({n});
            for (const double last : {1.0, 1e-9, 0.0}) {
                D = Tensor::concat({Tensor::ones({n - 1}), Tensor::ones({1}) * last}, 0);
                for (const int exponent : {-40, 0, 15, 40}) {
                    const Zonotope Z(c, G.multiply(D) * std::ldexp(1.0, exponent));
                    oracle::check(Z.is_full_dim(), lean::Zonotope(Z).is_full_dim());
                }
            }
        }
        // parallel generators, scaled
        const Tensor P({{1.0 / 3.0, 2.0 / 3.0}, {2.0 / 3.0, 4.0 / 3.0}, {0.1, 0.2}});
        for (int k = 0; k <= 60; k += 5) {
            const Zonotope Z(Tensor::zeros({2}), P * std::ldexp(1.0, k));
            oracle::check(Z.is_full_dim(), lean::Zonotope(Z).is_full_dim());
            test::check(!Z.is_full_dim(), "isFullDim: parallel generators are flat");
        }
    });

    oracle::run("zonotope.isequal", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            // the oracle's test is structural and certified when true; CORA's accepts more
            test::check(Z.isequal(Z) && lean::Zonotope(Z).isequal(lean::Zonotope(Z)),
                        "isequal: a set equals itself");
            test::check(!Z.isequal(Z2) && !lean::Zonotope(Z).isequal(lean::Zonotope(Z2)),
                        "isequal: two random sets differ");
        }
    });

    oracle::run("zonotope.norm", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            // the oracle returns the square of the bound, CORA.cpp's sum of squares: roots agree
            const double bound = std::sqrt(lean::Zonotope(Z).norm());
            oracle::check(Z.norm().item(), bound);
        }
    });

    oracle::run("zonotope.enclosePoints", [&](oracle::Random &rnd) {
        for (const int n : {2, 3}) {
            const Tensor points = rnd.matrix(n, 20); // CORA's columns (n, 20) for the oracle
            // the oracle takes the orthogonal frame; both use the one of the identity here
            const Tensor U = points.eye_like(n);
            oracle::check(Zonotope::enclose_points(points.matrix_transpose(), U),
                          lean::Zonotope::enclose_points(points, U, "stursberg"));
        }
    });

    oracle::run("zonotope.encloseMany", [&](oracle::Random &rnd) {
        for (const int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
            // few generators: the oracle's time grows fast with their number
            std::vector<int> orders{n, 1};
            if (n <= 4) {
                orders.push_back(2 * n + 3);
            }
            for (const int m : orders) {
                std::vector<Zonotope> Zs;
                std::vector<lean::Zonotope> theirs;
                for (int k = 0; k < 3; ++k) {
                    Zs.push_back(rnd.zonotope(n, m));
                    theirs.emplace_back(Zs.back());
                }
                // a random direction, and one whose entries tie in length
                for (const Tensor &direction : {rnd.direction(n), Tensor::ones({n}).negative()}) {
                    const auto reference = lean::Zonotope::enclose_many(theirs, direction);
                    test::check(reference.has_value(), "encloseMany: the oracle found a box");
                    if (reference) {
                        oracle::check(Zonotope::enclose_many(Zs, direction).first, *reference);
                    }
                }
            }
        }
    });

    oracle::run("zonotope.lift", [&](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(4, 6);
        const std::vector<int64_t> dims{1, 2, 3, 0};
        oracle::check(Z.lift(4, dims), lean::Zonotope(Z).lift(4, dims));
    });
    return test::finish("lean zonotope measures");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
