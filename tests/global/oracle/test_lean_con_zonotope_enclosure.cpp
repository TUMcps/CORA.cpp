// test_lean_con_zonotope_enclosure - the operations of ConZonotope that the CORALean oracle builds
//
// in another form, inside its interval hull
//
// convHull as a hull with inequality rows on the multipliers, enclose with inequality rows,
// interval as a bound from a program, quadMap with CORALean's layout of the new factors, and
// intersectStrip, reduce and split as enclosures of the oracle's own construction (its split cuts
// its own interval): the center c matches bit for bit where kept and CORA.cpp's interval lies
// inside the oracle's. cubMap sums all N^3 terms in closed form: its hull lies inside the oracle's
// up to a relative 1e-10. The interval of a set with constraints is the proved bound of
// linprog_certify, which may lie a few units in the last place outside the oracle's rounded one
// (four are allowed). None of these is bit-exact, so there is no ORACLE tag; intersectStrip at a
// given gain, reduce and split at CORA.cpp's interval are, in test_lean_con_zonotope_rescale_split.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Matthias Althoff, Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conZonotope/convHull_.m
// CORA: contSet/@conZonotope/enclose.m
// CORA: contSet/@conZonotope/intersectStrip.m
// CORA: contSet/@conZonotope/cubMap.m
// CORA: contSet/@conZonotope/interval.m
// CORA: contSet/@conZonotope/reduce.m
// CORA: contSet/@conZonotope/quadMap.m
// CORA: contSet/@conZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval of CORA.cpp inside the oracle's, each proved bound at most four units in the last
/// place outside the oracle's rounded bound.
void aux_check_proved_inside(const Interval &mine, const lean::Interval &theirs) {
    const std::vector<double> lo = mine.inf().data(), hi = mine.sup().data();
    const std::vector<double> blo = theirs.inf().gather().data(),
                              bhi = theirs.sup().gather().data();
    // the bound moved four units in the last place outward
    const auto widen = [](double x, double to) {
        for (int k = 0; k < 4; ++k) {
            x = std::nextafter(x, to);
        }
        return x;
    };
    const double inf = std::numeric_limits<double>::infinity();
    bool ok = lo.size() == blo.size();
    for (std::size_t i = 0; ok && i < lo.size(); ++i) {
        ok = widen(blo[i], -inf) <= lo[i] && hi[i] <= widen(bhi[i], inf);
    }
    test::check(ok, oracle::op_name() + ": inside the oracle's interval (four ulp)");
}

/// The result of an operation that builds another form of the set: its center agrees and its
/// interval lies in the oracle's interval.
void aux_check_hull(const ConZonotope &mine, const lean::ConZonotope &theirs) {
    oracle::check(oracle::op_name() + ".c", mine.c().expand_dims(-1),
                  theirs.nominal().c().expand_dims(-1));
    oracle::check_inside(mine.interval(), theirs.interval());
}

/// The hull of CORA.cpp's cubic map inside the oracle's up to a relative 1e-10: CORA lists the
/// products x_i x_j x_k once and sums them in its order, CORALean sums N^3 terms in closed form, so
/// the bounds differ by a few hundred ulp of the sums of cubes.
void aux_check_cub_map(const ConZonotope &mine, const lean::ConZonotope &theirs) {
    const Interval hull = mine.interval();
    const auto [inf, sup] = theirs.interval().gather();
    const std::vector<double> a = hull.inf().data(), b = inf.data(), c = hull.sup().data(),
                              d = sup.data();
    constexpr double slack = 1e-10;
    bool ok = a.size() == b.size();
    for (std::size_t i = 0; ok && i < a.size(); ++i) {
        ok = a[i] >= b[i] - slack * (1 + std::abs(b[i])) &&
             c[i] <= d[i] + slack * (1 + std::abs(d[i]));
    }
    test::check(ok, oracle::op_name() + ": the hull inside the oracle's up to a relative 1e-10");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("conZonotope.convHull", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2), b = rnd.con_zonotope(3, 4, 1);
        aux_check_hull(a.convex_hull(b), lean::ConZonotope(a).convex_hull(b));
    });
    oracle::run("conZonotope.enclose", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2), b = rnd.con_zonotope(3, 3, 0);
        const Tensor M = rnd.matrix(3, 3);
        aux_check_hull(a.enclose(M, b), lean::ConZonotope(a).enclose(M, b));
    });
    // strip intersection
    oracle::run("conZonotope.intersectStrip", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        const Tensor C = rnd.matrix(2, 3), y = rnd.vector(2), L = rnd.matrix(3, 2);
        const Tensor phi = rnd.matrix(2, 1).abs();
        // phi and y (k); the oracle takes CORA's columns
        aux_check_hull(a.intersect_strip(C, phi.squeeze(-1), y.squeeze(-1), L),
                       lean::ConZonotope(a).intersect_strip(C, phi, y, L));
    });
    oracle::run("conZonotope.cubMap", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(2, 3, 0);
        std::vector<std::vector<Tensor>> T(2);
        std::vector<std::vector<lean::Tensor>> theirs_T(2);
        for (int i = 0; i < 2; ++i) {
            for (int k = 0; k < 2; ++k) {
                T[i].push_back(rnd.matrix(2, 2));
                theirs_T[i].emplace_back(T[i].back());
            }
        }
        aux_check_cub_map(a.cubic_map(T), lean::ConZonotope(a).cub_map(theirs_T));
    });
    oracle::run("conZonotope.interval", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        // interval hull and bounds
        aux_check_proved_inside(a.interval(), lean::ConZonotope(a).interval());
    });
    // reduce, quadMap and split build another form of the set: CORALean's layout of the new factors
    oracle::run("conZonotope.reduce", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(2, 8, 2);
        aux_check_proved_inside(a.reduce(2).interval(), lean::ConZonotope(a).reduce(2).interval());
    });
    oracle::run("conZonotope.quadMap", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(2, 3, 0);
        const std::vector<Tensor> Q{rnd.matrix(2, 2), rnd.matrix(2, 2)};
        const std::vector<lean::Tensor> theirs_Q(Q.begin(), Q.end());
        oracle::check_inside(a.quad_map(Q).interval(),
                             lean::ConZonotope(a).quad_map(theirs_Q).interval());
    });
    oracle::run("conZonotope.split", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        const auto mine = a.split(1);
        const auto theirs = lean::ConZonotope(a).split(1);
        oracle::check_inside(mine.first.interval(), theirs.first.interval());
        oracle::check_inside(mine.second.interval(), theirs.second.interval());
    });
    return test::finish("lean con zonotope enclosure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
