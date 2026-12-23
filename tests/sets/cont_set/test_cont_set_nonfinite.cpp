// test_cont_set_nonfinite - no verdict and no bound from NaN or an infinity
//
// Each entry of a center, a generator, a matrix and an offset is set to NaN, +Inf and -Inf in turn:
// every predicate, support function and enclosure of a polytope, an interval, a level set and a
// constrained zonotope raises Error::reach_set_explosion or answers by the documented meaning (an
// offset +Inf is no row, -Inf the empty set; an infinite end of an interval is open).

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the data as they are

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../level_set/level_set_testing.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const std::vector<double> kBad = {kNaN, kInf, -kInf};


// Helpers -----------------------------------------------------------------------------------------

/// The values with the entry k replaced by v.
std::vector<double> with(std::vector<double> values, std::size_t k, double v) {
    values[k] = v;
    return values;
}

/// A matrix (rows, 2) of the values.
Tensor matrix(const std::vector<double> &values) {
    return Tensor::from_data(values, {int64_t(values.size()) / 2, 2});
}

const std::vector<double> kRows = {1, 0, -1, 0, 0, 1, 0, -1}, kOnes = {1, 1, 1, 1};
const std::vector<double> kCenter = {0.5, 0.25}, kGens = {0.25, 0, 0, 0.25};

/// The box [-1, 1]^2.
Polytope square() { return Polytope(matrix(kRows), vec(kOnes)); }

/// The square with one more equality Ae x = be.
Polytope square_with(const std::vector<double> &ae, double be) {
    return Polytope(matrix(kRows), vec(kOnes), matrix(ae), vec({be}));
}

using Calls = std::vector<std::pair<std::string, std::function<void()>>>;

/// Every call must raise Error::reach_set_explosion.
void refused(const Calls &calls, const std::string &what) {
    for (const auto &[name, call] : calls) {
        check(test::raises(call, Error::reach_set_explosion), what + ": " + name);
    }
}


// The calls ---------------------------------------------------------------------------------------

/// The predicates, the support function and the enclosure of the polytope P.
Calls polytope_calls(const Polytope &P) {
    const Zonotope Z(vec(kCenter), matrix(kGens));
    const Interval I(vec({0.0, 0.0}), vec({0.5, 0.5}));
    return {
        {"contains points", [=] { P.contains(matrix({0, 0})); }},
        {"contains set", [=] { P.contains(Z); }},
        {"is_intersecting polytope", [=] { P.is_intersecting(square()); }},
        {"polytope is_intersecting", [=] { square().is_intersecting(P); }},
        {"polytope contains", [=] { square().contains(P); }},
        {"is_intersecting zonotope", [=] { P.is_intersecting(Z); }},
        {"is_intersecting interval", [=] { P.is_intersecting(I); }},
        {"is_intersecting conZonotope", [=] { P.is_intersecting(ConZonotope(Z)); }},
        {"is_intersecting zonoBundle",
         [=] { P.is_intersecting(ZonoBundle(std::vector<Zonotope>{Z})); }},
        {"is_intersecting points", [=] { P.is_intersecting(matrix({0, 0})); }},
        {"emptySet", [=] { P.representsa("emptySet"); }},
        {"is_bounded", [=] { static_cast<const ContSet &>(P).is_bounded(); }},
        {"support_function", [=] { P.support_function(vec({1.0, 0.0})); }},
        {"interval", [=] { P.interval(); }},
        {"linear_programs", [=] { P.linear_programs({-kInf, -kInf}, {kInf, kInf}).is_empty(); }}};
}

/// The predicates of the sets that take the zonotope Z as their argument.
Calls zonotope_calls(const Zonotope &Z) {
    const LevelSet disc(test::circle(0, 0, 4), 2, CompOp::le);
    const Interval I(vec({-4.0, -4.0}), vec({4.0, 4.0}));
    return {{"polytope contains", [=] { square().contains(Z); }},
            {"polytope is_intersecting", [=] { square().is_intersecting(Z); }},
            {"conZonotope contains", [=] { ConZonotope(I).contains(Z); }},
            {"conZonotope is_intersecting", [=] { ConZonotope(I).is_intersecting(Z); }},
            {"levelSet is_intersecting", [=] { disc.is_intersecting(Z); }},
            {"levelSet contains", [=] { contains(disc, Z); }},
            {"polytope()", [=] { Z.polytope(); }}};
}

/// A NaN or an infinity in each entry of a zonotope as an argument.
void zonotope_argument(const std::string &b) {
    for (const double v : kBad) {
        for (std::size_t k = 0; k < kCenter.size(); ++k) {
            const Zonotope Z(vec(with(kCenter, k, v)), matrix(kGens));
            refused(zonotope_calls(Z), b + " center " + std::to_string(v));
        }
        for (std::size_t k = 0; k < kGens.size(); ++k) {
            const Zonotope Z(vec(kCenter), matrix(with(kGens, k, v)));
            refused(zonotope_calls(Z), b + " generator " + std::to_string(v));
        }
    }
}

/// A NaN or an infinity in each entry of the matrices and a NaN in each offset of a polytope.
void polytope_data(const std::string &b) {
    for (const double v : kBad) {
        for (std::size_t k = 0; k < kRows.size(); ++k) {
            refused(polytope_calls(Polytope(matrix(with(kRows, k, v)), vec(kOnes))),
                    b + " A " + std::to_string(v));
        }
        for (std::size_t k = 0; k < 2; ++k) {
            refused(polytope_calls(square_with(with({1, 1}, k, v), 0.0)),
                    b + " Ae " + std::to_string(v));
        }
    }
    for (std::size_t k = 0; k < kOnes.size(); ++k) {
        refused(polytope_calls(Polytope(matrix(kRows), vec(with(kOnes, k, kNaN)))), b + " b NaN");
    }
    refused(polytope_calls(square_with({1, 1}, kNaN)), b + " be NaN");
}

/// An offset -Inf, or an equality offset +-Inf, is the empty set; an offset +Inf is no row.
void infinite_offsets(const std::string &b) {
    const Zonotope Z(vec(kCenter), matrix(kGens));
    std::vector<Polytope> empty = {square_with({1, 1}, kInf), square_with({1, 1}, -kInf)};
    for (std::size_t k = 0; k < kOnes.size(); ++k) {
        empty.emplace_back(matrix(kRows), vec(with(kOnes, k, -kInf)));
        const Polytope open(matrix(kRows), vec(with(kOnes, k, kInf)));
        check(open.contains(Z) && open.is_intersecting(Z) && !open.representsa("emptySet") &&
                  !static_cast<const ContSet &>(open).is_bounded(),
              b + " b +Inf: no row");
    }
    for (const Polytope &P : empty) {
        const ZonoBundle bundle(std::vector<Zonotope>{Z});
        check(P.representsa("emptySet") && !P.contains(Z) && !P.is_intersecting(Z) &&
                  !P.is_intersecting(square()) && !square().is_intersecting(P) &&
                  !P.is_intersecting(ConZonotope(Z)) && !P.is_intersecting(bundle),
              b + " empty by an offset: verdicts");
        check(P.support_function(vec({1.0, 0.0})).item() == -kInf && P.interval().is_empty(),
              b + " empty by an offset: bounds");
        check(P.linear_programs({-kInf, -kInf}, {kInf, kInf}).is_empty(),
              b + " empty by an offset: programs");
    }
}

/// A NaN bound of an interval is refused; an infinite end is open.
void interval_data(const std::string &b) {
    const std::vector<double> lo = {-1, -1}, hi = {1, 1};
    const Interval unit(vec(lo), vec(hi));
    for (std::size_t k = 0; k < 2; ++k) {
        for (const Interval &I : {Interval(vec(with(lo, k, kNaN)), vec(hi)),
                                  Interval(vec(lo), vec(with(hi, k, kNaN)))}) {
            refused({{"contains points", [=] { I.contains(vec({0.0, 0.0})); }},
                     {"contains set", [=] { contains(I, unit); }},
                     {"contained", [=] { contains(unit, I); }},
                     {"is_intersecting", [=] { I.is_intersecting(unit); }},
                     {"intersected", [=] { unit.is_intersecting(I); }},
                     {"is_intersecting points", [=] { I.is_intersecting(vec({0.0, 0.0})); }},
                     {"representsa", [=] { I.representsa("point"); }},
                     {"is_bounded", [=] { I.is_bounded(); }},
                     {"support_function", [=] { I.support_function(vec({1.0, 0.0})); }},
                     {"polytope contains", [=] { square().contains(I); }},
                     {"polytope is_intersecting", [=] { square().is_intersecting(I); }}},
                    b + " interval NaN");
        }
        // an infinite lower or upper end: the set is a half-line in that coordinate
        const Interval below(vec(with(lo, k, -kInf)), vec(hi)),
            above(vec(lo), vec(with(hi, k, kInf)));
        for (const Interval &I : {below, above}) {
            check(contains(I, unit) && I.is_intersecting(unit).all() && !I.is_bounded().all() &&
                      !contains(unit, I) && !square().contains(I) && square().is_intersecting(I),
                  b + " interval: an infinite end is open");
        }
    }
    refused({{"contains NaN point", [=] { unit.contains(vec({kNaN, 0.0})); }},
             {"polytope NaN point", [] { square().contains(vec({0.0, kNaN})); }},
             {"polytope NaN direction", [] { square().support_function(vec({kNaN, 0.0})); }}},
            b + " NaN point");
}

/// A level set has no data: a NaN point or bound is refused.
void level_set_data(const std::string &b) {
    const LevelSet disc(test::circle(0, 0, 1), 2, CompOp::le);
    for (std::size_t k = 0; k < 2; ++k) {
        const Interval I(vec(with({0, 0}, k, kNaN)), vec({0.5, 0.5}));
        refused({{"contains point", [=] { disc.contains(vec(with({0, 0}, k, kNaN))); }},
                 {"contains interval", [=] { disc.contains(I); }},
                 {"is_intersecting", [=] { disc.is_intersecting(I); }}},
                b + " levelSet NaN");
    }
}

/// A NaN or an infinity in each entry of a constrained zonotope, built with the checks off.
void con_zonotope_data(const std::string &b) {
    const std::vector<double> A = {1, 1};
    for (const double v : kBad) {
        std::vector<ConZonotope> sets;
        {
            const ChecksScope off(false);
            for (std::size_t k = 0; k < 2; ++k) {
                sets.emplace_back(vec(with(kCenter, k, v)), matrix(kGens), matrix(A), vec({0.5}));
                sets.emplace_back(vec(kCenter), matrix(kGens), matrix(with(A, k, v)), vec({0.5}));
            }
            for (std::size_t k = 0; k < kGens.size(); ++k) {
                sets.emplace_back(vec(kCenter), matrix(with(kGens, k, v)), matrix(A), vec({0.5}));
            }
            sets.emplace_back(vec(kCenter), matrix(kGens), matrix(A), vec({v}));
        }
        // every predicate of every such set, with finite operands
        const Zonotope Z(vec(kCenter), matrix(kGens));
        const Interval I(vec({0.0, 0.0}), vec({0.5, 0.5}));
        for (const ConZonotope &C : sets) {
            refused({{"contains points", [=] { C.contains(vec({0.0, 0.0})); }},
                     {"contains zonotope", [=] { C.contains(Z); }},
                     {"contains interval", [=] { C.contains(I); }},
                     {"is_intersecting", [=] { C.is_intersecting(ConZonotope(Z)); }},
                     {"is_intersecting zonotope", [=] { C.is_intersecting(Z); }},
                     {"is_intersecting interval", [=] { C.is_intersecting(I); }},
                     {"emptySet", [=] { C.representsa("emptySet"); }},
                     {"is_bounded", [=] { C.is_bounded(); }},
                     {"support_function", [=] { C.support_function(vec({1.0, 0.0})); }},
                     {"interval", [=] { C.interval(); }},
                     {"polytope is_intersecting", [=] { square().is_intersecting(C); }}},
                    b + " conZonotope " + std::to_string(v));
        }
    }
}

/// The NaN row between two regions of a polygon is no data: every answer stays.
void polygon_regions(const std::string &b) {
    const Polygon two(
        matrix({0, 0, 0.5, 0, 0, 0.5, kNaN, kNaN, -0.5, -0.5, -0.25, -0.5, -0.5, -0.25}));
    check(square().contains(two), b + " polygon of two regions: contained");
    check(two.hausdorff_distance(two) == 0.0, b + " polygon of two regions: to itself 0");
}

/// A program or a cost that is not finite proves nothing.
void linear_programs(const std::string &b) {
    const LinProg good = [] {
        LinProg lp;
        lp.n = 1;
        lp.Aineq = {1.0};
        lp.bineq = {1.0};
        lp.Aeq = {1.0};
        lp.beq = {0.5};
        lp.lb = {-kInf};
        lp.ub = {kInf};
        return lp;
    }();
    const auto nothing = [&](const std::vector<LinProgResult> &q, const std::string &what) {
        check(q.size() == 1 && q[0].lower == -kInf && q[0].upper == kInf && !q[0].feasible &&
                  !q[0].empty,
              b + " linprog: " + what);
    };
    // finite data is certified, and each datum that is not finite leaves nothing
    const LinProgResult fine = linprog(good, {{1.0}}, true).front();
    check(std::isfinite(fine.lower) && fine.feasible && !fine.empty, b + " linprog: finite data");
    for (const double v : kBad) {
        for (auto row : {&LinProg::Aineq, &LinProg::bineq, &LinProg::Aeq, &LinProg::beq}) {
            LinProg lp = good;
            (lp.*row)[0] = v;
            nothing(linprog(lp, {{1.0}}, true), "a row");
            nothing(linprog(lp, {1.0}, {0.0}, {{1.0}}, true), "a row, affine");
        }
        nothing(linprog(good, {{v}}, true), "a cost");
        nothing(linprog(good, {v}, {0.0}, {{1.0}}, true), "G");
        nothing(linprog(good, {1.0}, {v}, {{1.0}}, true), "c");
        nothing(linprog(good, {1.0}, {0.0}, {{v}}, true), "a direction");
    }
    LinProg lp = good;
    lp.lb = {kNaN};
    nothing(linprog(lp, {{1.0}}, true), "a NaN bound");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    std::vector<std::string> names = test::backends();
    names.emplace_back("lean");
    for (const std::string &b : names) {
        const BackendScope scope(b);
        zonotope_argument(b);
        polytope_data(b);
        infinite_offsets(b);
        interval_data(b);
        level_set_data(b);
        con_zonotope_data(b);
        linear_programs(b);
        polygon_regions(b);
    }
    return test::finish("cont_set nonfinite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
