// test_lean_con_zonotope_programs - the linear programs of a constrained zonotope against CORALean
//
// `priv_range`, `priv_support`, `priv_is_empty` and `priv_factor_ranges` of ConZonotope against
// `conZonotope.factorPrograms` with `certify` (LinProg.certify, LinProg.certifyAffine) at dtype
// nearest, bit for bit: emptiness, the range of every factor, and per direction d the range of
// d'(c + G x) and the largest value (the points are compared by
// test_lean_polytope_solver_programs). A bound that is not proved is infinite. The sets are random
// with constraints that a factor vector satisfies, without constraints, and empty (a constraint no
// factor in the unit box meets); the directions are random, an axis and zero. A result is the
// oracle's up to the sign of a zero.
//
// ConZonotope.interval: with constraints the certified range of every axis over the compacted set
// (the same programs), without constraints the interval of the zonotope.
//
// The support function of ConZonotope is the certified largest value along d, that of ZonoBundle
// the same for the oracle's constrained zonotope of the bundle.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: coracpp/conZonotope/factor_programs
// ORACLE: coracpp/global/linprog
// ORACLE: contSet/@conZonotope/interval.m
// ORACLE: contSet/@conZonotope/supportFunc_.m
// ORACLE: contSet/@zonoBundle/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows (each of `cols` numbers) of the row-major values.
std::vector<std::vector<double>> aux_rows(const std::vector<double> &values, int64_t cols) {
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; k + std::size_t(cols) <= values.size() && cols > 0;
         k += std::size_t(cols)) {
        rows.emplace_back(values.begin() + std::ptrdiff_t(k),
                          values.begin() + std::ptrdiff_t(k) + cols);
    }
    return rows;
}

const double kInf = std::numeric_limits<double>::infinity();

/// A bound of CORA.cpp against the oracle's: the same where the oracle proves one, else infinite
/// toward the side it bounds.
void aux_bound(double mine, double theirs, bool upper, const std::string &what) {
    test::check(std::isnan(theirs) ? mine == (upper ? kInf : -kInf) || std::isnan(mine)
                                   : mine == theirs,
                "conZonotope programs: " + what);
}

/// The range and the support along d against the oracle's answer.
void aux_direction(const HostConZonotope &H, const std::vector<double> &d,
                   const lean::ConZonotopeDirection &theirs) {
    const auto range = priv_range(H, d);
    check(range.has_value(), theirs.range.has_value());
    if (range && theirs.range) {
        aux_bound(range->first, theirs.range->first, false, "a range");
        aux_bound(range->second, theirs.range->second, true, "a range");
    }
    const auto support = priv_support(H, d);
    check(support.has_value(), theirs.support.has_value());
    if (support && theirs.support) {
        aux_bound(support->value, theirs.support->first, true, "a support");
    }
}

/// The set against the oracle's certified programs, for three directions.
void aux_agree(Random &rnd, const ConZonotope &cz) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    // 1. the set on the wire
    lean::ConZonotopeData Z{H.n, H.m, H.c, aux_rows(H.G, H.m), aux_rows(H.A(), H.m), H.b()};
    // 2. the directions: random, an axis, zero
    std::vector<std::vector<double>> directions = {rnd.direction(H.n).data(),
                                                   std::vector<double>(std::size_t(H.n), 0.0),
                                                   std::vector<double>(std::size_t(H.n), 0.0)};
    directions[2][0] = 1.0;
    const lean::ConZonotopePrograms theirs = lean::con_zonotope_programs(Z, directions, true);
    // 3. emptiness and the range of every factor
    check(priv_is_empty(H), theirs.is_empty);
    const auto ranges = priv_factor_ranges(H);
    for (std::size_t j = 0; j < ranges.first.size(); ++j) {
        aux_bound(ranges.first[j], theirs.factor_ranges.first[j], false, "a factor range");
        aux_bound(ranges.second[j], theirs.factor_ranges.second[j], true, "a factor range");
    }
    // 4. per direction the range and the support
    for (std::size_t i = 0; i < directions.size(); ++i) {
        aux_direction(H, directions[i], theirs.directions[i]);
    }
}

/// ConZonotope.interval of a set with points: every axis range of the programs of the compacted
/// set, or the interval of the zonotope without constraints.
void aux_interval(const ConZonotope &cz) {
    const Interval mine = cz.interval();
    const std::vector<double> lo = mine.inf().data(), hi = mine.sup().data();
    // 1. without constraints the oracle's zonotope interval
    if (cz.A().size(-2) == 0) {
        const auto [inf, sup] =
            lean::Zonotope(Zonotope(cz.c(), cz.generators())).interval().gather();
        check("interval inf", mine.inf(), inf);
        check("interval sup", mine.sup(), sup);
        return;
    }
    // 2. with constraints the programs along the axes
    const HostConZonotope H = priv_host_con_zonotope(cz.compact());
    const lean::ConZonotopeData Z{H.n, H.m, H.c, aux_rows(H.G, H.m), aux_rows(H.A(), H.m), H.b()};
    std::vector<std::vector<double>> axes(std::size_t(H.n),
                                          std::vector<double>(std::size_t(H.n), 0.0));
    for (std::size_t i = 0; i < axes.size(); ++i) {
        axes[i][i] = 1.0;
    }
    const lean::ConZonotopePrograms theirs = lean::con_zonotope_programs(Z, axes, true);
    for (std::size_t i = 0; i < axes.size(); ++i) {
        check(theirs.directions[i].range.has_value(), true);
        if (theirs.directions[i].range) {
            aux_bound(lo[i], theirs.directions[i].range->first, false, "an interval bound");
            aux_bound(hi[i], theirs.directions[i].range->second, true, "an interval bound");
        }
    }
}

/// The support function `mine` against the certified one of the oracle's set cz along d.
void aux_support(const Tensor &mine, const ConZonotope &cz, const Tensor &d) {
    // 1. without constraints the oracle's zonotope
    if (cz.A().size(-2) == 0) {
        const lean::Zonotope Z = Zonotope(cz.c(), cz.generators());
        check(mine.item(), Z.support_function(d));
        return;
    }
    // 2. with constraints the program, -Inf where the set is proved empty
    const HostConZonotope H = priv_host_con_zonotope(cz);
    const lean::ConZonotopeData Z{H.n, H.m, H.c, aux_rows(H.G, H.m), aux_rows(H.A(), H.m), H.b()};
    const auto support =
        lean::con_zonotope_programs(Z, {d.data()}, true).directions.front().support;
    if (support) {
        aux_bound(mine.item(), support->first, true, "a support function");
    } else {
        check(mine.item(), -kInf);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // the programs checked on every pass, off the lean backend too
    const cora::LinProgCheckScope on("on");
    test::oracle::run("conZonotope.factorPrograms", [](Random &rnd) {
        // 1. random sets with constraints, without constraints
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t m : {2, 4, 6}) {
                aux_agree(rnd, rnd.con_zonotope(n, m, 1));
                aux_agree(rnd, rnd.con_zonotope(n, m, 2));
                aux_agree(rnd, ConZonotope(rnd.point(n), rnd.matrix(n, m).matrix_transpose()));
                aux_interval(rnd.con_zonotope(n, m, 1));
                aux_interval(ConZonotope(rnd.point(n), rnd.matrix(n, m).matrix_transpose()));
                // the support functions, of a bundle of one member and of three
                const Tensor d = rnd.direction(n);
                for (const ConZonotope &cz :
                     {rnd.con_zonotope(n, m, 2),
                      ConZonotope(rnd.point(n), rnd.matrix(n, m).matrix_transpose())}) {
                    aux_support(cz.support_function(d), cz, d);
                }
                for (const int64_t members : {1, 3}) {
                    const ZonoBundle B = rnd.zono_bundle(n, members, m);
                    aux_support(B.support_function(d), lean::ZonoBundle(B).con_zonotope().nominal(),
                                d);
                }
            }
        }
        // 2. empty: the constraint x_1 = 5 has no factor vector in the unit box
        const ConZonotope empty(rnd.point(2), rnd.matrix(2, 3).matrix_transpose(),
                                Tensor::from_data({1.0, 0.0, 0.0}, {1, 3}),
                                Tensor::from_data({5.0}, {1}));
        aux_agree(rnd, empty);
        aux_support(empty.support_function(test::vec({1.0, 2.0})), empty, test::vec({1.0, 2.0}));
        // 3. no factors, one constraint 0 = 5: the set is empty
        const ConZonotope none(rnd.point(2), Tensor::zeros({0, 2}), Tensor::zeros({1, 0}),
                               Tensor::from_data({5.0}, {1}));
        const HostConZonotope H = priv_host_con_zonotope(none);
        // (the checked programs of the oracle need a factor)
        test::check(!priv_range(H, {1.0, 0.0}).has_value(), "no factors, no solution: no range");
        // 4. the factor polytope keeps the constraint rows as given
        const Tensor A({{1.0, 0.0, 0.5}}), b({1.0 / 3.0});
        const ConZonotope kept(rnd.point(2), rnd.matrix(2, 3).matrix_transpose(), A, b);
        test::check(kept.A().data() == A.data() && kept.b().data() == b.data(),
                    "factor polytope: the rows");
    });
    return test::finish("lean con_zonotope programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
