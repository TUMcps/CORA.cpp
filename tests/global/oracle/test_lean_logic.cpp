// test_lean_logic - the Kleene and four-valued logic and containsLoc against the CORALean oracle
//
// Every pair (and, or), value (not, fromKleene) and Boolean (fromBool) of the two logics, and
// containsLoc for no, one and several locations. No numbers are involved, so every backend and
// dtype gives the same answer.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/atomicProposition.m:containsLoc
// ORACLE: specification/fourValued.m:and
// ORACLE: specification/fourValued.m:fromBool
// ORACLE: specification/fourValued.m:fromKleene
// ORACLE: specification/fourValued.m:not
// ORACLE: specification/fourValued.m:or
// ORACLE: specification/kleene.m:and
// ORACLE: specification/kleene.m:fromBool
// ORACLE: specification/kleene.m:not
// ORACLE: specification/kleene.m:or

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/request.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using signal_oracle::code;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The truth value the oracle answers `op` with, on the operands.
int64_t aux_value(const char *op, const std::vector<lean::Operand> &operands) {
    return lean::ask(op, operands).get<int64_t>("value");
}

/// The binary operation `op` of the oracle against `mine` on every pair of values of V.
template <class V, class F>
void aux_pairs(const char *op, const F &mine) {
    oracle::run(op, [&](oracle::Random &) {
        for (const V a : sig_test::all_values<V>()) {
            for (const V b : sig_test::all_values<V>()) {
                oracle::check(code<V>(mine(a, b)),
                              aux_value(op, {{"a", code<V>(a)}, {"b", code<V>(b)}}));
            }
        }
    });
}

/// The map `op` of the oracle against `mine` on every value of In.
template <class In, class Out, class F>
void aux_map(const char *op, const F &mine) {
    oracle::run(op, [&](oracle::Random &) {
        for (const In a : sig_test::all_values<In>()) {
            oracle::check(code<Out>(mine(a)), aux_value(op, {{"a", code<In>(a)}}));
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the three-valued logic
    aux_pairs<Kleene>("kleene.and", [](Kleene a, Kleene b) { return and_(a, b); });
    aux_pairs<Kleene>("kleene.or", [](Kleene a, Kleene b) { return or_(a, b); });
    aux_map<Kleene, Kleene>("kleene.not", [](Kleene a) { return not_(a); });
    aux_map<bool, Kleene>("kleene.fromBool", [](bool b) { return kleene::from_bool(b); });
    // the four-valued logic
    aux_pairs<FourValued>("fourValued.and", [](FourValued a, FourValued b) { return and_(a, b); });
    aux_pairs<FourValued>("fourValued.or", [](FourValued a, FourValued b) { return or_(a, b); });
    aux_map<FourValued, FourValued>("fourValued.not", [](FourValued a) { return not_(a); });
    aux_map<bool, FourValued>("fourValued.fromBool",
                              [](bool b) { return four_valued::from_bool(b); });
    aux_map<Kleene, FourValued>("fourValued.fromKleene", [](Kleene k) { return from_kleene(k); });
    // the locations of an atomic proposition: none, one, several
    oracle::run("atomicProposition.containsLoc", [](oracle::Random &rnd) {
        const Interval S = rnd.box(1);
        for (const std::vector<int64_t> &locs :
             {std::vector<int64_t>{}, {0}, {2}, {1, 3}, {0, 1, 2, 3}}) {
            const AtomicProposition ap(sets::Set(S), std::nullopt, locs);
            for (int64_t loc = 0; loc < 5; ++loc) {
                oracle::check(ap.contains_loc(loc), lean::ask("atomicProposition.containsLoc",
                                                              {{"locs", locs}, {"loc", loc}})
                                                        .get<bool>("value"));
            }
        }
    });
    return test::finish("lean logic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
