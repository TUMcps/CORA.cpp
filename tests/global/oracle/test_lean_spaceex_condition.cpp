// test_lean_spaceex_condition - the conditions of relations against CORALean's
//
// priv_condition turns a relation into f ~ 0 (global.spaceexCondition:
// SpaceEx.conditionFloat_holds, the condition holds exactly where the relation does between the
// values of its two sides).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/spaceex2cora/phase1/step2/parseCondition.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "dynamics/spaceex/private/priv.h"
#include "global/oracle/expr_program.h"
#include "global/oracle/oracle_testing.h"
#include "spaceex_oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora::dynamics;
using cora::Json;
using test::spaceex::Program;
namespace oracle = test::oracle;
namespace spaceex = test::spaceex;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Each relation of the formula over the names as CORA.cpp's condition and the oracle's.
void aux_conditions(const std::string &formula, const std::vector<std::string> &names) {
    const Conjunction relations = spaceex::parse(formula, names);
    Program p;
    const Json wire = spaceex::relations(p, relations);
    Json request = spaceex::request("global.spaceexCondition", p);
    request.set("relations", wire);
    const Json reply = cora::lean::call(request);
    for (std::size_t i = 0; i < relations.size(); ++i) {
        const Condition mine = priv_condition(relations[i]);
        const Json &theirs = reply.at("conditions")[i];
        test::check(test::expr::tree(mine.f) == theirs.at("f").text &&
                        mine.equality == theirs.at("equality").boolean &&
                        mine.strict == theirs.at("strict").boolean,
                    formula + ": condition " + std::to_string(i));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.spaceexCondition", [](oracle::Random &rnd) {
        const std::string a = std::to_string(rnd.uniform(0.1, 3.0)),
                          b = std::to_string(rnd.uniform(0.1, 3.0));
        // every comparison, numbers on both sides, chains and the words
        aux_conditions("x <= " + a + " & x < y & " + b + " >= y * 2 & z > x - y & x == " + a +
                           " & true & false",
                       {"x", "y", "z"});
        aux_conditions("1 + 2 <= x & sin(x) - x^2 < " + a, {"x"});
    });
    return test::finish("lean spaceex condition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
