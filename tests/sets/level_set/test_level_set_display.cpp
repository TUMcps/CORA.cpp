// test_level_set_display - the block and the JSON of a level set, which has no code

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@levelSet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/sets/level_set/level_set.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block and the JSON object; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const LevelSet S({Expr::var(0) * Expr::var(0) + Expr::var(1) * Expr::var(1) - 1.0, Expr::var(0),
                      Expr::var(1)},
                     2, {CompOp::le, CompOp::eq, CompOp::lt});
    check(display(S.record(), kPlain) == "LevelSet (dimension 2, 3 constraints):\n"
                                         "│ constraints  f1(x) <= 0\n"
                                         "│              f2(x) == 0\n"
                                         "╰              f3(x) < 0\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"LevelSet\",\"summary\":\"dimension 2, 3 "
              "constraints\",\"fields\":{\"constraints\":\"f1(x) <= 0\\nf2(x) == 0\\nf3(x) < 0\"}}",
          b + ": the JSON: " + to_json(S));
    check(test::raises([&] { (void)print(S, Format::python); }, Error::not_supported),
          b + ": no code builds it");
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_block_the_json_and_the_code(b); });
    return test::finish("level set display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
