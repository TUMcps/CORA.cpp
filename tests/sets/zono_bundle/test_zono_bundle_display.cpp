// test_zono_bundle_display - the block, the JSON and the code of a zonotope bundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@zonoBundle/display.m
// CORA: contSet/@zonoBundle/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const ZonoBundle S({Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})),
                        Zonotope(Tensor({1.0, 0.0}), Tensor({{1.0, 1.0}}))});
    check(display(S.record(), kPlain) == "ZonoBundle (dimension 2, 2 zonotopes):\n"
                                         "│ zonotopes  Zonotope (dimension 2, 2 generators)\n"
                                         "╰            Zonotope (dimension 2, 1 generator)\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"ZonoBundle\",\"summary\":\"dimension 2, 2 "
                        "zonotopes\",\"fields\":{\"zonotopes\":[{\"kind\":\"object\",\"type\":"
                        "\"Zonotope\",\"summary\":\"dimension 2, 2 "
                        "generators\",\"fields\":{\"center\":[0,0],\"generators\":[[1,0],[0,1]]}},{"
                        "\"kind\":\"object\",\"type\":\"Zonotope\",\"summary\":\"dimension 2, 1 "
                        "generator\",\"fields\":{\"center\":[1,0],\"generators\":[[1,1]]}}]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "ZonoBundle(zonotopes=[Zonotope(center=[0.0, 0.0], generators=[[1.0, 0.0], [0.0, "
              "1.0]]), Zonotope(center=[1.0, 0.0], generators=[[1.0, 1.0]])])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) ==
              "ZonoBundle zb({Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})), "
              "Zonotope(Tensor({1.0, 0.0}), Tensor({{1.0, 1.0}}))});",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) ==
              "zb = zonoBundle({zonotope([0; 0], [1 0; 0 1]), zonotope([1; 0], [1; 1])});",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        ZonoBundle zb({Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})),
                       Zonotope(Tensor({1.0, 0.0}), Tensor({{1.0, 1.0}}))});
        check(to_json(zb) == to_json(S), b + ": the C++ code builds it again");
    }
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
    return test::finish("zono bundle display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
