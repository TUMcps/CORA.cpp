// test_ellipsoid_display - the block, the JSON and the code of an ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Tobias Ladner
// CORA: contSet/@ellipsoid/display.m
// CORA: contSet/@ellipsoid/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Ellipsoid S(Tensor({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}), 1e-6);
    check(display(S.record(), kPlain) == "Ellipsoid (dimension 2):\n"
                                         "│ q    [ 1.0   0.0 ]\n"
                                         "│ Q    [ 2.0   0.0 ]\n"
                                         "│      [ 0.0   1.0 ]\n"
                                         "╰ tol  1e-06\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Ellipsoid\",\"summary\":\"dimension "
                        "2\",\"fields\":{\"q\":[1,0],\"Q\":[[2,0],[0,1]],\"tol\":1e-06}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "Ellipsoid(q=[1.0, 0.0], Q=[[2.0, 0.0], [0.0, 1.0]], tol=1e-06)",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) ==
              "Ellipsoid E(Tensor({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}), 1e-06);",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "E = ellipsoid([2 0; 0 1], [1; 0], 1e-06);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Ellipsoid E(Tensor({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}), 1e-06);
        check(to_json(E) == to_json(S), b + ": the C++ code builds it again");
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
    return test::finish("ellipsoid display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
