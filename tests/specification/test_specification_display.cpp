// test_specification_display - the block, the JSON and the code of a specification

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: specification/@specification/printSpec.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Specification S =
        Specification::safe_set(Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
    check(display(S.record(), kPlain) == "Specification (safe set):\n"
                                         "│ S  Zonotope (dimension 2, 2 generators)\n"
                                         "│      center      [ 0.0   0.0 ]\n"
                                         "╰      generators  identity  (2 × 2)\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Specification\",\"summary\":\"safe "
                        "set\",\"fields\":{\"S\":{\"kind\":\"object\",\"type\":\"Zonotope\","
                        "\"summary\":\"dimension 2, 2 "
                        "generators\",\"fields\":{\"center\":[0,0],\"generators\":[[1,0],[0,1]]}},"
                        "\"formula\":null,\"time\":null,\"locations\":null}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "Specification.safe_set(Zonotope(center=[0.0, 0.0], "
                                      "generators=[[1.0, 0.0], [0.0, 1.0]]))",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) ==
              "Specification spec = Specification::safe_set(Zonotope(Tensor({0.0, 0.0}), "
              "Tensor({{1.0, 0.0}, {0.0, 1.0}})));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(test::raises([&] { (void)print(S, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Specification spec =
            Specification::safe_set(Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
        check(to_json(spec) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A timed specification shows its window and locations and has no code; so has a logic one.
void timed_and_logic(const std::string &b) {
    const Specification timed =
        Specification::unsafe_set(Interval(Tensor({2.0, 2.0}), Tensor({3.0, 3.0})))
            .with_time(0.5, 1.0)
            .with_locations({0, 2});
    const std::string text = display(timed.record(), kPlain);
    check(text.starts_with("Specification (unsafe set):\n"), b + ": the header: " + text);
    check(text.find("time       [ 0.5   1.0 ]") != std::string::npos &&
              text.find("locations  [ 0   2 ]") != std::string::npos,
          b + ": the window and the locations: " + text);
    check(test::raises([&] { (void)print(timed, Format::python); }, Error::not_supported),
          b + ": no code of a timed one");
    const auto x = StlExpr::variables("x", 2);
    const Specification logic = Specification::logic((x[0] < 5.0).finally(StlInterval(0, 2)));
    check(display(logic.record(), kPlain).find("formula") != std::string::npos,
          b + ": the formula: " + display(logic.record(), kPlain));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        timed_and_logic(b);
    });
    return test::finish("specification display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
