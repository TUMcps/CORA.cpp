// test_interval_display - the block, the JSON and the code of an interval

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@interval/display.m
// CORA: contSet/@interval/string.m
// CORA: contSet/@interval/jsonencode.m
// CORA: contSet/@interval/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cmath>
#include <limits>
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
    const Interval S(Tensor({-1.0, 0.1}), Tensor({1.0, INFINITY}));
    check(display(S.record(), kPlain) == "Interval (dimension 2):\n"
                                         "│ inf  [ -1.0    0.1 ]\n"
                                         "╰ sup  [  1.0    inf ]",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Interval\",\"summary\":\"dimension "
                        "2\",\"fields\":{\"inf\":[-1,0.1],\"sup\":[1,\"inf\"]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "Interval(inf=[-1.0, 0.1], sup=[1.0, float(\"inf\")])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "Interval I(Tensor({-1.0, 0.1}), Tensor({1.0, INFINITY}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "I = interval([-1; 0.1], [1; Inf]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Interval I(Tensor({-1.0, 0.1}), Tensor({1.0, INFINITY}));
        check(to_json(I) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// The empty interval is built by Interval::empty, MATLAB's interval.empty.
void the_empty_interval(const std::string &b) {
    const Interval E = Interval::empty(2);
    check(display(E.record(), kPlain) == "Interval (dimension 2, empty):\n╰ n  2",
          b + ": the block");
    check(print(E, Format::cpp) == "Interval I = Interval::empty(2);", b + ": C++");
    check(print(E, Format::matlab) == "I = interval.empty(2);", b + ": MATLAB");
    const Interval batch(Tensor::zeros({3, 2}), Tensor::ones({3, 2}));
    check(header(batch.record()) == "Interval (dimension 2, batch 3)", b + ": a batch");
    check(test::raises([&] { (void)print(batch, Format::matlab); }, Error::not_supported),
          b + ": a batch has no MATLAB form");
}

/// The bounds share one column format: the same width, the decimal points one above the other,
/// "inf" to the right.
void the_bounds_line_up(const std::string &b) {
    const Interval S(Tensor({-10.5, 0.25, 1.0}),
                     Tensor({3.0, std::numeric_limits<double>::infinity(), 1.125}));
    check(display(S.record(), kPlain) == "Interval (dimension 3):\n"
                                         "│ inf  [ -10.5       0.25      1.0   ]\n"
                                         "╰ sup  [   3.0         inf     1.125 ]",
          b + ": the bounds: " + display(S.record(), kPlain));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        the_empty_interval(b);
        the_bounds_line_up(b);
    });
    return test::finish("interval display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
