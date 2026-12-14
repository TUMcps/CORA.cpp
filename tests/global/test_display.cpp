// test_display - the block, the JSON and the code of an object, from the list of its fields

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff, Tobias Ladner
// CORA: contSet/@contSet/printSet.m
// CORA: contDynamics/@contDynamics/printSystem.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// No colour, ASCII borders.
const terminal::Style kAscii{0, false, false};

/// The record of the zonotope of the issue: center (2), three generators as rows.
Record aux_zonotope() {
    return Record{.type = "Zonotope",
                  .summary = "dimension 2, 3 generators",
                  .fields = {{"center", Tensor({1.0, 0.0})},
                             {"generators", Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}),
                              RecordField::transposed}},
                  .matlab = "zonotope",
                  .variable = "Z"};
}

/// A matrix (rows, cols) of the values 0, 1, 2, ... row by row.
Tensor aux_counting(int64_t rows, int64_t cols) {
    std::vector<double> v(std::size_t(rows * cols));
    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = double(k);
    }
    return Tensor::from_data(v, {rows, cols});
}

/// An object with a record, as the classes of the library are.
struct Point {
    double x = 0.25;
    Record record() const {
        return Record{.type = "Point", .summary = "", .fields = {{"x", x}}, .matlab = "point"};
    }
};

/// The block of the issue, exactly: the header, the pipe, the corner, the aligned matrices.
void the_block_is_the_issues(const std::string &b) {
    const std::string expected = "Zonotope (dimension 2, 3 generators):\n"
                                 "│ center      [ 1.0   0.0 ]\n"
                                 "│ generators  [ 1.0   0.0 ]\n"
                                 "│             [ 0.5   1.0 ]\n"
                                 "╰             [ 0.0   0.2 ]";
    check(display(aux_zonotope(), kPlain) == expected, b + ": the block of the issue");
    check(header(aux_zonotope()) == "Zonotope (dimension 2, 3 generators)", b + ": the header");
    const std::string ascii = display(aux_zonotope(), kAscii);
    check(ascii.find("| center") != std::string::npos && ascii.find("` ") != std::string::npos,
          b + ": ASCII borders");
    // a record without a shown field is its header alone
    const Record bare{.type = "Thing", .summary = ""};
    check(display(bare, kPlain) == "Thing", b + ": no fields, the header alone");
    // colours: the class blue and bold, the names dimmed
    const std::string coloured = display(aux_zonotope(), terminal::Style{16777216, true, false});
    check(coloured.find("\x1b[1m\x1b[38;2;") == 0, b + ": the class bold and blue");
    check(coloured.find("\x1b[38;2;107;114;128mcenter") != std::string::npos,
          b + ": the names dimmed");
}

/// A value of more than 10 rows or columns shows the first and last 3 with its shape.
void a_large_value_is_cut(const std::string &b) {
    const Record r{.type = "M", .summary = "", .fields = {{"M", aux_counting(200, 50)}}};
    const std::string text = display(r, kPlain);
    check(text.find("(200 × 50)") != std::string::npos, b + ": the shape");
    check(text.find("…") != std::string::npos && text.find("⋮") != std::string::npos,
          b + ": the cut row and column");
    check(text.find("9999.0") != std::string::npos && text.find("49.0") != std::string::npos,
          b + ": the last entries are shown");
    check(text.find("[    0.0      1.0      2.0        …     47.0") != std::string::npos,
          b + ": the first and last columns: " + text.substr(0, 80));
    // 7 lines: 3, the cut, 3
    std::size_t lines = 0;
    for (const char ch : text) {
        lines += ch == '\n' ? 1 : 0;
    }
    check(lines == 7, b + ": 3 rows, the cut, 3 rows under the header");
    // a vector of 11 entries: cut in its columns, ASCII
    const Record v{
        .type = "V", .summary = "", .fields = {{"v", aux_counting(1, 11).reshape({11})}}};
    check(display(v, kAscii).find("...") != std::string::npos &&
              display(v, kAscii).find("(11)") != std::string::npos,
          b + ": a long vector in ASCII");
    // a matrix of 10 rows is shown whole
    const Record ten{.type = "M", .summary = "", .fields = {{"M", aux_counting(10, 2)}}};
    check(display(ten, kPlain).find("⋮") == std::string::npos, b + ": 10 rows are shown whole");
}

/// Every kind of value in its form: none hidden, truth values, numbers, texts, tensors, objects.
void the_values_have_their_forms(const std::string &b) {
    // an object with a field of every kind
    auto nested = std::make_shared<const Record>(aux_zonotope());
    std::vector<Record> many(12, Record{.type = "Zonotope", .summary = "dimension 2"});
    const Record r{.type = "All",
                   .summary = "every kind",
                   .fields = {{"none", RecordValue()},
                              {"flag", true},
                              {"off", false},
                              {"count", std::int64_t{3}},
                              {"x", 2.0},
                              {"time", 72.0, RecordField::duration},
                              {"text", std::string("a\nb")},
                              // the tensors
                              {"zeros", Tensor::zeros({3, 3})},
                              {"eye", Tensor::eye(2)},
                              {"empty", Tensor::zeros({0, 2})},
                              {"cube", Tensor::zeros({2, 2, 2})},
                              {"scalar", Tensor::from_data({0.5}, {})},
                              {"ints", Tensor({1.0, 2.0}), RecordField::integer},
                              {"int", Tensor::from_data({4.0}, {}), RecordField::integer},
                              {"big", 1.0 / 3.0},
                              {"secret", 1.0, RecordField::hidden},
                              // the objects
                              {"set", nested},
                              {"sets", many},
                              {"no sets", std::vector<Record>{}}}};
    // each field in its form
    const std::string text = display(r, kPlain);
    check(text.find("none") == std::string::npos, b + ": a field without a value is not shown");
    check(text.find("flag     true") != std::string::npos &&
              text.find("off      false") != std::string::npos,
          b + ": truth values");
    check(text.find("count    3\n") != std::string::npos, b + ": an integer");
    check(text.find("x        2.0\n") != std::string::npos, b + ": a whole number with .0");
    check(text.find("time     1 min 12 s") != std::string::npos, b + ": a duration");
    check(text.find("text     a\n│          b\n") != std::string::npos, b + ": two lines of text");
    // the tensors
    check(text.find("zeros    zeros  (3 × 3)") != std::string::npos, b + ": a matrix of zeros");
    check(text.find("eye      identity  (2 × 2)") != std::string::npos, b + ": the identity");
    check(text.find("empty    []  (0 × 2)") != std::string::npos, b + ": an empty tensor");
    check(text.find("cube     […]  (2 × 2 × 2)") != std::string::npos, b + ": three dimensions");
    check(text.find("scalar   0.5\n") != std::string::npos, b + ": a number tensor");
    check(text.find("ints     [ 1   2 ]") != std::string::npos, b + ": integers without .0");
    check(text.find("int      4\n") != std::string::npos, b + ": an integer number tensor");
    check(text.find("big      0.33333") != std::string::npos, b + ": 5 significant digits");
    check(text.find("secret") == std::string::npos, b + ": a hidden field is not shown");
    check(text.find("set      Zonotope (dimension 2, 3 generators)\n│            center") !=
              std::string::npos,
          b + ": an object inside, its fields indented");
    check(text.find("sets     Zonotope (dimension 2)\n") != std::string::npos &&
              text.find("│          ⋮\n") != std::string::npos,
          b + ": a list of objects, cut");
    check(text.find("no sets  []") != std::string::npos, b + ": an empty list");
}

/// A list of objects whose fields are numbers and texts is a table, cut like a matrix.
void a_list_of_rows_is_a_table(const std::string &b) {
    std::vector<Record> rows;
    for (int64_t k = 1; k <= 24; ++k) {
        rows.push_back(Record{.type = "Row",
                              .fields = {{"k", k},
                                         {"kind", std::string(k % 2 == 0 ? "even" : "odd")},
                                         {"time", 0.5 * double(k), RecordField::duration},
                                         {"x", 0.25},
                                         {"none", RecordValue()},
                                         {"secret", Tensor::eye(2), RecordField::hidden}}});
    }
    // the table of the 24 rows: the headings, the first and the last 10 rows
    const Record r{.type = "T", .fields = {{"rows", rows}}};
    const std::string text = display(r, kPlain);
    check(text.find("│ rows   k    kind    time     x\n") != std::string::npos,
          b + ": the headings: " + text);
    check(text.find("│        1    odd    500 ms   0.25\n") != std::string::npos,
          b + ": the first row");
    check(text.find("│        10   even   5.0 s    0.25\n"
                    "│        ⋮ 4 more rows (max_rows)\n"
                    "│        15   odd    7.5 s    0.25\n") != std::string::npos &&
              text.find("╰        24   even   12 s     0.25") != std::string::npos,
          b + ": the first and last 10 rows, the count of the others between: " + text);
    // every row with max_rows none; the first and last one with 2
    check(display(r, kPlain, {std::nullopt, 0}).find("more rows") == std::string::npos,
          b + ": every row");
    check(display(r, kPlain, {2, 0}).find("⋮ 22 more rows (max_rows)") != std::string::npos,
          b + ": two rows");
    // a list whose objects differ, or hold more than numbers and texts, is no table
    std::vector<Record> mixed = {rows[0], Record{.type = "Row", .fields = {{"j", 1.0}}}};
    const Record m{.type = "T", .fields = {{"rows", mixed}}};
    check(display(m, kPlain).find("│ rows  Row\n") != std::string::npos, b + ": other fields");
    // a tensor or a text of two lines in a row: no table either
    std::vector<Record> deep = {Record{.type = "Row", .fields = {{"v", Tensor::eye(2)}}}};
    check(display(Record{.type = "T", .fields = {{"rows", deep}}}, kPlain).find("Row") !=
              std::string::npos,
          b + ": a tensor in a row");
    std::vector<Record> lines = {Record{.type = "Row", .fields = {{"s", std::string("a\nb")}}}};
    check(display(Record{.type = "T", .fields = {{"rows", lines}}}, kPlain).find("Row") !=
              std::string::npos,
          b + ": a text of two lines in a row");
}

/// A shape is muted in parentheses; a field beside another shows its rows beside that one's; a
/// right-hand side is cut when long, of many the first and last 3; named axes show the first and
/// the last run.
void the_shapes_columns_equations_and_runs(const std::string &b) {
    const terminal::Style colour{16777216, true, false};
    // the shape after a large value, and every shape, through the one helper
    const Record big{.type = "M", .fields = {{"M", aux_counting(200, 50)}}};
    const std::string muted = shown_shape("200 × 50", colour);
    check(muted.starts_with("\x1b[") && muted.find("(200 × 50)") != std::string::npos &&
              display(big, colour).find(muted) != std::string::npos,
          b + ": the shape muted");
    check(shown_shape("16 → 8", kAscii) == "(16 -> 8)" && shown_shape("3×4", kPlain) == "(3×4)",
          b + ": a shape without Unicode");
    // b beside A, as a column
    const Record P{.type = "Polytope",
                   .fields = {{"A", Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, -1.0}})},
                              {"b", Tensor({1.0, 2.0, 0.5}), RecordField::beside}}};
    check(display(P, kPlain) == "Polytope:\n"
                                "│ A  [  1.0    0.0 ]   b  [ 1.0 ]\n"
                                "│    [  0.0    1.0 ]      [ 2.0 ]\n"
                                "╰    [ -1.0   -1.0 ]      [ 0.5 ]",
          b + ": b beside A: " + display(P, kPlain));
    // right-hand sides: a long one cut, of 12 the first and last 3
    std::vector<RecordField> equations;
    for (int k = 1; k <= 12; ++k) {
        equations.push_back({"x" + std::to_string(k) + "'", std::string(k == 1 ? 100 : 2, 'a'),
                             RecordField::derived | RecordField::equation});
    }
    const std::string rhs = display(Record{.type = "F", .fields = equations}, kPlain);
    check(rhs.find("│ x1'   " + std::string(71, 'a') + "…\n") != std::string::npos &&
              rhs.find("│       ⋮\n") != std::string::npos &&
              rhs.find("x4'") == std::string::npos && rhs.find("╰ x12'  aa") != std::string::npos,
          b + ": the right-hand sides: " + rhs);
    // runs × time points × states: the first and the last run, the shape with the names
    RecordField x{"x", aux_counting(15, 2).reshape({5, 1, 3, 2})};
    x.axes = {"run", "realization", "time point", "state"};
    const std::string runs = display(Record{.type = "T", .fields = {x}}, kPlain);
    check(runs == "T:\n"
                  "│ x  run 1  [  0.0    1.0 ]  (5 runs × 3 time points × 2 states)\n"
                  "│           [  2.0    3.0 ]\n"
                  "│           [  4.0    5.0 ]\n"
                  "│    ⋮\n"
                  "│    run 5  [ 24.0   25.0 ]\n"
                  "│           [ 26.0   27.0 ]\n"
                  "╰           [ 28.0   29.0 ]",
          b + ": the runs: " + runs);
    // the options of every block
    const DisplayOptions before = display_options();
    set_display_options({5, 80});
    check(display_options().max_rows == 5 && display_options().width == 80, b + ": set");
    set_display_options(before);
}

/// The JSON object holds every value whole, numbers shortest, non-finite numbers as texts.
void the_json_is_the_data(const std::string &b) {
    const std::string json = to_json(aux_zonotope());
    check(json == "{\"kind\":\"object\",\"type\":\"Zonotope\",\"summary\":\"dimension 2, 3 "
                  "generators\",\"fields\":{\"center\":[1,0],\"generators\":[[1,0],[0.5,1],[0,"
                  "0.2]]}}",
          b + ": the zonotope: " + json);
    // every kind of value: none is null, a number that is not finite a text
    const double inf = std::numeric_limits<double>::infinity();
    const Record r{
        .type = "R",
        .summary = "",
        .fields = {{"none", RecordValue()},
                   {"flag", true},
                   {"n", std::int64_t{2}},
                   {"x", -inf},
                   {"y", std::nan("")},
                   {"t", std::string("q\"")},
                   // a tensor, an object, a list of objects
                   {"bounds", Tensor({0.1, inf})},
                   {"set", std::make_shared<const Record>(Record{.type = "S"})},
                   {"sets", std::vector<Record>{Record{.type = "S"}, Record{.type = "T"}}}}};
    check(
        to_json(r) ==
            "{\"kind\":\"object\",\"type\":\"R\",\"summary\":\"\",\"fields\":{\"none\":null,"
            "\"flag\":true,\"n\":2,\"x\":\"-inf\",\"y\":\"nan\",\"t\":\"q\\\"\",\"bounds\":[0.1,"
            "\"inf\"],\"set\":{\"kind\":\"object\",\"type\":\"S\",\"summary\":\"\",\"fields\":{}},"
            "\"sets\":[{\"kind\":\"object\",\"type\":\"S\",\"summary\":\"\",\"fields\":{}},{"
            "\"kind\":\"object\",\"type\":\"T\",\"summary\":\"\",\"fields\":{}}]}}",
        b + ": every kind of value: " + to_json(r));
}

/// The shortest text of a number reads back as the same double.
void the_shortest_number_reads_back(const std::string &b) {
    check(shortest(0.1) == "0.1" && shortest(1e-5) == "1e-05" && shortest(-0.0) == "-0",
          b + ": short forms");
    check(shortest(std::numeric_limits<double>::infinity()) == "inf", b + ": inf");
    // random doubles of every magnitude read back bit for bit
    Rng rng(7);
    bool same = true;
    for (int k = 0; k < 2000; ++k) {
        const double x =
            rng.uniform(-1.0, 1.0) * std::pow(10.0, std::round(rng.uniform(-300, 300)));
        const double y = std::strtod(shortest(x).c_str(), nullptr);
        same = same && std::bit_cast<uint64_t>(x) == std::bit_cast<uint64_t>(y);
    }
    check(same, b + ": 2000 random doubles read back");
}

/// The three code forms of the zonotope of the issue.
void the_code_of_the_issue(const std::string &b) {
    check(print(aux_zonotope(), Format::python) ==
              "Zonotope(center=[1.0, 0.0], generators=[[1.0, 0.0], [0.5, 1.0], [0.0, 0.2]])",
          b + ": Python");
    check(print(aux_zonotope(), Format::cpp) ==
              "Zonotope Z(Tensor({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));",
          b + ": C++");
    check(print(aux_zonotope(), Format::matlab) == "Z = zonotope([1; 0], [1 0.5 0; 0 1 0.2]);",
          b + ": MATLAB");
    check(print(aux_zonotope()) == print(aux_zonotope(), Format::cpp), b + ": C++ by default");
}

/// The code of every kind of value in the three languages.
void the_code_has_every_kind_of_value(const std::string &b) {
    // an object with a field of every kind, in its own MATLAB order
    const double inf = std::numeric_limits<double>::infinity();
    const Record inner{.type = "Zonotope",
                       .summary = "",
                       .fields = {{"center", Tensor({0.5})}},
                       .factory = "matrix",
                       .matlab = "matZonotope"};
    const Record r{.type = "Thing",
                   .summary = "",
                   .fields = {{"V", Tensor({{1.0, 2.0}}), RecordField::positional},
                              {"gap", RecordValue()},
                              {"flag", true},
                              {"n", std::int64_t{2}},
                              {"x", -inf},
                              {"y", std::nan("")},
                              {"name", std::string("it's \"q\"")},
                              // tensors, objects, a derived field, none at the end
                              {"E", Tensor({{1.0, 0.0}, {2.0, 1.0}}),
                               RecordField::integer | RecordField::python_transposed |
                                   RecordField::transposed},
                              {"none", Tensor::zeros({0, 2})},
                              {"set", std::make_shared<const Record>(inner)},
                              {"sets", std::vector<Record>{inner}},
                              {"shown", 1.0, RecordField::derived},
                              {"end", RecordValue()}},
                   .matlab = "thing",
                   .matlab_order = {"n", "absent", "x"},
                   .variable = "t"};
    // Python by keyword, C++ in order, MATLAB in its own order
    check(print(r, Format::python) ==
              "Thing([[1.0, 2.0]], flag=True, n=2, x=-float(\"inf\"), y=float(\"nan\"), "
              "name=\"it's \\\"q\\\"\", E=[[1, 2], [0, 1]], none=np.zeros((0, 2)), "
              "set=Zonotope.matrix(center=[0.5]), sets=[Zonotope.matrix(center=[0.5])])",
          b + ": Python: " + print(r, Format::python));
    // C++: every argument in order, std::nullopt for a gap
    check(print(r, Format::cpp) ==
              "Thing t(Tensor({{1.0, 2.0}}), std::nullopt, true, 2, -INFINITY, NAN, "
              "\"it's \\\"q\\\"\", {{1, 0}, {2, 1}}, Tensor::zeros({0, 2}), "
              "Zonotope::matrix(Tensor({0.5})), {Zonotope::matrix(Tensor({0.5}))});",
          b + ": C++: " + print(r, Format::cpp));
    check(print(r, Format::matlab) == "t = thing(2, [], -Inf);",
          b + ": MATLAB in its own order: " + print(r, Format::matlab));
    // MATLAB: text, the transposed exponents, nothing, numbers and a named constructor
    const Record m{
        .type = "M",
        .summary = "",
        .fields = {{"name", std::string("it's")},
                   {"E", Tensor({{1.0, 0.0}, {2.0, 1.0}}), RecordField::transposed},
                   {"none", Tensor::zeros({0, 2}), RecordField::transposed},
                   {"x", Tensor::from_data({0.5}, {})},
                   {"flag", false},
                   {"y", std::nan("")},
                   {"set", std::make_shared<const Record>(Record{.type = "S", .matlab = "s"})},
                   {"sets", std::vector<Record>{Record{.type = "S", .matlab = "s"}}}},
        .matlab = "m"};
    check(print(m, Format::matlab) ==
              "obj = m('it''s', [1 2; 0 1], zeros(2,0), 0.5, false, NaN, s(), {s()});",
          b + ": MATLAB values: " + print(m, Format::matlab));
    // C++: a number and three dimensions with from_data, a named constructor assigned
    const Record c{.type = "C",
                   .summary = "",
                   .fields = {{"x", Tensor::from_data({0.5}, {})},
                              {"cube", Tensor::from_data({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2})}},
                   .factory = "make"};
    check(print(c, Format::cpp) == "C obj = C::make(Tensor::from_data({0.5}, {}), "
                                   "Tensor::from_data({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, "
                                   "{2, 2, 2}));",
          b + ": C++ tensors: " + print(c, Format::cpp));
    check(print(Record{.type = "E", .summary = ""}, Format::cpp) == "E obj;", b + ": no arguments");
    check(print(Record{.type = "E", .summary = "", .fields = {{"v", Tensor::zeros({0})}}},
                Format::python) == "E(v=np.zeros((0,)))",
          b + ": an empty vector in Python");
}

/// Code is refused for an object that holds functions, and for an unknown language.
void the_code_is_refused_where_it_cannot_build(const std::string &b) {
    Record r = aux_zonotope();
    r.printable = false;
    check(test::raises([&] { (void)print(r, Format::python); }, Error::not_supported),
          b + ": not printable");
    Record no_matlab = aux_zonotope();
    no_matlab.matlab = "";
    check(test::raises([&] { (void)print(no_matlab, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB constructor");
    const Record cube{
        .type = "C", .summary = "", .fields = {{"cube", Tensor::zeros({2, 2, 2})}}, .matlab = "c"};
    check(test::raises([&] { (void)print(cube, Format::matlab); }, Error::not_supported),
          b + ": three dimensions in MATLAB");
    check(code_format("python") == Format::python && code_format("cpp") == Format::cpp &&
              code_format("matlab") == Format::matlab,
          b + ": the formats by name");
    check(test::raises([] { (void)code_format("java"); }, Error::wrong_value), b + ": java");
}

/// operator<<, the JSON output switch, HTML and the helpers of the summaries.
void the_stream_and_the_helpers(const std::string &b) {
    std::ostringstream out;
    write_display(out, aux_zonotope());
    check(out.str() == display(aux_zonotope(), kPlain), b + ": a stream prints plain");
    set_output(OutputFormat::json);
    std::ostringstream json;
    write_display(json, aux_zonotope());
    check(json.str() == to_json(aux_zonotope()), b + ": JSON with OutputFormat::json");
    check(display(Point{}) == to_json(Point{}.record()), b + ": display of an object, JSON");
    set_output(OutputFormat::text);
    check(display(Point{}).starts_with("Point:\n"), b + ": display of an object");
    check(to_json(Point{}) == to_json(Point{}.record()), b + ": to_json of an object");
    check(print(Point{}, Format::matlab) == "obj = point(0.25);", b + ": print of an object");
    // the HTML: the class in its colour, the borders grey, the text escaped
    Record r = aux_zonotope();
    r.fields.push_back({"tag", std::string("<a&b>")});
    const std::string html = display_html(r);
    check(html.starts_with("<pre><span style=\"color:#") &&
              html.find(";font-weight:bold\">Zonotope</span><span style=\"font-weight:bold\"> "
                        "(dimension 2, 3 generators):</span>\n") != std::string::npos,
          b + ": the header in HTML: " + html.substr(0, 120));
    check(html.find("│</span> center") != std::string::npos, b + ": a grey border");
    check(html.find("&lt;a&amp;b&gt;") != std::string::npos && html.ends_with("</pre>"),
          b + ": escaped, closed");
    // the helpers of the records
    check(counted(1, "generator") == "1 generator" && counted(3, "generator") == "3 generators",
          b + ": counted");
    check(batch_text({4, 2}, 1).starts_with(", batch 4") && batch_text({2}, 1).empty(),
          b + ": the batch");
    check(dims_text({2, 3}).size() >= 5, b + ": a shape");
    check(integer_rows({{1, 2}, {3, 4}}, 2).data() == std::vector<double>{1, 2, 3, 4} &&
              integer_list({5, 6}).data() == std::vector<double>{5, 6},
          b + ": integers as tensors");
    check(std::get<Tensor>(optional_field(std::optional<Tensor>(Tensor({1.0})))).numel() == 1 &&
              std::holds_alternative<std::monostate>(optional_field(std::optional<Tensor>())),
          b + ": an optional field");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string &b : test::backends()) {
        BackendScope scope(b);
        the_block_is_the_issues(b);
        a_large_value_is_cut(b);
        the_values_have_their_forms(b);
        a_list_of_rows_is_a_table(b);
        the_shapes_columns_equations_and_runs(b);
        the_json_is_the_data(b);
        the_code_of_the_issue(b);
        the_code_has_every_kind_of_value(b);
        the_code_is_refused_where_it_cannot_build(b);
        the_stream_and_the_helpers(b);
    }
    the_shortest_number_reads_back("host");
    return test::finish("display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
