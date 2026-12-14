// test_json - the JSON value: parse, dump, round trips, the values built in code, malformed text

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB reads JSON with jsondecode.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether parse refuses the text with Error::converter_issue.
bool aux_refused(const std::string &text) {
    return test::raises([&] { Json::parse(text); }, Error::converter_issue);
}

/// Every kind of value, read and written back unchanged.
void every_kind_round_trips() {
    const std::string text =
        "{\"null\":null,\"yes\":true,\"no\":false,\"int\":-12,\"real\":1.5e-3,"
        "\"text\":\"a\\\"b\\\\c\",\"list\":[1,[2,{}],[]],\"nested\":{\"k\":{\"l\":[null]}}}";
    const Json j = Json::parse(text);
    check(j.dump() == text, "compact text reads and writes back unchanged");
    check(Json::parse(j.dump(2)) == j, "the indented text reads back as the same value");
    check(j["int"].integer() == -12 && j["real"].number() == 1.5e-3, "the numbers");
    check(j["real"].text == "1.5e-3", "a number keeps the text it was read from");
    check(j["text"].text == "a\"b\\c" && j["yes"].boolean && !j["no"].boolean, "strings, booleans");
    check(j["null"].is_null() && j["list"].size() == 3 && j["list"][1][1].size() == 0, "arrays");
    check(j.find("missing") == nullptr && j.size() == 8, "a missing member");
    check(j.members.front().first == "null" && j.members.back().first == "nested",
          "the members keep their order");
}

/// Escapes: every one of JSON's, \u as UTF-8, a surrogate pair as one code point.
void escapes() {
    const Json j = Json::parse("\"\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0041\\u00e9\\u20ac\\ud83d\\ude00\"");
    check(j.text == "\"\\/\b\f\n\r\tA\u00e9\u20ac\U0001F600", "the escapes read");
    // written: the control characters escaped, the rest of UTF-8 as it is
    check(Json(std::string("a\nb\t\x01\u00e9")).dump() == "\"a\\nb\\t\\u0001\u00e9\"",
          "the escapes written");
    check(Json::parse(Json(j.text).dump()) == j, "a string with every escape round-trips");
}

/// Values built in code: numbers in their shortest form, objects whose members are set again.
void built_in_code() {
    Json o = Json::object();
    o.set("a", 1).set("b", 0.1).set("c", "x").set("d", nullptr).set("e", false);
    o.set("a", Json::array().push(std::int64_t{7}).push(std::size_t{8}));
    check(o.dump() == "{\"a\":[7,8],\"b\":0.1,\"c\":\"x\",\"d\":null,\"e\":false}",
          "set replaces a member in place");
    check(o.dump(2) == "{\n  \"a\": [\n    7,\n    8\n  ],\n  \"b\": 0.1,\n  \"c\": \"x\",\n"
                       "  \"d\": null,\n  \"e\": false\n}",
          "the indented text");
    check(Json(1.0 / 3.0).number() == 1.0 / 3.0 && Json(1e300).dump() == "1e+300",
          "a double reads back the same");
    check(Json::object().dump(2) == "{}" && Json::array().dump(2) == "[]", "empty containers");
    check(Json::parse("1.0") == Json(1) && !(Json(1) == Json("1")), "equality by value and kind");
    check(test::raises([] { (void)Json(std::nan("")); }, Error::wrong_value),
          "NaN has no JSON number");
    check(test::raises([] { (void)Json::object()["k"]; }, Error::wrong_value), "a missing key");
    check(test::raises([] { (void)Json::array()[0]; }, Error::wrong_value), "out of range");
    check(test::raises([] { (void)Json("x").number(); }, Error::wrong_value), "no number");
}

/// Malformed text is refused with the offset, never read in part.
void malformed_text() {
    const std::vector<std::string> bad = {
        "",    "{",     "[1,]",    "{\"a\":1,}", "{\"a\" 1}",   "{a:1}",       "[1 2]",
        "01",  "1.",    ".5",      "1e",         "-",           "+1",          "tru",
        "nul", "\"abc", "\"\\x\"", "\"\\u12\"",  "\"\\ud800\"", "\"\\udc00\"", "\"a\nb\"",
        "1 2", "[1]]",  "{}x",     "NaN",        "'a'",         "[\"a\":1]"};
    for (const std::string &text : bad) {
        check(aux_refused(text), "refused: " + text);
    }
    check(test::raises([] { Json::parse("[1,"); }, Error::converter_issue, "offset 3"),
          "the message names the offset");
    // nesting: 512 levels read, deeper refused
    check(Json::parse(std::string(512, '[') + std::string(512, ']')).size() == 1, "512 levels");
    check(aux_refused(std::string(513, '[') + std::string(513, ']')), "513 levels");
    check(Json::parse(" \t\r\n[ 1 , {\"a\" : [ ] } ]\n ").dump() == "[1,{\"a\":[]}]",
          "whitespace around every token");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    every_kind_round_trips();
    escapes();
    built_in_code();
    malformed_text();
    return test::finish("json");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
