// parse - JSON text read into a value
//
// A recursive descent over RFC 8259: a value by its first character, strings with every escape
// (\uXXXX as UTF-8, a surrogate pair as one code point), numbers checked against the grammar and
// kept as written, at most 512 levels of nesting. Whitespace is space, tab, line feed and carriage
// return. Malformed text raises Error::converter_issue with the offset; nothing is read in part.
//
// Syntax:
//           j = Json::parse(text);
//
// Inputs:
//           text - any string: the JSON text of one value
//
// Outputs:
//           j - the value
//
// See also: dump, json

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB reads JSON with jsondecode; the library needs its own for C++.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"

#include <cstddef>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The reader --------------------------------------------------------------------------------------

/// The deepest nesting that parse reads.
constexpr int kMaxDepth = 512;

/// The reader of one text.
struct Parser {
    const std::string &s;
    std::size_t i = 0;
    int depth = 0;

    [[noreturn]] void fail(const std::string &what) const {
        CORA_FAIL(Error::converter_issue,
                  "malformed JSON at offset " + std::to_string(i) + ": " + what);
    }

    /// Skips the whitespace of JSON.
    void skip() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
            ++i;
        }
    }

    /// Consumes `ch` after whitespace if it comes next.
    bool eat(char ch) {
        skip();
        if (i < s.size() && s[i] == ch) {
            ++i;
            return true;
        }
        return false;
    }


    // Strings -------------------------------------------------------------------------------------

    /// The four hexadecimal digits of a \u escape.
    unsigned hex4() {
        if (i + 4 > s.size()) {
            fail("a \\u escape needs four hexadecimal digits");
        }
        unsigned value = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                fail("a \\u escape needs four hexadecimal digits");
            }
        }
        return value;
    }

    /// A code point appended as UTF-8.
    static void utf8(unsigned cp, std::string &out) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xc0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xe0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        }
    }

    /// The code point of a \u escape, a surrogate pair read as one.
    unsigned code_point() {
        const unsigned high = hex4();
        if (high >= 0xdc00 && high <= 0xdfff) {
            fail("a low surrogate without a high one");
        }
        if (high < 0xd800 || high > 0xdbff) {
            return high;
        }
        // a high surrogate is followed by \u and a low one
        if (s.compare(i, 2, "\\u") != 0) {
            fail("a high surrogate without a low one");
        }
        i += 2;
        const unsigned low = hex4();
        if (low < 0xdc00 || low > 0xdfff) {
            fail("a high surrogate without a low one");
        }
        return 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
    }

    /// The rest of a string after its opening quote.
    std::string string() {
        std::string out;
        while (true) {
            if (i >= s.size()) {
                fail("unterminated string");
            }
            const char c = s[i++];
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                fail("a control character in a string must be escaped");
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            // an escape
            if (i >= s.size()) {
                fail("unterminated string");
            }
            const char e = s[i++];
            static const std::string from = "\"\\/bfnrt", to = "\"\\/\b\f\n\r\t";
            const std::size_t k = from.find(e);
            if (k != std::string::npos) {
                out += to[k];
            } else if (e == 'u') {
                utf8(code_point(), out);
            } else {
                --i;
                fail(std::string("unknown escape \\") + e);
            }
        }
    }

    /// Whether the character at `at` is a digit.
    bool digit(std::size_t at) const { return at < s.size() && s[at] >= '0' && s[at] <= '9'; }


    // Numbers -------------------------------------------------------------------------------------

    /// A number, checked against the grammar of JSON and kept as written.
    Json number() {
        const std::size_t start = i;
        if (i < s.size() && s[i] == '-') {
            ++i;
        }
        // the integer part: 0, or a digit 1-9 and more digits
        if (!digit(i)) {
            fail("unexpected character");
        }
        if (s[i] == '0') {
            ++i;
            if (digit(i)) {
                fail("a number has no leading zeros");
            }
        }
        while (digit(i)) {
            ++i;
        }
        // the fraction and the exponent
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (!digit(i)) {
                fail("a digit after the decimal point");
            }
            while (digit(i)) {
                ++i;
            }
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
                ++i;
            }
            if (!digit(i)) {
                fail("a digit in the exponent");
            }
            while (digit(i)) {
                ++i;
            }
        }
        Json n;
        n.kind = Json::Kind::number;
        n.text = s.substr(start, i - start);
        return n;
    }


    // Arrays and objects --------------------------------------------------------------------------

    /// The members of an array after its "[".
    Json array() {
        Json a = Json::array();
        if (eat(']')) {
            return a;
        }
        do {
            a.push(value());
        } while (eat(','));
        if (!eat(']')) {
            fail("expected ',' or ']'");
        }
        return a;
    }

    /// The members of an object after its "{".
    Json object() {
        Json o = Json::object();
        if (eat('}')) {
            return o;
        }
        do {
            if (!eat('"')) {
                fail("expected a member name");
            }
            std::string key = string();
            if (!eat(':')) {
                fail("expected ':'");
            }
            o.set(key, value());
        } while (eat(','));
        if (!eat('}')) {
            fail("expected ',' or '}'");
        }
        return o;
    }

    /// A value of any kind, found by its first character.
    Json value() {
        skip();
        if (i >= s.size()) {
            fail("unexpected end of input");
        }
        // the nested values: arrays and objects, at most kMaxDepth deep
        if (s[i] == '[' || s[i] == '{') {
            if (++depth > kMaxDepth) {
                fail("nested deeper than " + std::to_string(kMaxDepth) + " levels");
            }
            Json nested = s[i++] == '[' ? array() : object();
            --depth;
            return nested;
        }
        if (eat('"')) {
            return {string()};
        }
        // the literals, then the numbers
        if (s.compare(i, 4, "true") == 0 || s.compare(i, 4, "null") == 0) {
            const bool truth = s[i] == 't';
            i += 4;
            return truth ? Json(true) : Json();
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            return {false};
        }
        return number();
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

Json Json::parse(const std::string &text) {
    // 1. one value
    Parser p{text};
    Json j = p.value();
    // 2. nothing but whitespace after it
    p.skip();
    // 3. trailing text is refused
    if (p.i != text.size()) {
        p.fail("trailing text after the value");
    }
    // 4. result
    return j;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
