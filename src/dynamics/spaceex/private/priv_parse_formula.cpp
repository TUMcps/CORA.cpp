// priv_parse_formula - the relations and the terms of a SpaceEx formula
//
//           formula  = clause { "|" clause },   clause = [relation] { "&" [relation] }
//           relation = side { ("<" "<=" ">" ">=" "=" "==" ":=") side } | "true" | "false"
//                    | "loc(" component ")" ("=" "==") location | "(" formula ")"
//
// "&&" and "||" stand for "&" and "|", a chain a <= x <= b for its two relations. A side is a term
// of numbers, names, + - * / ^, parentheses and functions; ^ binds from the left, as in MATLAB. A
// name may carry a prime (the derivative, or the value after a jump) if it stands alone.
//
// Errors are raised by priv_fail (CORA_FAIL with the file and the line in front of the message):
// Error::converter_issue for a text that is no formula, Error::not_supported for a function or a
// power that Expr does not have.
//
// Syntax:
//           clauses = priv_parse_formula(text, lookup);
//           value = priv_parse_expression(text, lookup);
//
// Inputs:
//           text - the formula and its place in the file
//           lookup - the value of a name
//
// Outputs:
//           clauses - the alternatives, each a list of relations that hold together
//           value - the value of the term
//
// See also: priv_affine, priv_instantiate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: converter/spaceex2cora/phase1/step2/parseCondition.m
// CORA: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
// CORA: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
// CORA: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "dynamics/spaceex/private/priv.h"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Limits and functions ----------------------------------------------------------------------------

/// How deep parentheses may be nested.
constexpr int kMaxDepth = 200;

/// The most alternatives a formula may have once its parentheses are multiplied out.
constexpr std::size_t kMaxClauses = 1000;

/// A function of one term.
struct Function {
    const char *name;
    Expr (*apply)(const Expr &);
};

/// The functions of a term, by the names of SpaceEx and MATLAB.
const Function kFunctions[] = {
    {"sin", [](const Expr &a) { return tensor::sin(a); }},
    {"cos", [](const Expr &a) { return tensor::cos(a); }},
    {"tan", [](const Expr &a) { return tensor::tan(a); }},
    {"exp", [](const Expr &a) { return tensor::exp(a); }},
    {"sqrt", [](const Expr &a) { return tensor::sqrt(a); }},
    {"log", [](const Expr &a) { return tensor::log(a); }},
    {"ln", [](const Expr &a) { return tensor::log(a); }},
    {"log10", [](const Expr &a) { return tensor::log(a) / std::log(10.0); }},
    {"asin", [](const Expr &a) { return tensor::asin(a); }},
    {"acos", [](const Expr &a) { return tensor::acos(a); }},
    {"atan", [](const Expr &a) { return tensor::atan(a); }},
    {"sinh", [](const Expr &a) { return tensor::sinh(a); }},
    {"cosh", [](const Expr &a) { return tensor::cosh(a); }},
    {"tanh", [](const Expr &a) { return tensor::tanh(a); }},
    {"asinh", [](const Expr &a) { return tensor::asinh(a); }},
    {"acosh", [](const Expr &a) { return tensor::acosh(a); }},
    {"atanh", [](const Expr &a) { return tensor::atanh(a); }},
};


// The parser --------------------------------------------------------------------------------------

/// A parser by recursive descent over one text.
class Parser {
  public:
    Parser(const Text &text, const Lookup &lookup)
        : text_(text.text), place_(text.place), lookup_(lookup) {}

    /// The whole text as a formula.
    std::vector<Conjunction> formula() {
        std::vector<Conjunction> out = alternatives();
        expect_end();
        return out;
    }

    /// The whole text as a term.
    Expr expression() {
        const Expr e = sum();
        expect_end();
        return e;
    }

  private:
    /// Raises an error at the current place that shows the text around it.
    [[noreturn]] void fail(const std::string &message, Error::Id id = Error::converter_issue) {
        const std::size_t from = at_ < 20 ? 0 : at_ - 20;
        std::string shown = text_.substr(from, 40);
        for (char &c : shown) {
            c = std::isspace(static_cast<unsigned char>(c)) != 0 ? ' ' : c;
        }
        priv_fail(id, place(), message + " in '" + shown + "'");
    }

    /// The place of the next character.
    Place place() const {
        Place p = place_;
        for (std::size_t i = 0; i < at_ && i < text_.size(); ++i) {
            p.line += text_[i] == '\n' ? 1 : 0;
        }
        return p;
    }

    /// The next character after white space, 0 at the end.
    char peek() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_])) != 0) {
            ++at_;
        }
        return at_ < text_.size() ? text_[at_] : '\0';
    }

    /// Takes the text `s` if it comes next.
    bool take(const std::string &s) {
        peek();
        if (text_.compare(at_, s.size(), s) != 0) {
            return false;
        }
        at_ += s.size();
        return true;
    }

    /// Takes the text `s`, which must come next.
    void expect(const std::string &s) {
        if (!take(s)) {
            fail("'" + s + "' is missing");
        }
    }

    /// The text must be read to its end.
    void expect_end() {
        if (peek() != '\0') {
            fail(std::string("unexpected '") + peek() + "'");
        }
    }

    /// Whether the character may stand in a name.
    static bool in_name(char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.';
    }

    /// The name that comes next, empty if none does.
    std::string name() {
        const char first = peek();
        std::string out;
        if (std::isalpha(static_cast<unsigned char>(first)) != 0 || first == '_') {
            while (at_ < text_.size() && in_name(text_[at_])) {
                out += text_[at_++];
            }
        }
        return out;
    }

    /// Takes the word if it comes next as a whole name.
    bool take_word(const std::string &word) {
        const std::size_t back = at_;
        if (name() == word) {
            return true;
        }
        at_ = back;
        return false;
    }


    // Formulas ------------------------------------------------------------------------------------

    /// One more level of parentheses; too many are refused.
    void enter() {
        if (++depth_ > kMaxDepth) {
            fail("parentheses are nested deeper than " + std::to_string(kMaxDepth));
        }
    }

    /// clause { "|" clause }
    std::vector<Conjunction> alternatives() {
        std::vector<Conjunction> out = clause();
        while (take("||") || take("|")) {
            for (Conjunction &c : clause()) {
                out.push_back(std::move(c));
            }
        }
        return out;
    }

    /// [relation] { "&" [relation] }, multiplied out where a part has alternatives.
    std::vector<Conjunction> clause() {
        std::vector<Conjunction> out(1);
        do {
            const char next = peek();
            if (next == '\0' || next == '&' || next == '|' || next == ')') {
                continue; // SpaceEx models end in a stray & at times
            }
            const std::vector<Conjunction> part = relation();
            if (out.size() * part.size() > kMaxClauses) {
                fail("the formula has too many alternatives", Error::not_supported);
            }
            std::vector<Conjunction> joined;
            for (const Conjunction &a : out) {
                for (const Conjunction &b : part) {
                    joined.push_back(a);
                    joined.back().insert(joined.back().end(), b.begin(), b.end());
                }
            }
            out = std::move(joined);
        } while (take("&&") || take("&"));
        return out;
    }

    /// Whether the parenthesis that comes next holds a formula: a relation, & or | stands in it.
    bool formula_in_parentheses() {
        int open = 0;
        for (std::size_t i = at_; i < text_.size(); ++i) {
            const char c = text_[i];
            open += c == '(' ? 1 : (c == ')' ? -1 : 0);
            if (open == 0) {
                return false;
            }
            if (std::string("&|<>=").find(c) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    /// A relation, a chain of them, a word, a location or a formula in parentheses.
    std::vector<Conjunction> relation() {
        if (peek() == '(' && formula_in_parentheses()) {
            enter();
            expect("(");
            std::vector<Conjunction> out = alternatives();
            expect(")");
            --depth_;
            return out;
        }
        Relation r;
        r.source.place = place();
        const std::size_t from = at_;
        if (take_word("true") || take_word("false")) {
            r.compare = text_[at_ - 2] == 'u' ? Compare::always : Compare::never;
            r.source.text = text_.substr(from, at_ - from);
            return {{r}};
        }
        if (take_word("loc")) {
            return {{location(r, from)}};
        }
        // a chain: one relation per comparison
        Conjunction out;
        r.lhs = side();
        while (const std::optional<Compare> op = comparison()) {
            r.compare = *op;
            r.rhs = side();
            out.push_back(r);
            r.lhs = r.rhs;
        }
        for (Relation &part : out) {
            part.source.text = text_.substr(from, at_ - from);
            part.source.text.erase(part.source.text.find_last_not_of(" \t\r\n") + 1);
        }
        if (out.empty()) {
            fail("a comparison (<=, <, >=, >, ==) is missing");
        }
        return {out};
    }

    /// (component) == location, after the word loc.
    Relation location(Relation r, std::size_t from) {
        const auto until = [&](const std::string &stop) {
            peek();
            std::string out;
            while (at_ < text_.size() && stop.find(text_[at_]) == std::string::npos) {
                out += text_[at_++];
            }
            out.erase(out.find_last_not_of(" \t\r\n") + 1);
            return out;
        };
        r.is_location = true;
        expect("(");
        r.component = until(")&|=");
        expect(")");
        if (!take("==") && !take("=")) {
            fail("loc(component) must be compared by == with the name of a location");
        }
        r.location = until("&|)");
        if (r.location.empty()) {
            fail("the name of a location is missing");
        }
        r.source.text = text_.substr(from, at_ - from);
        return r;
    }

    /// The comparison that comes next, if one does.
    std::optional<Compare> comparison() {
        static const std::pair<const char *, Compare> known[] = {
            {"<=", Compare::le}, {">=", Compare::ge}, {"==", Compare::eq}, {":=", Compare::eq},
            {"<", Compare::lt},  {">", Compare::gt},  {"=", Compare::eq}};
        for (const auto &[text, op] : known) {
            if (take(text)) {
                return op;
            }
        }
        return std::nullopt;
    }

    /// A side of a relation: a name with a prime, or a term.
    Side side() {
        const std::size_t from = at_;
        const Place where = (peek(), place());
        const std::string word = name();
        if (!word.empty() && peek() == '\'') {
            ++at_;
            Side s{lookup_(word, where), -1, true};
            s.variable = variable_of(s.value);
            return s;
        }
        at_ = from;
        Side s{sum(), -1, false};
        s.variable = variable_of(s.value);
        return s;
    }

    /// The variable of an expression that is nothing but one, else -1.
    static int variable_of(const Expr &e) {
        const tensor::ExprView v = e.view();
        return v.op == tensor::ExprOp::var ? v.index : -1;
    }


    // Terms ---------------------------------------------------------------------------------------

    /// product { ("+" | "-") product }
    Expr sum() {
        Expr out = product();
        while (true) {
            if (take("+")) {
                out = out + product();
            } else if (take("-")) {
                out = out - product();
            } else {
                return out;
            }
        }
    }

    /// signed { ("*" | "/") signed }
    Expr product() {
        Expr out = with_sign();
        while (true) {
            if (take("*")) {
                out = out * with_sign();
            } else if (take("/")) {
                const Expr divisor = with_sign();
                const std::optional<Affine> d = priv_affine(divisor);
                if (d && d->a.empty() && d->c == 0.0) {
                    fail("a division by zero");
                }
                out = out / divisor;
            } else {
                return out;
            }
        }
    }

    /// { "+" | "-" } power: a sign binds less than ^
    Expr with_sign() {
        bool minus = false;
        while (peek() == '+' || peek() == '-') {
            minus = minus != (text_[at_++] == '-');
        }
        const Expr out = power();
        return minus ? -out : out;
    }

    /// atom { "^" ["+" | "-"] atom }
    Expr power() {
        Expr out = atom();
        while (take("^")) {
            bool minus = false;
            while (peek() == '+' || peek() == '-') {
                minus = minus != (text_[at_++] == '-');
            }
            const Expr exponent = atom();
            out = raise_to(out, minus ? -exponent : exponent);
        }
        return out;
    }

    /// base ^ exponent, where one of them is a number.
    Expr raise_to(const Expr &base, const Expr &exponent) {
        const std::optional<Affine> e = priv_affine(exponent), b = priv_affine(base);
        if (e && e->a.empty()) {
            return tensor::pow(base, e->c);
        }
        if (b && b->a.empty() && b->c > 0.0) {
            return tensor::exp(exponent * std::log(b->c));
        }
        fail("a power needs a constant exponent or a positive constant base", Error::not_supported);
    }

    /// A number, a name, a function of a term, or a term in parentheses.
    Expr atom() {
        const char next = peek();
        if (next == '(') {
            return in_parentheses();
        }
        if (std::isdigit(static_cast<unsigned char>(next)) != 0 || next == '.') {
            return number();
        }
        const Place where = place();
        const std::string word = name();
        if (word.empty()) {
            if (next == '\0') {
                fail("a term is missing at the end");
            }
            fail(std::string("a term is expected before '") + next + "'");
        }
        if (peek() == '(') {
            return function(word);
        }
        if (peek() == '\'') {
            fail("a primed variable must stand alone on a side of '=='", Error::not_supported);
        }
        return lookup_(word, where);
    }

    /// "(" sum ")"
    Expr in_parentheses() {
        enter();
        expect("(");
        const Expr out = sum();
        expect(")");
        --depth_;
        return out;
    }

    /// The function `word` of the term in the parentheses that come next.
    Expr function(const std::string &word) {
        for (const Function &f : kFunctions) {
            if (word == f.name) {
                return f.apply(in_parentheses());
            }
        }
        if (word == "pow") {
            expect("(");
            const Expr base = sum();
            expect(",");
            const Expr exponent = sum();
            expect(")");
            return raise_to(base, exponent);
        }
        std::string known = "pow";
        for (const Function &f : kFunctions) {
            known += std::string(", ") + f.name;
        }
        fail("the function '" + word + "' is not supported (known: " + known + ")",
             Error::not_supported);
    }

    /// A number in decimal or scientific notation.
    Expr number() {
        const char *first = text_.c_str() + at_;
        char *end = nullptr;
        const double value = std::strtod(first, &end);
        if (end == first || in_name(*end)) {
            fail("not a number (a product needs a '*')");
        }
        at_ += std::size_t(end - first);
        return value;
    }

    const std::string &text_;
    const Place &place_;
    const Lookup &lookup_;
    std::size_t at_ = 0;
    int depth_ = 0;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Conjunction> priv_parse_formula(const Text &text, const Lookup &lookup) {
    // 1. the alternatives of the whole text
    return Parser(text, lookup).formula();
}

Expr priv_parse_expression(const Text &text, const Lookup &lookup) {
    // 1. the term of the whole text
    return Parser(text, lookup).expression();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
