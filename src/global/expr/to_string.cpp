// to_string - the expression as text, with the fewest parentheses
//
// The operators + - * / and ^ with their usual precedence (^ binds tightest, then the sign, then *
// and /, then + and -), all of them left-associative: an operand is put in parentheses only where
// it binds less tightly than its operator needs, a right operand of - and / also where it binds
// as tightly. A function is its name with its operand in parentheses, a real power p a^p, its
// square root sqrt(a); a constant is the shortest text that reads back as it, a variable the text
// that `name` gives it.
//
// Syntax:
//           text = f.to_string(name);
//
// Inputs:
//           f - an expression
//           name - the text of variable i, a function of i ("x1" for 0)
//
// Outputs:
//           text - the expression, "(1 - x1^2)*x2 - x1"
//
// See also: to_json

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA prints its symbolic dynamics with MATLAB's symbolic toolbox.
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <charconv>
#include <functional>
#include <string>
#include <utility>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Precedence --------------------------------------------------------------------------------------

/// How tightly a text binds: a sum, a product, a sign, a power, an atom.
enum Binding { kSum = 1, kProduct = 2, kSign = 3, kPower = 4, kAtom = 5 };

/// A text and how tightly it binds.
struct Text {
    std::string text;
    int binding = kAtom;
};

/// The text of an operand that needs to bind at least as tightly as `least`.
std::string aux_operand(const Text &t, int least) {
    return t.binding < least ? "(" + t.text + ")" : t.text;
}

/// The shortest text that reads back as the number.
std::string aux_number(double x) {
    char buffer[32];
    const std::to_chars_result end = std::to_chars(buffer, buffer + sizeof buffer, x);
    return {buffer, end.ptr};
}

/// The name of a function of one operand; none for another operation.
const char *aux_function(ExprOp op) {
    static const std::pair<ExprOp, const char *> names[] = {
        {ExprOp::sin, "sin"},     {ExprOp::cos, "cos"},    {ExprOp::tan, "tan"},
        {ExprOp::exp, "exp"},     {ExprOp::log, "log"},    {ExprOp::asin, "asin"},
        {ExprOp::acos, "acos"},   {ExprOp::atan, "atan"},  {ExprOp::sinh, "sinh"},
        {ExprOp::cosh, "cosh"},   {ExprOp::tanh, "tanh"},  {ExprOp::asinh, "asinh"},
        {ExprOp::acosh, "acosh"}, {ExprOp::atanh, "atanh"}};
    for (const auto &[known, name] : names) {
        if (known == op) {
            return name;
        }
    }
    return nullptr;
}

/// The text of an expression and how tightly it binds.
Text aux_text(const Expr &e, const std::function<std::string(int)> &name) {
    const ExprView v = e.view();
    // a leaf, an operator of two operands, or a function; an operand in parentheses if looser
    switch (v.op) {
    case ExprOp::constant:
        return {aux_number(v.value), v.value < 0 ? kSign : kAtom};
    case ExprOp::var:
        return {name(v.index), kAtom};
    case ExprOp::add:
    case ExprOp::sub: {
        const Text a = aux_text(v.a, name), b = aux_text(v.b, name);
        const bool add = v.op == ExprOp::add;
        return {aux_operand(a, kSum) + (add ? " + " : " - ") +
                    aux_operand(b, add ? kSum : kProduct),
                kSum};
    }
    case ExprOp::mul:
    case ExprOp::div: {
        const Text a = aux_text(v.a, name), b = aux_text(v.b, name);
        const bool mul = v.op == ExprOp::mul;
        return {aux_operand(a, kProduct) + (mul ? "*" : "/") +
                    aux_operand(b, mul ? kProduct : kSign),
                kProduct};
    }
    // a sign, a power (sqrt for the power 0.5), and a function by its name
    case ExprOp::neg:
        return {"-" + aux_operand(aux_text(v.a, name), kSign), kSign};
    case ExprOp::pow:
        return {aux_operand(aux_text(v.a, name), kAtom) + "^" + std::to_string(v.index), kPower};
    case ExprOp::rpow:
        return v.value == 0.5
                   ? Text{"sqrt(" + aux_text(v.a, name).text + ")", kAtom}
                   : Text{
                         aux_operand(aux_text(v.a, name), kAtom) + "^" +
                             aux_operand({aux_number(v.value), v.value < 0 ? kSign : kAtom}, kAtom),
                         kPower};
    default:
        return {std::string(aux_function(v.op)) + "(" + aux_text(v.a, name).text + ")", kAtom};
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Expr::to_string(const std::function<std::string(int)> &name) const {
    // 1. result: the text of the tree, its operands in parentheses where they bind less tightly
    return aux_text(*this, name).text;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
