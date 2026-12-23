// tensor - lean::Tensor, a matrix of exact values in a CORALean dtype
//
// See also: lean/oracle.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/tensor.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <tuple>
#include <utility>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The double x as "m*2^e" with an odd mantissa (zero is "0*2^0").
std::string aux_encode(double x) {
    if (!std::isfinite(x)) {
        CORA_FAIL(Error::wrong_value, "NaN and infinity are not lean values");
    }
    if (x == 0) {
        return "0*2^0";
    }
    int e;
    const double frac = std::frexp(x, &e); // x = frac * 2^e with 0.5 <= |frac| < 1
    long long m = static_cast<long long>(std::ldexp(frac, 53));
    e -= 53;
    while (m % 2 == 0) {
        m /= 2;
        ++e;
    }
    return std::to_string(m) + "*2^" + std::to_string(e);
}

using U64 = unsigned long long;

// m * factor, or an error when it does not fit 64 bits: a value that big is no double anyway.
U64 aux_times(U64 m, U64 factor, const std::string &s) {
    if (factor != 0 && m > ~U64(0) / factor) {
        CORA_FAIL(Error::out_of_domain, "not a double (too many digits): " + s);
    }
    return m * factor;
}

// The double x as "m*10^e" with m not divisible by 10, as fixedpoint dtypes write values.
std::string aux_encode_decimal(double x) {
    if (x == 0) {
        return "0*10^0";
    }
    const std::string dyadic = aux_encode(x);
    const std::size_t star = dyadic.find('*');
    const bool negative = dyadic[0] == '-';
    U64 m = std::stoull(dyadic.substr(negative ? 1 : 0, star - (negative ? 1 : 0)));
    const long long e = std::stoll(dyadic.substr(star + 3));
    // 2^e with e < 0 is 5^-e * 10^e; with e >= 0 the integer m * 2^e, at 10^0
    for (long long i = 0; i < std::abs(e); ++i) {
        m = aux_times(m, e < 0 ? 5 : 2, dyadic);
    }
    long long exponent = e < 0 ? e : 0;
    while (m % 10 == 0) {
        m /= 10;
        ++exponent;
    }
    std::string digits;
    for (; m > 0; m /= 10) {
        digits.insert(0, 1, static_cast<char>('0' + static_cast<int>(m % 10)));
    }
    return (negative ? "-" : "") + digits + "*10^" + std::to_string(exponent);
}

// The double of "m*2^e" or (fixedpoint) "m*10^e"; throws unless exact; an unbounded side is "inf".
double aux_decode(const std::string &s) {
    if (s == "inf" || s == "-inf") {
        return s[0] == '-' ? -std::numeric_limits<double>::infinity()
                           : std::numeric_limits<double>::infinity();
    }
    const std::size_t star = s.find('*');
    const bool decimal = star != std::string::npos && s.compare(star, 4, "*10^") == 0;
    if (star == std::string::npos || (!decimal && s.compare(star, 3, "*2^") != 0)) {
        CORA_FAIL(Error::wrong_value, "expected a value m*2^e or m*10^e, got '" + s + "'");
    }
    const std::string digits = s.substr(0, star);
    const bool negative = !digits.empty() && digits[0] == '-';
    U64 m = 0;
    for (std::size_t i = negative ? 1 : 0; i < digits.size(); ++i) {
        m = aux_times(m, 10, s) + static_cast<U64>(digits[i] - '0');
    }
    const long long e = std::stoll(s.substr(star + (decimal ? 4 : 3)));
    // trailing zero bits of the mantissa move into the binary exponent
    long long binary = decimal ? 0 : e;
    while (m != 0 && m % 2 == 0) {
        m /= 2;
        ++binary;
    }
    if (decimal) {
        // m*10^e is m*5^e*2^e: multiply by 5^e, or 5^-e must divide m
        binary += e;
        for (long long i = 0; i < std::abs(e); ++i) {
            if (e < 0 && m % 5 != 0) {
                CORA_FAIL(Error::out_of_domain, "not a double (no finite binary expansion): " + s);
            }
            m = e > 0 ? aux_times(m, 5, s) : m / 5;
        }
    }
    if (m >> 53) {
        CORA_FAIL(Error::out_of_domain, "not a double (needs over 53 bits): " + s);
    }
    const double x = std::ldexp(static_cast<double>(m), static_cast<int>(binary));
    // a subnormal value is a double where no bit of the mantissa is lost
    if (!std::isfinite(x) || std::ldexp(x, -static_cast<int>(binary)) != static_cast<double>(m)) {
        CORA_FAIL(Error::out_of_domain, "not a double (out of range): " + s);
    }
    return negative ? -x : x;
}

/// The rows and the columns of x in CORA's layout: a point (n) of a set is the column (n, 1), a
/// number () the 1 x 1 matrix (#163).
std::pair<int64_t, int64_t> aux_matrix_shape(const cora::Tensor &x) {
    const std::vector<int64_t> shape = x.shape();
    if (shape.empty()) {
        return {1, 1};
    }
    if (shape.size() == 1) {
        return {shape[0], 1};
    }
    if (shape.size() != 2) {
        CORA_FAIL(Error::wrong_value, "a lean tensor is a single matrix, not a batch");
    }
    return {shape[0], shape[1]};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Tensor ----------------------------------------------------------------------------------

Tensor Tensor::from(const cora::Tensor &x) {
    Tensor T;
    T.dtype_ = lean::dtype();
    std::tie(T.rows_, T.cols_) = aux_matrix_shape(x);
    for (const double v : x.data()) {
        T.data_.push_back(encode(v));
    }
    if (T.dtype_ == "binary64") {
        return T;
    }
    Json request = Json::object();
    request.set("op", "from").set("dtype", T.dtype_).set("x", T.to_json());
    call(request); // the oracle throws if a value is not representable
    return T;
}


// Crossing -----------------------------------------------------------------------------------

// fixedpoint values are decimals
std::string Tensor::encode(double x) {
    return lean::dtype().rfind("fixedpoint", 0) == 0 ? aux_encode_decimal(x) : aux_encode(x);
}

double Tensor::decode(const std::string &text) { return aux_decode(text); }

CORA_FROM_NUMBERS cora::Tensor Tensor::gather() const {
    std::vector<double> values;
    values.reserve(data_.size());
    for (const std::string &s : data_) {
        values.push_back(aux_decode(s));
    }
    return cora::Tensor::from_data(values, {rows_, cols_});
}

Rounded Tensor::round_to(const std::string &target, const std::string &mode) const {
    if (mode != "nearest" && mode != "down" && mode != "up") {
        CORA_FAIL(Error::wrong_value,
                  "the rounding mode '" + mode + "' is unknown; use 'nearest', 'down' or 'up'");
    }
    Json request = Json::object();
    request.set("op", "roundTo").set("dtype", target).set("mode", mode).set("x", to_json());
    // the oracle answers the value and an enclosure of the rounding error
    const Json response = call(request);
    const Json &error = response.at("error");
    return {from_json(target, response.at("value")), Interval::from_json(target, error)};
}

Json Tensor::to_json() const {
    Json j = Json::object(), values = Json::array();
    for (const std::string &s : data_) {
        values.push(s);
    }
    j.set("rows", rows_).set("cols", cols_).set("data", values);
    return j;
}

// The wire form is row-major "m*2^e" strings.
Tensor Tensor::from_json(const std::string &dtype, const Json &j) {
    Tensor T;
    T.dtype_ = dtype;
    T.rows_ = std::stoll(j.at("rows").text);
    T.cols_ = std::stoll(j.at("cols").text);
    for (const Json &v : j.at("data").items) {
        T.data_.push_back(v.text);
    }
    if (static_cast<int64_t>(T.data_.size()) != T.rows_ * T.cols_) {
        CORA_FAIL(Error::special_error, "a response matrix has the wrong number of values");
    }
    return T;
}


// Zeros -------------------------------------------------------------------------------------------

bool zero_valued(const Json &j) {
    // 1. an object: its data if it has any, else every member
    if (j.kind == Json::Kind::object) {
        for (const auto &member : j.members) {
            if (member.first == "data") {
                return zero_valued(member.second);
            }
            if (!zero_valued(member.second)) {
                return false;
            }
        }
        return true;
    }
    // 2. an array: every item
    if (j.kind == Json::Kind::array) {
        for (const Json &item : j.items) {
            if (!zero_valued(item)) {
                return false;
            }
        }
        return true;
    }
    // 3. result: a number in the wire form is zero if its mantissa is
    return j.kind != Json::Kind::string || j.text.rfind("0*", 0) == 0;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
