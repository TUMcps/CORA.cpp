// exact_rational - integers and rationals of any size, for the exact checks of linprog
//
// ExactInt is an integer of any size (a sign and the magnitude in 32-bit limbs); ExactRational a
// fraction of two in lowest terms with a positive denominator. A double is read exactly from its
// bits (from_double; inf and NaN as the value their bits denote: 2^1024 times the significand).
// rat_up rounds a fraction to a double: the numerator and the denominator built bit by bit from
// their highest bit in doubles (v = 2 v + bit), then divided. Division is Knuth's algorithm D, the
// greatest common divisor the binary one; a dyadic fraction is reduced by its factors 2 alone.
// ExactSum adds doubles and their products exactly without an allocation: a fixed-point number over
// the range of products of three doubles, 32-bit digits in 64-bit words, the carries taken when
// read. At most 2^20 terms before a read, so that the carry left for a negative sum is its sign.
//
// Syntax:
//           ExactRational q = ExactRational::from_double(x);
//           ExactRational s = q + r * ExactRational(3);
//           bool below = q < r;
//           double v = q.rat_up();
//           ExactInt f = q.floor();
//           ExactSum s;
//           s.add_product(a, b);
//           q = s.value();
//
// See also: linprog, exact_time

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       21-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA.cpp only: CORALean's ℚ and ToRat, part of the checks of linprog
// CORALean: Global/Float/RatUp.lean, Global/LinProg/Certify/Operations/NegativeDirection.lean
// CORA.cpp: coracpp/global/linprog_certify

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace cora {

/// The limbs of a magnitude, the least significant first: up to eight in place, more on the heap
/// (the numbers of the checks of a program of doubles mostly fit in 256 bits).
class ExactLimbs {
  public:
    ExactLimbs() = default;

    /// count limbs of the value v.
    ExactLimbs(std::size_t count, std::uint32_t v) { assign(count, v); }

    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    std::uint32_t *data() { return size_ <= kInline ? inline_.data() : heap_.data(); }
    const std::uint32_t *data() const { return size_ <= kInline ? inline_.data() : heap_.data(); }
    std::uint32_t &operator[](std::size_t i) { return data()[i]; }
    std::uint32_t operator[](std::size_t i) const { return data()[i]; }
    std::uint32_t &back() { return data()[size_ - 1]; }
    std::uint32_t back() const { return data()[size_ - 1]; }

    /// count limbs of the value v, the old ones dropped.
    void assign(std::size_t count, std::uint32_t v) {
        size_ = count;
        if (count <= kInline) {
            heap_.clear();
            std::fill(inline_.begin(), inline_.begin() + std::ptrdiff_t(count), v);
        } else {
            heap_.assign(count, v);
        }
    }

    /// No limbs.
    void clear() {
        size_ = 0;
        heap_.clear();
    }

    /// One more limb at the top.
    void push_back(std::uint32_t v) {
        if (size_ == kInline) {
            heap_.assign(inline_.begin(), inline_.end());
        }
        if (size_ >= kInline) {
            heap_.push_back(v);
        } else {
            inline_[size_] = v;
        }
        ++size_;
    }

    /// The top limb dropped, back in place at eight limbs.
    void pop_back() {
        --size_;
        if (size_ >= kInline) {
            heap_.pop_back();
        }
        if (size_ == kInline) {
            std::copy(heap_.begin(), heap_.end(), inline_.begin());
            heap_.clear();
        }
    }

    bool operator==(const ExactLimbs &b) const {
        return size_ == b.size_ && std::equal(data(), data() + size_, b.data());
    }

  private:
    static constexpr std::size_t kInline = 8;
    std::array<std::uint32_t, kInline> inline_{}; ///< the limbs while there are at most eight
    std::vector<std::uint32_t> heap_;             ///< the limbs beyond eight
    std::size_t size_ = 0;                        ///< the number of limbs
};

/// An integer of any size: a sign and the magnitude in 32-bit limbs, the least significant first.
class ExactInt {
  public:
    using Mag = ExactLimbs;

    ExactInt() = default;

    /// The integer v.
    explicit ExactInt(std::int64_t v) {
        neg_ = v < 0;
        // the magnitude of INT64_MIN too, in unsigned arithmetic
        std::uint64_t m = neg_ ? std::uint64_t(0) - std::uint64_t(v) : std::uint64_t(v);
        while (m != 0) {
            mag_.push_back(std::uint32_t(m & 0xffffffffU));
            m >>= 32;
        }
    }

    /// The integer of the sign and the magnitude.
    ExactInt(bool negative, Mag mag) : mag_(std::move(mag)), neg_(negative) { trim(); }

    /// 2^k, k >= 0.
    static ExactInt pow2(std::int64_t k) {
        Mag m(std::size_t(k / 32) + 1, 0U);
        m.back() = std::uint32_t(1) << (k % 32);
        return {false, std::move(m)};
    }


    // Queries -------------------------------------------------------------------------------------

    bool is_zero() const { return mag_.empty(); }
    bool negative() const { return neg_; }
    /// -1, 0 or 1.
    int sign() const { return neg_ ? -1 : (mag_.empty() ? 0 : 1); }
    /// Whether the integer is 1.
    bool is_one() const { return !neg_ && mag_.size() == 1 && mag_[0] == 1U; }
    const Mag &magnitude() const { return mag_; }

    /// The number of bits of the magnitude: 0 for 0.
    std::int64_t bit_length() const {
        if (mag_.empty()) {
            return 0;
        }
        return std::int64_t(mag_.size() - 1) * 32 + std::int64_t(std::bit_width(mag_.back()));
    }

    /// Bit i of the magnitude.
    bool bit(std::int64_t i) const {
        const std::size_t limb = std::size_t(i / 32);
        return limb < mag_.size() && ((mag_[limb] >> (i % 32)) & 1U) != 0;
    }

    /// The number of factors 2 of the magnitude (0 for 0).
    std::int64_t trailing_zeros() const {
        for (std::size_t i = 0; i < mag_.size(); ++i) {
            if (mag_[i] != 0) {
                return std::int64_t(i) * 32 + std::int64_t(std::countr_zero(mag_[i]));
            }
        }
        return 0;
    }

    /// Whether the magnitude is a power of two.
    bool is_power_of_two() const { return !mag_.empty() && trailing_zeros() + 1 == bit_length(); }


    // Arithmetic ----------------------------------------------------------------------------------

    ExactInt operator-() const { return {!neg_, mag_}; }
    ExactInt abs() const { return {false, mag_}; }

    ExactInt operator+(const ExactInt &b) const {
        // equal signs add the magnitudes, else the smaller is taken from the larger
        if (neg_ == b.neg_) {
            return {neg_, mag_add(mag_, b.mag_)};
        }
        const int c = mag_compare(mag_, b.mag_);
        if (c == 0) {
            return {};
        }
        return c > 0 ? ExactInt(neg_, mag_sub(mag_, b.mag_))
                     : ExactInt(b.neg_, mag_sub(b.mag_, mag_));
    }

    ExactInt operator-(const ExactInt &b) const { return *this + (-b); }

    ExactInt operator*(const ExactInt &b) const { return {neg_ != b.neg_, mag_mul(mag_, b.mag_)}; }

    /// The quotient rounded toward zero and the remainder, of the sign of *this; b nonzero.
    void divmod(const ExactInt &b, ExactInt &q, ExactInt &r) const {
        Mag qm, rm;
        mag_divmod(mag_, b.mag_, qm, rm);
        q = ExactInt(neg_ != b.neg_, std::move(qm));
        r = ExactInt(neg_, std::move(rm));
    }

    /// The exact quotient by a divisor of the magnitude.
    ExactInt divided_by(const ExactInt &b) const {
        ExactInt q, r;
        divmod(b, q, r);
        return q;
    }

    /// *this 2^k (k >= 0).
    ExactInt shl(std::int64_t k) const { return {neg_, mag_shl(mag_, k)}; }
    /// *this / 2^k toward zero (k >= 0).
    ExactInt shr(std::int64_t k) const { return {neg_, mag_shr(mag_, k)}; }

    /// The greatest common divisor of the magnitudes, binary: the factors 2, then subtractions.
    static ExactInt gcd(const ExactInt &a, const ExactInt &b) {
        if (a.is_zero() || b.is_zero()) {
            return a.is_zero() ? b.abs() : a.abs();
        }
        const std::int64_t twos = std::min(a.trailing_zeros(), b.trailing_zeros());
        Mag u = mag_shr(a.mag_, a.trailing_zeros()), v = b.mag_;
        // u odd throughout; v loses its factors 2, then the smaller of the two
        while (!v.empty()) {
            v = mag_shr(v, ExactInt(false, v).trailing_zeros());
            if (mag_compare(u, v) > 0) {
                std::swap(u, v);
            }
            v = mag_sub(v, u);
        }
        return ExactInt(false, std::move(u)).shl(twos);
    }

    /// -1, 0 or 1 as a < b, a = b, a > b.
    static int compare(const ExactInt &a, const ExactInt &b) {
        if (a.neg_ != b.neg_) {
            return a.neg_ ? -1 : 1;
        }
        const int c = mag_compare(a.mag_, b.mag_);
        return a.neg_ ? -c : c;
    }

    bool operator==(const ExactInt &b) const { return neg_ == b.neg_ && mag_ == b.mag_; }

    /// The magnitude in a double built from its highest bit: v = 2 v + bit, rounded each step.
    /// Only the 54th bit rounds (to even; the later ones are below half a step), so it is taken at
    /// once: the top 53 bits, then that one.
    double nearest_bits() const {
        const std::int64_t length = bit_length();
        if (length <= 53) {
            return double(aux_bits(0, length));
        }
        std::uint64_t top = aux_bits(length - 53, 53);
        const std::uint64_t next = aux_bits(length - 54, 1);
        // 2 top + 1 lies halfway: to the even one of top and top + 1
        const std::uint64_t doubled = (next != 0 && (top & 1U) != 0) ? 2 * top + 2 : 2 * top;
        const std::int64_t rest = std::min<std::int64_t>(length - 54, 2048);
        return std::ldexp(double(doubled), int(rest));
    }

  private:
    Mag mag_;          ///< the magnitude, no leading zero limb
    bool neg_ = false; ///< the sign, false for 0

    /// The count <= 64 bits of the magnitude from bit first on.
    std::uint64_t aux_bits(std::int64_t first, std::int64_t count) const {
        std::uint64_t v = 0;
        for (std::int64_t done = 0; done < count;) {
            const std::size_t limb = std::size_t((first + done) / 32);
            const int shift = int((first + done) % 32);
            const std::uint64_t part = limb < mag_.size() ? mag_[limb] >> shift : 0U;
            v |= part << done;
            done += 32 - shift;
        }
        return count >= 64 ? v : v & ((std::uint64_t(1) << count) - 1);
    }

    /// No leading zero limb, and 0 is not negative.
    void trim() {
        while (!mag_.empty() && mag_.back() == 0U) {
            mag_.pop_back();
        }
        neg_ = neg_ && !mag_.empty();
    }


    // Magnitudes ----------------------------------------------------------------------------------

    static int mag_compare(const Mag &a, const Mag &b) {
        if (a.size() != b.size()) {
            return a.size() < b.size() ? -1 : 1;
        }
        for (std::size_t i = a.size(); i-- > 0;) {
            if (a[i] != b[i]) {
                return a[i] < b[i] ? -1 : 1;
            }
        }
        return 0;
    }

    static Mag mag_add(const Mag &a, const Mag &b) {
        const Mag &x = a.size() >= b.size() ? a : b, &y = a.size() >= b.size() ? b : a;
        Mag out(x.size() + 1, 0U);
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            carry += std::uint64_t(x[i]) + (i < y.size() ? y[i] : 0U);
            out[i] = std::uint32_t(carry & 0xffffffffU);
            carry >>= 32;
        }
        out.back() = std::uint32_t(carry);
        return out;
    }

    /// a - b for a >= b.
    static Mag mag_sub(const Mag &a, const Mag &b) {
        Mag out(a.size(), 0U);
        std::int64_t borrow = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            std::int64_t t = std::int64_t(a[i]) - (i < b.size() ? std::int64_t(b[i]) : 0) - borrow;
            // a negative limb borrows one from the next
            borrow = t < 0 ? 1 : 0;
            out[i] = std::uint32_t(std::uint64_t(t + (borrow << 32)) & 0xffffffffU);
        }
        while (!out.empty() && out.back() == 0U) {
            out.pop_back();
        }
        return out;
    }

    /// a b.
    static Mag mag_mul(const Mag &a, const Mag &b) {
        if (a.empty() || b.empty()) {
            return {};
        }
        Mag out(a.size() + b.size(), 0U);
        // schoolbook, a row of b per limb of a
        for (std::size_t i = 0; i < a.size(); ++i) {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < b.size(); ++j) {
                carry += std::uint64_t(a[i]) * b[j] + out[i + j];
                out[i + j] = std::uint32_t(carry & 0xffffffffU);
                carry >>= 32;
            }
            out[i + b.size()] = std::uint32_t(carry);
        }
        return out;
    }


    // Shifts and division -------------------------------------------------------------------------

    /// a 2^k.
    static Mag mag_shl(const Mag &a, std::int64_t k) {
        if (a.empty()) {
            return {};
        }
        const std::size_t limbs = std::size_t(k / 32);
        const int bits = int(k % 32);
        Mag out(a.size() + limbs + 1, 0U);
        // each limb shifted across two limbs of the result
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::uint64_t v = std::uint64_t(a[i]) << bits;
            out[i + limbs] |= std::uint32_t(v & 0xffffffffU);
            out[i + limbs + 1] |= std::uint32_t(v >> 32);
        }
        return out;
    }

    /// floor(a / 2^k).
    static Mag mag_shr(const Mag &a, std::int64_t k) {
        const std::size_t limbs = std::size_t(k / 32);
        if (limbs >= a.size()) {
            return {};
        }
        const int bits = int(k % 32);
        Mag out(a.size() - limbs, 0U);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::uint64_t v = a[i + limbs];
            if (i + limbs + 1 < a.size()) {
                v |= std::uint64_t(a[i + limbs + 1]) << 32;
            }
            out[i] = std::uint32_t((v >> bits) & 0xffffffffU);
        }
        while (!out.empty() && out.back() == 0U) {
            out.pop_back();
        }
        return out;
    }

    /// u = q v + r, Knuth's algorithm D (Hacker's Delight, divmnu); v nonzero.
    static void mag_divmod(const Mag &u, const Mag &v, Mag &q, Mag &r) {
        q.clear();
        r.clear();
        if (mag_compare(u, v) < 0) {
            r = u;
            return;
        }
        // one limb: short division
        if (v.size() == 1) {
            q.assign(u.size(), 0U);
            std::uint64_t rest = 0;
            for (std::size_t i = u.size(); i-- > 0;) {
                const std::uint64_t cur = (rest << 32) | u[i];
                q[i] = std::uint32_t(cur / v[0]);
                rest = cur % v[0];
            }
            if (rest != 0) {
                r.push_back(std::uint32_t(rest));
            }
            while (!q.empty() && q.back() == 0U) {
                q.pop_back();
            }
            return;
        }
        // normalized: the divisor's top limb has its highest bit set
        const int s = std::countl_zero(v.back());
        const Mag vn = aux_shift_limbs(v, s, v.size());
        Mag un = aux_shift_limbs(u, s, u.size() + 1);
        const std::size_t n = vn.size(), m = u.size() - n;
        q.assign(m + 1, 0U);
        constexpr std::uint64_t kBase = std::uint64_t(1) << 32;
        for (std::size_t j = m + 1; j-- > 0;) {
            // the estimate of the quotient digit, corrected at most twice
            const std::uint64_t top = (std::uint64_t(un[j + n]) << 32) | un[j + n - 1];
            std::uint64_t qhat = top / vn[n - 1], rhat = top % vn[n - 1];
            while (qhat >= kBase || qhat * vn[n - 2] > ((rhat << 32) | un[j + n - 2])) {
                --qhat;
                rhat += vn[n - 1];
                if (rhat >= kBase) {
                    break;
                }
            }
            // multiply and subtract; add back if that went below zero
            std::int64_t k = 0, t = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t p = qhat * vn[i];
                t = std::int64_t(un[i + j]) - k - std::int64_t(p & 0xffffffffU);
                un[i + j] = std::uint32_t(std::uint64_t(t) & 0xffffffffU);
                k = std::int64_t(p >> 32) - (t >> 32);
            }
            t = std::int64_t(un[j + n]) - k;
            un[j + n] = std::uint32_t(std::uint64_t(t) & 0xffffffffU);
            q[j] = std::uint32_t(qhat);
            if (t < 0) {
                q[j] = q[j] - 1U;
                std::uint64_t c = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    c = std::uint64_t(un[i + j]) + vn[i] + c;
                    un[i + j] = std::uint32_t(c & 0xffffffffU);
                    c >>= 32;
                }
                un[j + n] = std::uint32_t(un[j + n] + c);
            }
        }
        // the remainder, shifted back
        r.assign(n, 0U);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t pair =
                un[i] | (i + 1 < un.size() ? std::uint64_t(un[i + 1]) << 32 : 0U);
            r[i] = std::uint32_t((pair >> s) & 0xffffffffU);
        }
        while (!r.empty() && r.back() == 0U) {
            r.pop_back();
        }
        while (!q.empty() && q.back() == 0U) {
            q.pop_back();
        }
    }

    /// a shifted left by s < 32 bits into size limbs.
    static Mag aux_shift_limbs(const Mag &a, int s, std::size_t size) {
        Mag out(size, 0U);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::uint64_t v = std::uint64_t(a[i]) << s;
            out[i] |= std::uint32_t(v & 0xffffffffU);
            if (i + 1 < size) {
                out[i + 1] |= std::uint32_t(v >> 32);
            }
        }
        return out;
    }
};


/// A rational in lowest terms with a positive denominator.
class ExactRational {
  public:
    ExactRational() : den_(1) {}

    /// The integer v.
    explicit ExactRational(std::int64_t v) : num_(v), den_(1) {}

    /// num / den, den nonzero.
    ExactRational(ExactInt num, ExactInt den) : num_(std::move(num)), den_(std::move(den)) {
        normalize();
    }

    /// The number the bits of x denote, inf and NaN included (as if their exponent were finite).
    static ExactRational from_double(double x) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &x, sizeof bits);
        const bool negative = (bits >> 63) != 0;
        const std::int64_t field = std::int64_t((bits >> 52) & 0x7ffU);
        const std::uint64_t sig = bits & ((std::uint64_t(1) << 52) - 1);
        // m 2^e: the subnormal branch at the field 0, else the implicit leading one
        std::uint64_t m = field == 0 ? sig : sig + (std::uint64_t(1) << 52);
        std::int64_t e = field == 0 ? -1074 : field - 1075;
        if (m == 0) {
            return {};
        }
        // an odd m: lowest terms against the power of two
        const int twos = std::countr_zero(m);
        m >>= twos;
        e += twos;
        const ExactInt mi = negative ? -ExactInt(std::int64_t(m)) : ExactInt(std::int64_t(m));
        return e >= 0 ? aux_raw(mi.shl(e), ExactInt(1)) : aux_raw(mi, ExactInt::pow2(-e));
    }

    /// 2^k for any integer k.
    static ExactRational pow2(std::int64_t k) {
        return k >= 0 ? ExactRational(ExactInt::pow2(k), ExactInt(1))
                      : ExactRational(ExactInt(1), ExactInt::pow2(-k));
    }


    // Queries -------------------------------------------------------------------------------------

    const ExactInt &num() const { return num_; }
    const ExactInt &den() const { return den_; }
    bool is_zero() const { return num_.is_zero(); }
    int sign() const { return num_.sign(); }


    // Arithmetic ----------------------------------------------------------------------------------

    ExactRational operator-() const { return aux_raw(-num_, den_); }

    ExactRational operator+(const ExactRational &b) const {
        if (b.is_zero()) {
            return *this;
        }
        if (is_zero()) {
            return b;
        }
        // one denominator: the numerators add
        if (den_ == b.den_) {
            return {num_ + b.num_, den_};
        }
        // two powers of two: the numerators aligned to the larger
        if (den_.is_power_of_two() && b.den_.is_power_of_two()) {
            const std::int64_t i = den_.trailing_zeros(), j = b.den_.trailing_zeros();
            return i > j ? ExactRational(num_ + b.num_.shl(i - j), den_)
                         : ExactRational(num_.shl(j - i) + b.num_, b.den_);
        }
        return {num_ * b.den_ + b.num_ * den_, den_ * b.den_};
    }

    ExactRational operator-(const ExactRational &b) const { return *this + (-b); }

    ExactRational operator*(const ExactRational &b) const {
        if (num_.is_zero() || b.num_.is_zero()) {
            return {};
        }
        // two odd numerators over powers of two above 1: lowest terms already
        if (!den_.is_one() && !b.den_.is_one() && den_.is_power_of_two() &&
            b.den_.is_power_of_two()) {
            return aux_raw(num_ * b.num_,
                           ExactInt::pow2(den_.trailing_zeros() + b.den_.trailing_zeros()));
        }
        return {num_ * b.num_, den_ * b.den_};
    }

    /// The quotient, b nonzero.
    ExactRational operator/(const ExactRational &b) const { return *this * b.inverse(); }

    /// 1 / *this, nonzero: already in lowest terms.
    ExactRational inverse() const {
        return num_.negative() ? aux_raw(-den_, num_.abs()) : aux_raw(den_, num_);
    }

    /// The largest integer at most *this.
    ExactInt floor() const {
        ExactInt q, r;
        num_.divmod(den_, q, r);
        return r.negative() ? q - ExactInt(1) : q;
    }

    /// The least integer at least *this.
    ExactInt ceil() const {
        ExactInt q, r;
        num_.divmod(den_, q, r);
        return r.sign() > 0 ? q + ExactInt(1) : q;
    }

    /// The fraction as a double: the numerator (0 if negative) and the denominator from their bits,
    /// divided.
    double rat_up() const {
        const double top = num_.negative() ? 0.0 : num_.nearest_bits();
        return top / den_.nearest_bits();
    }

    /// -1, 0 or 1 as a < b, a = b, a > b.
    static int compare(const ExactRational &a, const ExactRational &b) {
        if (a.sign() != b.sign()) {
            return a.sign() < b.sign() ? -1 : 1;
        }
        if (a.den_ == b.den_) {
            return ExactInt::compare(a.num_, b.num_);
        }
        return ExactInt::compare(a.num_ * b.den_, b.num_ * a.den_);
    }

    bool operator==(const ExactRational &b) const { return num_ == b.num_ && den_ == b.den_; }
    bool operator!=(const ExactRational &b) const { return !(*this == b); }
    bool operator<(const ExactRational &b) const { return compare(*this, b) < 0; }
    bool operator<=(const ExactRational &b) const { return compare(*this, b) <= 0; }
    bool operator>(const ExactRational &b) const { return compare(*this, b) > 0; }

  private:
    ExactInt num_; ///< the numerator
    ExactInt den_; ///< the denominator, positive, coprime to the numerator

    /// A fraction already in lowest terms with a positive denominator.
    static ExactRational aux_raw(ExactInt num, ExactInt den) {
        ExactRational q;
        q.num_ = std::move(num);
        q.den_ = std::move(den);
        return q;
    }

    /// Lowest terms with a positive denominator: the factors 2 first, the gcd only if needed.
    void normalize() {
        if (den_.negative()) {
            num_ = -num_;
            den_ = -den_;
        }
        if (num_.is_zero()) {
            den_ = ExactInt(1);
            return;
        }
        const std::int64_t twos = std::min(num_.trailing_zeros(), den_.trailing_zeros());
        if (twos > 0) {
            num_ = num_.shr(twos);
            den_ = den_.shr(twos);
        }
        // a power of two against an odd number, or 1: coprime already
        if (den_.is_one() || num_.abs().is_one() || den_.is_power_of_two() ||
            num_.is_power_of_two()) {
            return;
        }
        const ExactInt g = ExactInt::gcd(num_, den_);
        if (!g.is_one()) {
            num_ = num_.divided_by(g);
            den_ = den_.divided_by(g);
        }
    }
};


// Linear systems ----------------------------------------------------------------------------------

/// A direction v with v' M v < 0 of a symmetric matrix, none if it is positive semi-definite, by
/// symmetric elimination: a negative pivot, or a pivot zero in a row that is not. The
/// first such pivot from the top decides.
inline std::optional<std::vector<ExactRational>>
exact_negative_direction(std::vector<std::vector<ExactRational>> M) {
    using Q = ExactRational;
    const std::size_t n = M.size();
    std::vector<Q> v(n);
    std::size_t k = 0;
    bool found = false;
    for (; k < n && !found; ++k) {
        const Q &a = M[k][k];
        if (a.sign() < 0) {
            v[k] = Q(1);
            found = true;
        } else if (a.is_zero()) {
            // an entry beside a pivot zero: far along the pivot the form is negative
            for (std::size_t j = k + 1; j < n && !found; ++j) {
                if (!M[k][j].is_zero()) {
                    v[k] = -(M[j][j] + Q(1)) / (Q(2) * M[k][j]);
                    v[j] = Q(1);
                    found = true;
                }
            }
        } else {
            // the complement of the pivot
            for (std::size_t i = k + 1; i < n; ++i) {
                if (M[k][i].is_zero()) {
                    continue;
                }
                const Q f = M[k][i] / a;
                for (std::size_t j = k + 1; j < n; ++j) {
                    M[i][j] = M[i][j] - f * M[k][j];
                }
            }
        }
    }
    if (!found) {
        return std::nullopt;
    }
    // the direction lifted through the pivots before
    for (std::size_t i = k - 1; i-- > 0;) {
        if (M[i][i].is_zero()) {
            continue;
        }
        Q sum;
        for (std::size_t j = i + 1; j < n; ++j) {
            sum = sum + M[i][j] * v[j];
        }
        v[i] = -sum / M[i][i];
    }
    return v;
}

/// A solution of M d = t over the rationals (M by rows, cols unknowns), the free unknowns 0; none
/// if the system has none. Gauss-Jordan elimination; a caller that relies on it checks d.
inline std::optional<std::vector<ExactRational>>
exact_solve(const std::vector<std::vector<ExactRational>> &M, const std::vector<ExactRational> &t,
            std::size_t cols) {
    // the augmented rows, reduced column by column
    std::vector<std::vector<ExactRational>> rows(M.size());
    for (std::size_t i = 0; i < M.size(); ++i) {
        rows[i] = M[i];
        rows[i].resize(cols);
        rows[i].push_back(t[i]);
    }
    std::vector<std::pair<std::size_t, std::size_t>> pivots;
    for (std::size_t c = 0; c < cols; ++c) {
        const std::size_t r = pivots.size();
        std::size_t p = r;
        while (p < rows.size() && rows[p][c].is_zero()) {
            ++p;
        }
        if (p == rows.size()) {
            continue;
        }
        // the pivot row scaled to 1 at c, the column cleared in every other row
        std::swap(rows[r], rows[p]);
        const ExactRational pivot = rows[r][c];
        for (ExactRational &a : rows[r]) {
            a = a / pivot;
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const ExactRational f = rows[i][c];
            if (i == r || f.is_zero()) {
                continue;
            }
            for (std::size_t k = 0; k <= cols; ++k) {
                rows[i][k] = rows[i][k] - f * rows[r][k];
            }
        }
        pivots.emplace_back(r, c);
    }
    // consistent only if every row left without a pivot reads 0 = 0
    for (std::size_t i = pivots.size(); i < rows.size(); ++i) {
        if (!rows[i][cols].is_zero()) {
            return std::nullopt;
        }
    }
    std::vector<ExactRational> d(cols);
    for (const auto &[i, c] : pivots) {
        d[c] = rows[i][cols];
    }
    return d;
}


// Exact sums --------------------------------------------------------------------------------------

/// An exact sum of doubles and of products of them, without an allocation.
class ExactSum {
  public:
    /// The sum 0 again.
    void clear() {
        lo_ = kWords;
        hi_ = 0;
        negative_ = false;
    }

    /// Adds x.
    void add(double x) {
        const Parts p = aux_parts(x);
        aux_add(p.negative, {p.mantissa, 0}, p.exponent);
    }

    /// Adds a b.
    void add_product(double a, double b) {
        const Parts p = aux_parts(a), q = aux_parts(b);
        aux_add(p.negative != q.negative, aux_multiply(p.mantissa, q.mantissa),
                p.exponent + q.exponent);
    }

    /// Adds s b, where s is read (sign) and b is any double.
    void add_scaled(const ExactSum &s, double b) {
        const Parts p = aux_parts(b);
        for (int i = s.lo_; i < s.hi_; ++i) {
            aux_add(s.negative_ != p.negative,
                    aux_multiply(std::uint64_t(s.word_[std::size_t(i)]), p.mantissa),
                    32 * i - kBias + p.exponent);
        }
    }

    /// -1, 0 or 1: the sign of the sum. The carries are taken: add_scaled and value read the sum
    /// after it, and only clear() may follow before the next term.
    int sign() {
        // the carries: digits in [0, 2^32), a carry of -1 left for a negative sum
        std::int64_t carry = aux_carry();
        if (carry < 0) {
            negative_ = !negative_;
            for (int i = lo_; i < hi_; ++i) {
                word_[std::size_t(i)] = -word_[std::size_t(i)];
            }
            carry = aux_carry();
        }
        // the zero digits at both ends dropped
        while (lo_ < hi_ && word_[std::size_t(hi_ - 1)] == 0) {
            --hi_;
        }
        while (lo_ < hi_ && word_[std::size_t(lo_)] == 0) {
            ++lo_;
        }
        return lo_ >= hi_ ? 0 : (negative_ ? -1 : 1);
    }

    /// The sum as a fraction in lowest terms.
    ExactRational value() {
        const int s = sign();
        if (s == 0) {
            return {};
        }
        ExactInt::Mag m;
        for (int i = lo_; i < hi_; ++i) {
            m.push_back(std::uint32_t(word_[std::size_t(i)]));
        }
        const ExactInt n(s < 0, std::move(m));
        const std::int64_t e = 32 * std::int64_t(lo_) - kBias;
        return e >= 0 ? ExactRational(n.shl(e), ExactInt(1)) : ExactRational(n, ExactInt::pow2(-e));
    }

  private:
    /// The weight of bit 0 of word 0 is 2^-kBias: below the least product of three doubles, read
    /// from the words of a product of two (add_scaled).
    static constexpr int kBias = 3264;
    static constexpr int kWords = 208;
    std::array<std::int64_t, kWords> word_; ///< the digits, only [lo_, hi_) set
    int lo_ = kWords, hi_ = 0;              ///< the words in use
    bool negative_ = false;                 ///< after sign(): the words are the magnitude

    /// A double as a sign, a mantissa below 2^53 and an exponent.
    struct Parts {
        bool negative;
        std::uint64_t mantissa;
        int exponent;
    };

    /// An unsigned number of 128 bits.
    struct Wide {
        std::uint64_t lo, hi;
    };

    static Parts aux_parts(double x) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &x, sizeof bits);
        const int field = int((bits >> 52) & 0x7ffU);
        const std::uint64_t sig = bits & ((std::uint64_t(1) << 52) - 1);
        return {(bits >> 63) != 0, field == 0 ? sig : sig + (std::uint64_t(1) << 52),
                field == 0 ? -1074 : field - 1075};
    }

    /// a b for a, b below 2^53.
    static Wide aux_multiply(std::uint64_t a, std::uint64_t b) {
        const std::uint64_t a0 = a & 0xffffffffU, a1 = a >> 32, b0 = b & 0xffffffffU, b1 = b >> 32;
        const std::uint64_t low = a0 * b0, mid = a1 * b0 + a0 * b1;
        const std::uint64_t lo = low + (mid << 32);
        return {lo, a1 * b1 + (mid >> 32) + (lo < low ? 1U : 0U)};
    }

    /// Adds (-1)^negative v 2^exponent.
    void aux_add(bool negative, Wide v, int exponent) {
        if ((v.lo | v.hi) == 0) {
            return;
        }
        const int position = exponent + kBias, w = position / 32, shift = position % 32;
        aux_cover(w, w + 5);
        const std::int64_t sign = negative ? -1 : 1;
        const std::array<std::uint64_t, 4> digit{v.lo & 0xffffffffU, v.lo >> 32, v.hi & 0xffffffffU,
                                                 v.hi >> 32};
        // each digit shifted across two words
        for (std::size_t k = 0; k < 4; ++k) {
            const std::uint64_t moved = digit[k] << shift;
            word_[std::size_t(w) + k] += sign * std::int64_t(moved & 0xffffffffU);
            word_[std::size_t(w) + k + 1] += sign * std::int64_t(moved >> 32);
        }
    }

    /// The words [from, to) in use, the new ones 0.
    void aux_cover(int from, int to) {
        if (lo_ >= hi_) {
            lo_ = from;
            hi_ = from;
        }
        for (; lo_ > from; --lo_) {
            word_[std::size_t(lo_ - 1)] = 0;
        }
        for (; hi_ < to; ++hi_) {
            word_[std::size_t(hi_)] = 0;
        }
    }

    /// Takes the carries upward, into new words while one is left; -1 for a negative sum, else 0.
    std::int64_t aux_carry() {
        std::int64_t carry = 0;
        for (int i = lo_; i < hi_ || (carry != 0 && carry != -1); ++i) {
            aux_cover(lo_ < hi_ ? lo_ : i, i + 1);
            const std::int64_t v = word_[std::size_t(i)] + carry;
            const std::int64_t digit = v & std::int64_t(0xffffffff);
            word_[std::size_t(i)] = digit;
            carry = (v - digit) / (std::int64_t(1) << 32);
        }
        return carry;
    }
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
