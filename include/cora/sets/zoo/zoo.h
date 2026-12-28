// zoo - the class of values that several enclosures bound at once
//
//           x = f(a), f(a) in E_1(a) and ... and f(a) in E_q(a), a in [-1, 1]^n
//
// A zoo is one scalar quantity of an interval I, held by several enclosures ("members") at once:
// the interval itself, Taylor models and affine models of its coordinates. Every operation is
// applied to each member with its own arithmetic, and the range is the intersection of the ranges
// of the members, so it is at least as tight as the best of them. A Taylor model is tight where
// terms cancel, an interval where a function is monotone on a wide range. An expression is
// evaluated with Zoo::evaluate.
//
// Syntax:
//           x = Zoo::from_interval(I, methods);
//           x = Zoo::from_interval(I, methods, max_order);
//           x = Zoo::from_interval(I, methods, max_order, eps);
//
// Inputs:
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value)
//           methods - the members, at least one, each at most once (Error::wrong_value):
//             "interval"          the interval
//             "taylm(int)"        a Taylor model, its range by the bounds of its monomials
//             "taylm(bnb)"        by branch and bound
//             "taylm(bnbAdv)"     by branch and bound on re-expanded models
//             "taylm(linQuad)"    by the dominance of the linear and the quadratic part
//             "affine(int)"       a Taylor model of order 1, its range as for "taylm(int)"
//             "affine(bnb)"       as for "taylm(bnb)"
//             "affine(bnbAdv)"    as for "taylm(bnbAdv)"
//           max_order - the degree of the models, at least 1 (Error::wrong_value); default: 6
//           eps - the precision of the bounds that search, positive; default: 1e-3
//
// Outputs:
//           x - one zoo per coordinate of I, over the same n variables
//
// Operators:
//           A + B, A - B, -A, A * B, A / B of zoos, and of a zoo with a number or an interval
//
// See also: cora/sets/taylm/taylm.h, cora/sets/interval/interval.h
//
// References:
//    [1] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zoo/zoo.m
// CORA: contSet/@zoo/uplus.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::sets {
// The zoo -----------------------------------------------------------------------------------------

/// One scalar value held by several enclosures at once; its range is their intersection.
class Zoo {
  public:
    /// One enclosure: the name of its method and the interval or the Taylor model.
    struct Member {
        /// The method, one of the eight names of from_interval.
        std::string method;
        /// The enclosure: an interval of dimension 1 or a Taylor model.
        std::variant<Interval, Taylm> object;
    };

  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<Member> members_; ///< the enclosures, sorted by the names of their methods
    double eps_;                  ///< the precision of the bounds that search

  public:
    // Construction --------------------------------------------------------------------------------

    /// The coordinates of a bounded interval, each held by the named methods.
    static std::vector<Zoo> from_interval(const Interval &I,
                                          const std::vector<std::string> &methods,
                                          int max_order = Taylm::kDefaultMaxOrder,
                                          double eps = Taylm::kDefaultEps);


    /// The names of the methods of the enclosures, sorted.
    std::vector<std::string> methods() const;


    // Basic ---------------------------------------------------------------------------------------

    /// The enclosures, sorted by the names of their methods.
    const std::vector<Member> &members() const noexcept { return members_; }

    /// The precision of the bounds that search ("bnb", "bnbAdv", "linQuad").
    double eps() const noexcept { return eps_; }

    /// The zoo itself.
    Zoo uplus() const { return *this; }

    /// The arccosine of every member; their ranges lie in (-1, 1).
    Zoo acos() const { return apply(tensor::ExprOp::acos); }

    /// The arcsine of every member; their ranges lie in (-1, 1).
    Zoo asin() const { return apply(tensor::ExprOp::asin); }

    /// The arctangent of every member.
    Zoo atan() const { return apply(tensor::ExprOp::atan); }

    /// The cosine of every member.
    Zoo cos() const { return apply(tensor::ExprOp::cos); }

    /// The hyperbolic cosine of every member.
    Zoo cosh() const { return apply(tensor::ExprOp::cosh); }

    /// The exponential of every member.
    Zoo exp() const { return apply(tensor::ExprOp::exp); }

    /// The natural logarithm of every member; their ranges are positive.
    Zoo log() const { return apply(tensor::ExprOp::log); }

    /// The sine of every member.
    Zoo sin() const { return apply(tensor::ExprOp::sin); }

    /// The hyperbolic sine of every member.
    Zoo sinh() const { return apply(tensor::ExprOp::sinh); }

    /// The tangent of every member; their ranges hold no pole.
    Zoo tan() const { return apply(tensor::ExprOp::tan); }

    /// The hyperbolic tangent of every member.
    Zoo tanh() const { return apply(tensor::ExprOp::tanh); }


    // Conversions ---------------------------------------------------------------------------------

    /// The range: the intersection of the ranges of the members, of dimension 1; the whole line
    /// for a zoo without members.
    Interval interval() const;


    // Operations ----------------------------------------------------------------------------------

    /// The elementary function `op` (sin, cos, tan, exp, log, asin, acos, atan and the hyperbolic
    /// ones) of every member.
    Zoo apply(tensor::ExprOp op) const;

    /// The square root of every member; their ranges are positive (an interval may touch 0).
    Zoo sqrt() const;

    /// The value of the expression f on the zoos x, one per variable of f: every member by its own
    /// arithmetic.
    static Zoo evaluate(const tensor::Expr &f, const std::vector<Zoo> &x);

    /// The difference of two zoos: the methods that both have.
    Zoo minus(const Zoo &S) const;

    /// The zoo minus a number.
    Zoo minus(double s) const;

    /// The zoo minus an interval of dimension 1.
    Zoo minus(const Interval &I) const;

    /// The negation of every member.
    Zoo uminus() const;

    /// The sum of two zoos: the methods that both have.
    Zoo plus(const Zoo &S) const;

    /// The sum with a number.
    Zoo plus(double s) const;

    /// The sum with an interval of dimension 1.
    Zoo plus(const Interval &I) const;

    /// The integer power of every member; a negative one is the quotient of 1 and the power.
    Zoo power(int n) const;

    /// The quotient of two zoos: the methods that both have; every range of S excludes 0.
    Zoo rdivide(const Zoo &S) const;

    /// The quotient by a nonzero number.
    Zoo rdivide(double s) const;

    /// The quotient by an interval of dimension 1 without 0.
    Zoo rdivide(const Interval &I) const;

    /// The quotient of a number by a zoo whose ranges exclude 0.
    static Zoo rdivide(double s, const Zoo &S);

    /// The product of two zoos: the methods that both have.
    Zoo times(const Zoo &S) const;

    /// The zoo scaled by a number.
    Zoo times(double s) const;

    /// The product with an interval of dimension 1.
    Zoo times(const Interval &I) const;

  private:
    // Private -------------------------------------------------------------------------------------

    Zoo(std::vector<Member> members, double eps) : members_(std::move(members)), eps_(eps) {}

    /// The range [I] as a zoo with the methods of this one and no dependency.
    Zoo constant_like(const Interval &I) const;

    friend struct ZooMaker; // builds the results of the operations (private/priv_members.h)
};


// Operators ---------------------------------------------------------------------------------------

/// The sum of two zoos.
Zoo operator+(const Zoo &a, const Zoo &b);

/// The difference of two zoos.
Zoo operator-(const Zoo &a, const Zoo &b);

/// The negated zoo.
Zoo operator-(const Zoo &a);

/// The product of two zoos.
Zoo operator*(const Zoo &a, const Zoo &b);

/// The zoo scaled by a number.
Zoo operator*(double s, const Zoo &a);

/// The quotient of two zoos.
Zoo operator/(const Zoo &a, const Zoo &b);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
