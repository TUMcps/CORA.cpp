// prob_zonotope - the class of probabilistic zonotopes
//
//           P = {N(mu, Sigma) | mu in Z}
//
// A Gaussian of uncertain mean: the zonotope Z of the possible means and the covariance Sigma
// (n, n) of the Gaussian part, which the probabilistic generators g (q, n), one per row, give as
// Sigma = g' g [1, Def. 4, Prop. 1]. It is no set of points but a family of Gaussian laws; each
// operation acts on the means and on the covariance. gamma is the m of the m-sigma confidence set
// zonotope(m), at which the conversions cut the Gaussian off. One zonotope, not a batch, of
// dimension n >= 1. Immutable: every operation returns a new object.
//
// Syntax:
//           ProbZonotope P(Z, g);
//           ProbZonotope P(Z, g, gamma);
//           ProbZonotope P = ProbZonotope::from_covariance(Z, Sigma);
//           ProbZonotope P = ProbZonotope::from_covariance(Z, Sigma, gamma);
//
// Inputs:
//           Z - the zonotope of the possible means, of dimension n, not a batch
//           g - probabilistic generators (q, n), one per row, finite
//           Sigma - covariance (n, n), symmetric and positive semidefinite
//           gamma - the m of the m-sigma bound of the conversions, finite and nonnegative;
//             optional, default 2
//
// Outputs:
//           P - the probabilistic zonotope of the means Z and the covariance g' g, or Sigma
//
// Operators:
//           P + P2, P + Z, Z + P, P + v, v + P (plus), M * P and s * P (linear_map)
//
// See also: cora/sets/zonotope/zonotope.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@probZonotope/probZonotope.m
// CORA: contSet/@probZonotope/center.m
// CORA: contSet/@probZonotope/dim.m
// CORA: contSet/@probZonotope/mean.m
// CORA: contSet/@probZonotope/sigma.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class Polytope;

/// A probabilistic zonotope: the Gaussian laws N(mu, Sigma) of a covariance Sigma, one for every
/// mean mu of a zonotope.
class ProbZonotope {
  private:
    // Data ----------------------------------------------------------------------------------------

    Zonotope Z_;   ///< the zonotope of the possible means, of dimension n
    Tensor Sigma_; ///< the covariance (n, n), symmetric and positive semidefinite
    double gamma_; ///< the m of the m-sigma bound of the conversions

  public:
    /// The default m of the m-sigma bound: 2.
    static constexpr double kDefaultGamma = 2.0;


    // Construction --------------------------------------------------------------------------------

    /// The probabilistic zonotope of the means Z and the probabilistic generators g (q, n), one per
    /// row: the covariance g' g; gamma is the m of the m-sigma bound.
    ProbZonotope(const Zonotope &Z, const Tensor &g, double gamma = kDefaultGamma);

    /// The probabilistic zonotope of the means Z and the covariance Sigma (n, n), symmetric and
    /// positive semidefinite.
    static ProbZonotope from_covariance(const Zonotope &Z, const Tensor &Sigma,
                                        double gamma = kDefaultGamma);


    // Basic ---------------------------------------------------------------------------------------

    /// The center (n) of the zonotope of the means.
    const Tensor &center() const noexcept { return Z_.center(); }

    /// The dimension n.
    int64_t dim() const { return Z_.dim(); }

    /// The m of the m-sigma bound at which the conversions cut the Gaussian off.
    double gamma() const noexcept { return gamma_; }

    /// The zonotope of the possible means.
    const Zonotope &mean() const noexcept { return Z_; }

    /// The covariance Sigma (n, n) of the Gaussian part.
    const Tensor &sigma() const noexcept { return Sigma_; }


    // Conversions ---------------------------------------------------------------------------------

    /// The interval hull of the confidence set zonotope(m), m default gamma: every law puts at
    /// least erf(m / sqrt(2))^n on it.
    Interval interval(std::optional<double> m = std::nullopt) const;

    /// The polytope of the zonotope of the means; the covariance plays no part.
    Polytope polytope() const;

    /// The m-sigma confidence set: the zonotope of the means plus m times the probabilistic
    /// generators (generators()); m default gamma.
    Zonotope zonotope(std::optional<double> m = std::nullopt) const;


    // Operations ----------------------------------------------------------------------------------

    /// |c| and |G| of the zonotope of the means entrywise, the covariance kept; not the law of |X|.
    ProbZonotope abs() const;

    /// The block that operator<< prints: the zonotope of the means, the covariance and gamma.
    std::string display() const;

    /// The fields, for display, to_json and print: the means Z, the covariance Sigma and gamma.
    Record record() const;

    /// The probabilistic zonotope of this one and its image under exp(Ar), shifted by Rtrans (n):
    /// the means enlarged by enclose(0, (exp(Ar) - I) zonotope() + Rtrans).
    ProbZonotope enclose(const Tensor &Ar) const;

    /// The same, the image shifted by Rtrans (n).
    ProbZonotope enclose(const Tensor &Ar, const Tensor &Rtrans) const;

    /// The largest density of the laws at the points of a 20 x 20 grid over the box of zonotope(m)
    /// in the dimensions dims (two, 0-based): the coordinates X, Y and the values P, (20, 20) each.
    std::tuple<Tensor, Tensor, Tensor>
    enclosing_probability(double m, const std::vector<int64_t> &dims) const;

    /// A random probabilistic zonotope: its means the point center, the probabilistic generators
    /// those of Zonotope::generate_random with the same arguments.
    static ProbZonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                        const std::optional<Tensor> &center = std::nullopt,
                                        std::optional<int64_t> nr_generators = std::nullopt,
                                        const std::string &distribution = "uniform");

    /// The n probabilistic generators (n, n), one per row: sqrt(w_i) v_i of the eigenpairs of
    /// Sigma, so that their product G' G is Sigma.
    Tensor generators() const;

    /// M * P for a matrix M (m, n): the means map by M, the covariance to M Sigma M'.
    ProbZonotope linear_map(const Tensor &M) const;

    /// The value of every Gaussian density of the laws on its m-sigma ellipsoid,
    /// exp(-m^2 / 2) / sqrt((2 pi)^n det(Sigma)); inf for a singular covariance.
    double max_density(double m) const;

    /// The sum with another probabilistic zonotope: the means add as zonotopes, the covariances
    /// as matrices (the sum of independent Gaussians).
    ProbZonotope plus(const ProbZonotope &P2) const;

    /// The sum with a zonotope of means, the covariance kept.
    ProbZonotope plus(const Zonotope &Z2) const;

    /// The means translated by the point v (n).
    ProbZonotope plus(const Tensor &v) const;

    /// The projection onto the dimensions dims (0-based, in that order): the means and the rows
    /// and columns of the covariance.
    ProbZonotope project(const std::vector<int64_t> &dims) const;

    /// The pyramid value of a polytope Q: the sum over the levels m_array (descending) of the
    /// density steps times the volume of zonotope(m_i) and Q (not a bound of the probability).
    double pyramid(const std::vector<double> &m_array, const Polytope &Q) const;

    /// num_samples random points (num_samples, n): a mean drawn from the zonotope by its type
    /// ("standard" or "extreme") plus a sample of N(0, Sigma).
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;

    /// The same from a fresh Rng(kSeed); one standard point by default.
    Tensor rand_point(int64_t num_samples = 1, const std::string &type = "standard") const;

    /// The probabilistic zonotope with the zonotope of its means reduced to the order (Girard's
    /// method), the covariance kept.
    ProbZonotope reduce(int order = 1) const;

    /// Whether the probabilistic zonotope is of the class `type`: "probZonotope" always;
    /// "emptySet", "hyperplane" and "fullspace" never; other types are refused.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The largest sup-norm |x|_inf of a point of the confidence set zonotope(m), m default gamma.
    double sup_norm(std::optional<double> m = std::nullopt) const;

    /// The vertices (p, n) of the zonotope of the means, one per row.
    Tensor vertices() const;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The parts as they are, without the checks of the constructor.
    struct Unchecked {};

    /// The probabilistic zonotope of the means Z, the covariance Sigma and gamma, unchecked.
    ProbZonotope(Unchecked, Zonotope Z, Tensor Sigma, double gamma);
};


// Operators ---------------------------------------------------------------------------------------

/// The sum of two independent probabilistic zonotopes (plus).
ProbZonotope operator+(const ProbZonotope &P, const ProbZonotope &P2);

/// The sum of a probabilistic zonotope and a zonotope of means.
ProbZonotope operator+(const ProbZonotope &P, const Zonotope &Z);

/// The sum of a zonotope of means and a probabilistic zonotope.
ProbZonotope operator+(const Zonotope &Z, const ProbZonotope &P);

/// The probabilistic zonotope translated by the point v.
ProbZonotope operator+(const ProbZonotope &P, const Tensor &v);

/// The point v plus the probabilistic zonotope.
ProbZonotope operator+(const Tensor &v, const ProbZonotope &P);

/// The image M * P under the matrix M.
ProbZonotope operator*(const Tensor &M, const ProbZonotope &P);

/// The image s * P under scaling by the number s: the covariance scales by s^2.
ProbZonotope operator*(double s, const ProbZonotope &P);

/// Prints the block of the probabilistic zonotope (display), plain off a terminal.
std::ostream &operator<<(std::ostream &out, const ProbZonotope &P);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
