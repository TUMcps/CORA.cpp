// docstrings - the Python docstrings of the bindings, the comments of the headers (generated)
//
// Written by scripts/gen_docstrings.py from the comments above the declarations in include/: edit
// the comment there and run the script, never this file. The constants are named <Class>_<name>;
// the second overload of a name ends in _2, and a constructor is named as the class.
//
// See also: scripts/gen_docstrings.py, src/global/python/bindings/bindings.h

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::docs {

// AffineSolution
inline constexpr const char *AffineSolution =
    "The solution of one step with a constant input (CORA's Htp, Pu, Hti, C_state, C_input): "
    "the set at the end, the part of the input, the enclosure of the step and the two "
    "curvatures.";

// AffineSolution_constant
inline constexpr const char *AffineSolution_constant = "The constant part of the input solution.";

// AffineSolution_input_curvature
inline constexpr const char *AffineSolution_input_curvature = "The curvature error of the input.";

// AffineSolution_state_curvature
inline constexpr const char *AffineSolution_state_curvature = "The curvature error of the state.";

// AffineSolution_time_interval
inline constexpr const char *AffineSolution_time_interval = "The solution over the step.";

// AffineSolution_time_point
inline constexpr const char *AffineSolution_time_point = "The solution at the end of the step.";

// Agent
inline constexpr const char *Agent =
    "The agent: an actor, its critics and a replay buffer, trained by DDPG or TD3.";

// Agent_act
inline constexpr const char *Agent_act =
    "The actions (N, m) of the actor at the observations (N, n): no noise, no graph.";

// Agent_act_set
inline constexpr const char *Agent_act_set =
    "The action sets of the actor over the noise ball of the observations: center (N, m) and "
    "generators (N, q, m), q the generators of the buffer (the actor's, with its errors).";

// Agent_actor_network
inline constexpr const char *Agent_actor_network =
    "The actor's network, trained, detached, as a NeuralNetwork (dtype and device as they "
    "are).";

// Agent_buffer
inline constexpr const char *Agent_buffer = "The replay buffer of the agent.";

// Agent_explore
inline constexpr const char *Agent_explore =
    "The action that is executed while training: the actor's action at the observation "
    "(attacked, for an adversarial actor), plus `factor` times the noise `e` (N, m), clamped "
    "to [-1, 1] if the actor's last layer has an activation.";

// Agent_load
inline constexpr const char *Agent_load =
    "The agent of a file of save, a DdpgAgent or a Td3Agent, on `device` (empty: the saved "
    "one): it acts as the saved one did and trains on from where it stopped.";

// Agent_next_exploration
inline constexpr const char *Agent_next_exploration =
    "The noise of the exploration, advanced one step per call (CORA's "
    "aux_getExplorationNoise).";

// Agent_num_critics
inline constexpr const char *Agent_num_critics = "The number of critics.";

// Agent_observe
inline constexpr const char *Agent_observe =
    "Stores a transition: for a set-based critic its action's generators are those of the "
    "actor's set at the state, whatever the executed action.";

// Agent_ready
inline constexpr const char *Agent_ready =
    "Whether the buffer has a batch (CORA starts to train once it has batch_size "
    "transitions).";

// Agent_save
inline constexpr const char *Agent_save =
    "Saves the agent to one file (torch's archive format): the networks, their targets and "
    "optimizers, the options, the generators and the count of updates; the replay buffer's "
    "rows only with `with_buffer` (train() starts from an empty buffer anyway).";

// Agent_target_values
inline constexpr const char *Agent_target_values =
    "The temporal-difference targets (B, 1) of a batch with the target networks.";

// Agent_train
inline constexpr const char *Agent_train =
    "The loop of CORA's train: `episodes` episodes of the environment, an update after every "
    "step once the buffer has a batch.";

// Agent_update
inline constexpr const char *Agent_update =
    "One step on a batch from the buffer: the critics, then the actor, then the targets.";

// Capsule
inline constexpr const char *Capsule =
    "The capsule {c + g s + r b | |s| <= 1, |b|_2 <= 1}: a segment thickened by a ball.";

// Capsule_Capsule_3
inline constexpr const char *Capsule_Capsule_3 =
    "The capsule of the center c, the generator g and the radius r (per batch member).";

// Capsule_Capsule_5
inline constexpr const char *Capsule_Capsule_5 =
    "The capsule that holds a box (CORA's interval.capsule): the segment runs along a widest "
    "edge through the center and the ball covers the half-widths of the other edges.";

// Capsule_Capsule_6
inline constexpr const char *Capsule_Capsule_6 =
    "The capsule that holds a zonotope (CORA's zonotope.capsule): the box of the zonotope in "
    "the basis of the left singular vectors of [-G, G], as a capsule, rotated back. Not a "
    "batch.";

// Capsule_ball_radius
inline constexpr const char *Capsule_ball_radius =
    "The radius of a ball around the center that holds the capsule (CORA's radius): |g| + r, "
    "as (...).";

// Capsule_c
inline constexpr const char *Capsule_c =
    "The stored center c (..., n), generator g (..., n) and radius r (...); the data of an "
    "empty member is not read.";

// Capsule_contains_2
inline constexpr const char *Capsule_contains_2 =
    "Whether the capsule contains each point p, by the method.";

// Capsule_convex_hull
inline constexpr const char *Capsule_convex_hull =
    "A capsule that encloses this one and S (CORA's convHull_ of two capsules): the axis runs "
    "between the two centers, and the radius is the larger of |g| + r. The hull with an empty "
    "capsule is the other one (CORA returns nothing there).";

// Capsule_ellipsoid
inline constexpr const char *Capsule_ellipsoid =
    "The ellipsoid of the capsule without a generator (CORA's ellipsoid, method \"exact\"); a "
    "generator needs the union of two ellipsoids, Error::no_exact_alg (\"exact\") or "
    "Error::not_supported (\"outer\", \"inner\"). The empty capsule gives the empty ellipsoid.";

// Capsule_empty
inline constexpr const char *Capsule_empty =
    "The empty capsule of n >= 0 dimensions (CORA's capsule.empty): flagged in empty_mask(), "
    "with the center and generator 0 (n) and the radius 0 (CORA's has a center without "
    "columns).";

// Capsule_enclose_points
inline constexpr const char *Capsule_enclose_points =
    "A capsule that contains the points (..., N, n) (CORA's enclosePoints): the mean as "
    "center, the generator to the farthest point, the largest distance from the segment as "
    "radius.";

// Capsule_generate_random
inline constexpr const char *Capsule_generate_random =
    "A random capsule, as CORA's generateRandom: dimension (default that of center, else "
    "1..10), center (default 5 N(0, 1)), radius (default U[0, 5]); the generator is U[0, "
    "1]^n.";

// Capsule_generator
inline constexpr const char *Capsule_generator = "The generator g (..., n) of the segment.";

// Capsule_is_empty
inline constexpr const char *Capsule_is_empty =
    "Whether the capsule is empty (flagged in empty_mask()); for a batch, whether every "
    "member is.";

// Capsule_is_intersecting_2
inline constexpr const char *Capsule_is_intersecting_2 =
    "Whether the capsule intersects each point p, by the method.";

// Capsule_isequal
inline constexpr const char *Capsule_isequal =
    "Whether the capsule equals S: the centers, generators and radii agree as within_tol, or "
    "both are empty; a different dimension is false. For a batch, whether every member does. "
    "tol default: the repository tolerance.";

// Capsule_isnan
inline constexpr const char *Capsule_isnan =
    "Always false: a capsule holds numbers (CORA's isnan).";

// Capsule_origin
inline constexpr const char *Capsule_origin =
    "The capsule that is the origin of R^n, n >= 1 (CORA's capsule.origin).";

// Capsule_plus
inline constexpr const char *Capsule_plus =
    "The Minkowski sum with a capsule (CORA's plus): the centers add, the longer generator "
    "stays and the length of the shorter one joins the radius; with a vector the center "
    "shifts; with a box or a zonotope the center shifts by that of its box and the radius "
    "grows by the box's.";

// Capsule_polytope
inline constexpr const char *Capsule_polytope =
    "The polytope of the capsule (CORA's polytope): exact for a segment or a point, in one "
    "dimension, else method \"outer\" encloses it by the box in the basis of the generator "
    "(\"exact\": Error::no_exact_alg, \"inner\": Error::not_supported).";

// Capsule_r
inline constexpr const char *Capsule_r = "The radius r (...) of the ball.";

// Capsule_rand_point
inline constexpr const char *Capsule_rand_point =
    "N random points (..., N, n): type \"standard\" (default of rand_point) draws a point of "
    "the axis plus a point of the ball; \"extreme\" the point of the boundary in a random "
    "direction.";

// Capsule_representsa
inline constexpr const char *Capsule_representsa =
    "Whether the capsule is a set of the class `type` (CORA's representsa_, the types it "
    "answers without a conversion), up to tol. Not a batch.";

// Capsule_volume
inline constexpr const char *Capsule_volume =
    "The volume (...): the ball of radius r plus the cylinder of length 2 |g| and radius r "
    "over the (n-1)-ball; 0 for the empty capsule.";

// Capsule_zonotope
inline constexpr const char *Capsule_zonotope =
    "A zonotope that contains the capsule (CORA's zonotope): the segment plus the box around "
    "the ball, with n axis generators where CORA uses 5 n - 1 (docs/cora-differences.md).";

// ConPolyZono
inline constexpr const char *ConPolyZono =
    "The constrained polynomial zonotope {c + G x^E + GI y | A x^R = b}: a polynomial "
    "zonotope cut by polynomial equalities.";

// ConPolyZono_A
inline constexpr const char *ConPolyZono_A = "The matrix A of the constraints A x^R = b.";

// ConPolyZono_ConPolyZono
inline constexpr const char *ConPolyZono_ConPolyZono =
    "The set of the center c (n), the dependent generator rows G (h, n) with the exponents E, "
    "the constraint rows A (m, q), b (m) with the monomial exponents EC, the independent "
    "generator rows GI (r, n) and the identifiers id (p) of the factors, kept as given.";

// ConPolyZono_ConPolyZono_2
inline constexpr const char *ConPolyZono_ConPolyZono_2 =
    "The polynomial zonotope poly constrained by cons (on the dependent factors of poly).";

// ConPolyZono_ConPolyZono_3
inline constexpr const char *ConPolyZono_ConPolyZono_3 =
    "A zonotope (its generators dependent, identity exponents), a polynomial zonotope (no "
    "constraint), a constrained zonotope (its rows A x = b on the identity monomials) and a "
    "box (through its zonotope, a generator per side), as CORA's conPolyZono(S).";

// ConPolyZono_ConPolyZono_4
inline constexpr const char *ConPolyZono_ConPolyZono_4 =
    "The constrained polynomial zonotope of a polynomial zonotope, without constraints.";

// ConPolyZono_ConPolyZono_5
inline constexpr const char *ConPolyZono_ConPolyZono_5 =
    "The constrained polynomial zonotope of a constrained zonotope.";

// ConPolyZono_ConPolyZono_6
inline constexpr const char *ConPolyZono_ConPolyZono_6 =
    "The constrained polynomial zonotope of a box.";

// ConPolyZono_b
inline constexpr const char *ConPolyZono_b = "The offset b of the constraints A x^R = b.";

// ConPolyZono_c
inline constexpr const char *ConPolyZono_c = "CORA's fields c, G, E, GI, id, A, b and EC.";

// ConPolyZono_cart_prod
inline constexpr const char *ConPolyZono_cart_prod =
    "The Cartesian product, each set on its own factors (CORA's cartProd).";

// ConPolyZono_compact
inline constexpr const char *ConPolyZono_compact =
    "The generators of equal exponents merged, then the monomials, then the factors no block "
    "reads dropped (CORA's compact_ \"all\", CORALean's order); tol is checked and unused.";

// ConPolyZono_constraints
inline constexpr const char *ConPolyZono_constraints =
    "The polynomial equality constraints of the set.";

// ConPolyZono_convex_hull
inline constexpr const char *ConPolyZono_convex_hull =
    "The convex hull (CORA's convHull_): n + 1 weighted copies of the linear combination, the "
    "weights summing to one; the independent generators are made dependent first.";

// ConPolyZono_dependent
inline constexpr const char *ConPolyZono_dependent =
    "The independent generators as dependent ones on new factors (CORALean's dependent).";

// ConPolyZono_empty
inline constexpr const char *ConPolyZono_empty =
    "The empty set of dimension n, as a constrained polynomial zonotope.";

// ConPolyZono_exact_plus
inline constexpr const char *ConPolyZono_exact_plus =
    "The sum over the same factors (CORA's exactPlus): both sets have the identifiers of this "
    "one and the same constraint; the generators join.";

// ConPolyZono_get_subset
inline constexpr const char *ConPolyZono_get_subset =
    "The set at the factor id restricted to val, a sub-box of [-1, 1]: the factor becomes "
    "center + radius * a in the generators and in the rows (CORA's getSubset).";

// ConPolyZono_intersect
inline constexpr const char *ConPolyZono_intersect =
    "The intersection (CORA's and_): the independent generators become dependent, and the "
    "rows G1 a1 - G2 a2 = c2 - c1 pin the two points together (CORALean's intersection).";

// ConPolyZono_isequal
inline constexpr const char *ConPolyZono_isequal =
    "Whether the stored data agree within tol, field by field (CORA's isequal at tol 0).";

// ConPolyZono_linear_combination
inline constexpr const char *ConPolyZono_linear_combination =
    "The points (1 - t)/2 x + (1 + t)/2 y, x in this set, y in S (CORA's linComb).";

// ConPolyZono_linear_map
inline constexpr const char *ConPolyZono_linear_map =
    "M * cPZ for a matrix M (k, n): exact, the constraint stays.";

// ConPolyZono_origin
inline constexpr const char *ConPolyZono_origin =
    "The set {0} and the empty set (the row 0 = 1) of n dimensions.";

// ConPolyZono_plus
inline constexpr const char *ConPolyZono_plus =
    "The Minkowski sum: with a constrained polynomial zonotope its factors and constraint "
    "join on blocks; a zonotope or a point (n) joins the independent part (CORA's plus).";

// ConPolyZono_poly_part
inline constexpr const char *ConPolyZono_poly_part =
    "The parts: the polynomial zonotope and the constraint.";

// ConPolyZono_poly_zonotope
inline constexpr const char *ConPolyZono_poly_zonotope =
    "The set without its constraint (CORALean's polyZonotope, a superset).";

// ConPolyZono_reduce
inline constexpr const char *ConPolyZono_reduce =
    "At most order * n generators (CORA's reduce \"girard\"): compact, then the generators of "
    "the two blocks ranked by ||g||_1 - ||g||_inf; the (order - 1) n first stay, the rest is "
    "a box.";

// ConPolyZono_representsa
inline constexpr const char *ConPolyZono_representsa =
    "Whether the set is a point (type \"point\": no generator in either block) or empty (type "
    "\"emptySet\": only the row 0 = 1 of no monomial is recognized); other types are not "
    "supported.";

// ConPolyZono_split
inline constexpr const char *ConPolyZono_split =
    "The halves of the box I (default: interval()) along coordinate dim, each intersected "
    "with the set (CORA's split at one dimension).";

// ConPolyZono_split_dep_factor
inline constexpr const char *ConPolyZono_split_dep_factor =
    "The halves a in [-1, 0] and [0, 1] of the factor id (CORA's splitDepFactor).";

// ConPolyZono_split_longest_gen
inline constexpr const char *ConPolyZono_split_longest_gen =
    "The halves along the factor of the largest summed squared length (CORA's "
    "splitLongestGen); a set without factors twice.";

// ConPolyZono_zonotope
inline constexpr const char *ConPolyZono_zonotope =
    "A zonotope that holds the set: the dependent and the independent generators side by "
    "side, the constraint dropped (CORALean's zonotope).";

// ConZonotope
inline constexpr const char *ConZonotope =
    "The constrained zonotope {c + G b | |b|_inf <= 1, A b = b'}: a zonotope cut by linear "
    "equalities.";

// ConZonotope_A
inline constexpr const char *ConZonotope_A = "The equality matrix A of the constraints A x = b.";

// ConZonotope_ConZonotope_2
inline constexpr const char *ConZonotope_ConZonotope_2 =
    "The constrained zonotope of the center c, the generators G and the constraints A x = b.";

// ConZonotope_ConZonotope_3
inline constexpr const char *ConZonotope_ConZonotope_3 =
    "The set c + G x of the factors x in the unit box and in the polytope F = {x | A x = b} "
    "(CORALean's coefficient polytope): equalities only, of the batch shape of c.";

// ConZonotope_ConZonotope_4
inline constexpr const char *ConZonotope_ConZonotope_4 =
    "A zonotope or a box as a constrained zonotope without constraints (CORA's conversions).";

// ConZonotope_ConZonotope_6
inline constexpr const char *ConZonotope_ConZonotope_6 =
    "The constrained zonotope that holds a zonotope bundle.";

// ConZonotope_ConZonotope_7
inline constexpr const char *ConZonotope_ConZonotope_7 = "The constrained zonotope of a box.";

// ConZonotope_approximate_bounds
inline constexpr const char *ConZonotope_approximate_bounds =
    "Bounds of the set c + G x + [-dr, dr], |x|_inf <= 1, A x <= b, for a batch (c (..., n), "
    "G (..., m, n), A (..., p, q), b (..., p), dr (..., n)); the first num_union_const rows "
    "of A x <= b are a union, the rest an intersection (method \"fourier-motzkin\").";

// ConZonotope_b
inline constexpr const char *ConZonotope_b = "The equality offset b of the constraints A x = b.";

// ConZonotope_c
inline constexpr const char *ConZonotope_c =
    "The stored center c (..., n), generator rows G (..., m, n), constraint matrix A (..., p, "
    "m) and offset b (..., p); A and b are the equalities of the factor polytope.";

// ConZonotope_cart_prod
inline constexpr const char *ConZonotope_cart_prod =
    "The Cartesian product with a constrained zonotope, a zonotope, a box or a point (n2): "
    "exact; centers stack, generators and constraints sit on the block diagonal.";

// ConZonotope_compact
inline constexpr const char *ConZonotope_compact =
    "Without the constraint rows 0 = 0 and the generators that are zero and appear in no "
    "constraint (method \"zeros\", \"all\"); \"aligned\" leaves the set as it is. Only exact zeros "
    "count; tol is checked.";

// ConZonotope_con_intersect
inline constexpr const char *ConZonotope_con_intersect =
    "The points of this set whose image under M (n2, n) is in cz2 (CORA's conIntersect): "
    "exact.";

// ConZonotope_contains
inline constexpr const char *ConZonotope_contains =
    "Whether the set contains the points p (..., n), a zonotope or a box, up to tol in the "
    "norm of the set (a linear program per point). Not a batch.";

// ConZonotope_convex_hull
inline constexpr const char *ConZonotope_convex_hull =
    "The convex hull with a constrained zonotope, a zonotope, a box or a point (n) (CORA's "
    "convHull_): exact. method \"exact\" and \"exact:Raghuraman\" (default) or "
    "\"exact:Kochdumper\".";

// ConZonotope_cubic_map
inline constexpr const char *ConZonotope_cubic_map =
    "An enclosure of {(x' T_i x) x | x in cz}: T[i][k] are the (n, n) matrices of output i, "
    "ind[i] lists the k that enter it (empty: all). Not a batch if there are constraints.";

// ConZonotope_cubic_map_2
inline constexpr const char *ConZonotope_cubic_map_2 =
    "An enclosure of {(x1' T_i x2) x3 | x1 in cz, x2 in cz2, x3 in cz3}, with z_i as above.";

// ConZonotope_empty
inline constexpr const char *ConZonotope_empty =
    "The empty set of n dimensions (CORA's conZonotope.empty): no generators and the "
    "constraint 0 = 1, so that every operation on it stays an enclosure (CORA's has a center "
    "without columns, which and_ and cartProd_ mishandle; docs/cora-differences.md).";

// ConZonotope_enclose_2
inline constexpr const char *ConZonotope_enclose_2 =
    "The set that encloses this one and its image M S + the set S (CORA's enclose).";

// ConZonotope_from_matrix
inline constexpr const char *ConZonotope_from_matrix =
    "CORA's legacy forms conZonotope(Z) and conZonotope(Z, A, b): Z = [c G] (..., n, 1 + m), "
    "b (..., p); no constraints if A and b are not given.";

// ConZonotope_generate_random
inline constexpr const char *ConZonotope_generate_random =
    "A random set (CORA's generateRandom): dimension (default that of center, else 1..10), "
    "center, nr_generators (default 2 n) and nr_constraints (default random); a random point "
    "of the box satisfies the constraints.";

// ConZonotope_generators
inline constexpr const char *ConZonotope_generators =
    "The generators G (batch..., h, n), one per row.";

// ConZonotope_intersect
inline constexpr const char *ConZonotope_intersect =
    "The intersection with a constrained zonotope, a zonotope or a box (CORA's and_): exact; "
    "the factors of both stay and one equality per dimension makes the points agree. Without "
    "zero rows and generators (compact).";

// ConZonotope_intersect_strip
inline constexpr const char *ConZonotope_intersect_strip =
    "The intersection with the strips |C x - y| <= phi, exact for a gain L (n, k) that is "
    "given or chosen by the method (\"normGen\" by default, \"alamo-FRad\", \"bravo\", "
    "\"wang-FRad\").";

// ConZonotope_is_bounded
inline constexpr const char *ConZonotope_is_bounded =
    "Always true: the generators are bounded by the unit box.";

// ConZonotope_is_full_dim
inline constexpr const char *ConZonotope_is_full_dim =
    "Whether the set has a nonempty interior: the generators, restricted to the directions "
    "the constraints and the box leave free, span the space (up to tol). The second form also "
    "gives a basis of the span.";

// ConZonotope_is_full_dim_subspace
inline constexpr const char *ConZonotope_is_full_dim_subspace =
    "Whether the set lies in a lower-dimensional subspace, and a basis of the span if so.";

// ConZonotope_is_intersecting
inline constexpr const char *ConZonotope_is_intersecting =
    "Whether the set and a constrained zonotope, a zonotope, a box or points (..., n) "
    "intersect: method \"exact\" (a linear program) or \"approx\" (the boxes overlap). Not a "
    "batch.";

// ConZonotope_isequal
inline constexpr const char *ConZonotope_isequal =
    "Whether the set equals a constrained zonotope, a zonotope or a box (CORA's isequal): the "
    "same data up to the order of the factors, else the vertices of each lie in the other. "
    "Not a batch. tol default: the repository tolerance (CORA's own is 1e-12).";

// ConZonotope_mink_diff
inline constexpr const char *ConZonotope_mink_diff =
    "The set shifted by -p for a point p, as the Minkowski difference.";

// ConZonotope_origin
inline constexpr const char *ConZonotope_origin =
    "The origin {0} in n dimensions (no generators, no constraints), n >= 1.";

// ConZonotope_plus
inline constexpr const char *ConZonotope_plus =
    "The Minkowski sum with a constrained zonotope, a zonotope, a box or a point v (..., n) "
    "(CORA's plus): exact; centers add, generators join, constraints on the block diagonal.";

// ConZonotope_polytope
inline constexpr const char *ConZonotope_polytope =
    "The same set in halfspace form (CORA's polytope): the facets of the zonotope [c; -b], "
    "[G; A], cut at 0 in the last coordinates. Not a batch.";

// ConZonotope_quad_map
inline constexpr const char *ConZonotope_quad_map =
    "An enclosure of {(x' Q_i x)_i | x in cz}: Q[i] are the (n, n) matrices of the outputs. "
    "The linear terms keep the constraints, the squares and the mixed terms are new free "
    "factors; a constrained set is rescaled first (\"iter\").";

// ConZonotope_quad_map_2
inline constexpr const char *ConZonotope_quad_map_2 =
    "An enclosure of {(x1' Q_i x2)_i | x1 in cz, x2 in cz2}.";

// ConZonotope_rand_point
inline constexpr const char *ConZonotope_rand_point =
    "N random points as rows (N, n): type \"standard\" is a random convex combination of the "
    "candidate vertices (the set's zonotope formula without constraints), \"extreme\" the "
    "support point in a random direction. Not a batch with constraints.";

// ConZonotope_reduce
inline constexpr const char *ConZonotope_reduce =
    "A set that encloses this one with at most about order * n generators (CORA's reduce with "
    "\"girard\") by Girard's rule on the lifted zonotope [G; A]. Not a batch.";

// ConZonotope_representsa
inline constexpr const char *ConZonotope_representsa =
    "Whether the set is also a set of the CORA type (\"origin\", \"point\", \"interval\", "
    "\"zonotope\", \"emptySet\", ...); the converted set is not returned. Not a batch.";

// ConZonotope_rescale
inline constexpr const char *ConZonotope_rescale =
    "The same set with every factor scaled to the range it takes (CORA's rescale): method "
    "\"exact\" (a linear program per bound) or \"iter\" (interval arithmetic). Not a batch.";

// ConZonotope_split
inline constexpr const char *ConZonotope_split =
    "The two halves of the set cut at the center of coordinate N (0-based) of its box (CORA's "
    "split(cZ, N)): the intersections with the halves of the box; and the list for every "
    "coordinate (split(cZ)). They cover the set. Not a batch.";

// ConZonotope_split_2
inline constexpr const char *ConZonotope_split_2 =
    "The two constrained zonotopes that halve it along the factor of largest length.";

// ConZonotope_unite
inline constexpr const char *ConZonotope_unite =
    "A constrained zonotope without constraints that encloses the union with the sets (CORA's "
    "or, \"linprog\"): the iterative union, rescaled by a linear program. Not a batch.";

// ConZonotope_zono_bundle
inline constexpr const char *ConZonotope_zono_bundle =
    "The same set as a bundle of zonotopes (CORA's zonoBundle): the factors solved from the "
    "constraints are bounded by the slabs of the box, one zonotope per factor. Not a batch.";

// ConZonotope_zonotope
inline constexpr const char *ConZonotope_zonotope =
    "A zonotope that contains the set (CORA's zonotope): method \"nullSpace\" (default) takes "
    "the range of the free factors (linear programs), \"reduce\" reduces the lifted set "
    "(Girard). An empty set is Error::empty_set. Not a batch.";

// ConformCheck
inline constexpr const char *ConformCheck =
    "What isconform returns: whether every measurement lies in its reachable output set, the "
    "deviations (M, S, K, p) and the flags (M, S, K), 1 inside (NaN measurements count as "
    "inside).";

// ConformCheck_conform
inline constexpr const char *ConformCheck_conform = "Whether the system conforms.";

// ConformCheck_deviations
inline constexpr const char *ConformCheck_deviations =
    "The deviations of the test cases from the reachable sets.";

// ConformCheck_inside
inline constexpr const char *ConformCheck_inside =
    "Whether each test case lies inside the reachable sets.";

// ConformResult
inline constexpr const char *ConformResult =
    "What conform returns: the conformant sets, the cost (with the gradient of the optimal "
    "value on torch), the scaling factors, the deviations y - y_nom (M, S, K, p) of the new "
    "centers, whether a solution exists, and the outliers.";

// ConformResult_cost
inline constexpr const char *ConformResult_cost = "The cost of the solution.";

// ConformResult_deviations
inline constexpr const char *ConformResult_deviations =
    "The deviations y - y_nom (M, S, K, p) of the new centers.";

// ConformResult_feasible
inline constexpr const char *ConformResult_feasible = "Whether a solution exists.";

// ConformResult_outliers
inline constexpr const char *ConformResult_outliers = "the test cases left outside (num_outliers)";

// ConformResult_scaling
inline constexpr const char *ConformResult_scaling = "The scaling factors of the sets.";

// ConformResult_sets
inline constexpr const char *ConformResult_sets =
    "The conformant sets, as the problem that reach takes.";

// ConstantSolution
inline constexpr const char *ConstantSolution =
    "The solution of one step for the constant input u (CORA's Ptp, C_input, Pti): the set at "
    "the end of the step, the curvature enlargement G u, and the enclosure conv(0, Ptp) + G "
    "u.";

// ConstantSolution_input_curvature
inline constexpr const char *ConstantSolution_input_curvature = "The curvature error of the input.";

// ConstantSolution_time_interval
inline constexpr const char *ConstantSolution_time_interval = "The solution over the step.";

// ConstantSolution_time_point
inline constexpr const char *ConstantSolution_time_point = "The solution at the end of the step.";

// ContSet
inline constexpr const char *ContSet =
    "The abstract set: what every set class offers, in the style of CORA's contSet.";

// ContSet_center
inline constexpr const char *ContSet_center = "The center (..., n); NaN for an empty member.";

// ContSet_class_name
inline constexpr const char *ContSet_class_name =
    "The name of the class: \"Zonotope\", ..., or the name a custom class gives itself.";

// ContSet_compact
inline constexpr const char *ContSet_compact =
    "The set without redundancy (CORA's compact): method names a variant of the class, tol "
    "relaxes \"is zero\" and \"is parallel\". Error::noops for a class without it.";

// ContSet_decompose
inline constexpr const char *ContSet_decompose =
    "The projections onto the blocks of coordinates [first, last] (0-based, both inclusive), "
    "one set per block, as CORA's decompose.";

// ContSet_dim
inline constexpr const char *ContSet_dim = "The dimension n.";

// ContSet_display
inline constexpr const char *ContSet_display =
    "A description of the set as text, as CORA displays it: what `std::cout << S` prints.";

// ContSet_enclose
inline constexpr const char *ContSet_enclose =
    "A set that encloses this one and S2 (CORA's enclose): the class of this set, which takes "
    "the operand it can (a box and a box, a zonotope and a zonotope); Error::noops otherwise.";

// ContSet_enlarge
inline constexpr const char *ContSet_enlarge =
    "The set scaled about its center by factor, a number or a vector (..., n): the center is "
    "subtracted, the set scaled coordinate by coordinate and the center added back.";

// ContSet_interval
inline constexpr const char *ContSet_interval = "The smallest axis-aligned box containing the set.";

// ContSet_is_bounded
inline constexpr const char *ContSet_is_bounded =
    "Whether the set is bounded; for a batch, whether every member is.";

// ContSet_is_full_dim
inline constexpr const char *ContSet_is_full_dim =
    "Whether the set has a nonempty interior (is not in a lower-dimensional subspace). tol "
    "relaxes the rank or width test; default: the repository tolerance "
    "(docs/architecture.md).";

// ContSet_lift
inline constexpr const char *ContSet_lift =
    "The set in N >= n dimensions with its coordinate j at position proj[j] (0-based, default "
    "0..n-1): CORA's lift. A class defines what the other coordinates are: unbounded for a "
    "box, absent for a zonotope, which therefore needs N = n and a permutation.";

// ContSet_linear_map
inline constexpr const char *ContSet_linear_map =
    "The image under the matrix M (..., m, n) (CORA's mtimes(M, S)), in the class of the set.";

// ContSet_mink_diff
inline constexpr const char *ContSet_mink_diff =
    "The Minkowski difference {x | x + S2 in this set} (CORA's minkDiff); type picks the "
    "algorithm of the class (default: the class's own), Error::noops for a pair without one.";

// ContSet_minus
inline constexpr const char *ContSet_minus =
    "The set shifted by -p for a point p (..., n), and for the static form -S + p (CORA's "
    "minus with a vector); the Minkowski difference is mink_diff.";

// ContSet_norm
inline constexpr const char *ContSet_norm =
    "An upper bound (...) of the norm of the points (CORA's norm): type one, two, inf or fro; "
    "method \"ub\" (default), \"exact\" or \"ub_convex\", of which a class offers what its norm_ "
    "has. The empty set has norm -Inf.";

// ContSet_project
inline constexpr const char *ContSet_project =
    "The projection onto the dimensions `dims` (0-based), in that order.";

// ContSet_project_high_dim
inline constexpr const char *ContSet_project_high_dim =
    "The set in N dimensions with coordinate proj[j] (0-based) the j-th coordinate of this "
    "set and 0 elsewhere (CORA's projectHighDim_: I(:, proj) * S).";

// ContSet_project_on_hyperplane
inline constexpr const char *ContSet_project_on_hyperplane =
    "The orthogonal projection onto the hyperplane {x | c'x = d} for a normal c (..., n) of "
    "any length and an offset d, a number (...): (I - c c') S + d c with c normalized.";

// ContSet_rand_point
inline constexpr const char *ContSet_rand_point =
    "N random points of the set as rows (..., N, n), drawn on the host with rng.";

// ContSet_reduce
inline constexpr const char *ContSet_reduce =
    "A set of at most `order` times the dimension generators that encloses the set (Girard's "
    "method, CORA's default); order >= 1.";

// ContSet_support_function
inline constexpr const char *ContSet_support_function =
    "max_{x in S} d'x for a direction d (..., n); returns (...).";

// ContSet_times
inline constexpr const char *ContSet_times =
    "The set scaled coordinate by coordinate, diag(factor) * S (CORA's times, S .* factor): "
    "factor is a number or a vector (..., n).";

// ContSet_vertices
inline constexpr const char *ContSet_vertices =
    "The vertices of a two-dimensional set, one polygon per batch member.";

// ContSet_vertices_3d
inline constexpr const char *ContSet_vertices_3d =
    "The vertices of a three-dimensional set, one list per batch member, in no particular "
    "order.";

// CtrlEnvironment
inline constexpr const char *CtrlEnvironment =
    "The control task of CORA: a plant with a reachability step, a reward and a collision "
    "check.";

// CtrlEnvironment_CtrlEnvironment
inline constexpr const char *CtrlEnvironment_CtrlEnvironment =
    "The plant x' = f(x, u) (u: the action, of the size of the actions); the reward and the "
    "collision check are of the sampled trajectories of a step.";

// CtrlEnvironment_initial_set
inline constexpr const char *CtrlEnvironment_initial_set =
    "The set of the initial states: the box of x0 as a zonotope, or its center/inf/sup point.";

// CtrlEnvironment_state
inline constexpr const char *CtrlEnvironment_state = "The states now (N, n).";

// CtrlEnvironment_step_number
inline constexpr const char *CtrlEnvironment_step_number =
    "The step number of the next step (CORA's stepNum), 1 after a reset.";

// CtrlEnvironment_step_set
inline constexpr const char *CtrlEnvironment_step_set =
    "The reachable set of the control step number `step_number` from the zonotope `state` of "
    "the states with the zonotope `action` (over the same generators, then zero-padded as "
    "CORA's aux_appendAction); a step that cannot be computed is CORA's reward -1e8 and done.";

// DataPoints
inline constexpr const char *DataPoints =
    "The data points of trajectories (CORA's getDataPoints), one per row: the states x (N, "
    "n), the successors x_next (N, n), the derivatives dx (N, n, by finite differences; empty "
    "unless asked) and the inputs u (N, m; empty without inputs).";

// DataPoints_dx
inline constexpr const char *DataPoints_dx = "The derivatives of the states.";

// DataPoints_x
inline constexpr const char *DataPoints_x = "The states.";

// DataPoints_x_next
inline constexpr const char *DataPoints_x_next = "The next states.";

// DdpgAgent
inline constexpr const char *DdpgAgent =
    "The DDPG agent: one critic and noise added to the action.";

// DdpgAgent_DdpgAgent
inline constexpr const char *DdpgAgent_DdpgAgent =
    "The DDPG agent of an actor and a critic network.";

// Ellipsoid
inline constexpr const char *Ellipsoid =
    "The ellipsoid {x | (x - q)' Q^-1 (x - q) <= 1} of a center q and a shape matrix Q.";

// Ellipsoid_Ellipsoid
inline constexpr const char *Ellipsoid_Ellipsoid =
    "The ellipsoid that holds a polynomial zonotope.";

// Ellipsoid_Ellipsoid_2
inline constexpr const char *Ellipsoid_Ellipsoid_2 =
    "The ellipsoid of the center q (..., n) and the shape matrix Q (..., n, n), the center "
    "first as in every set (the center 0 without q). tol (CORA's TOL) bounds the asymmetry of "
    "Q and its negative eigenvalues, and later the rank decisions; default: the repository "
    "tolerance.";

// Ellipsoid_Ellipsoid_3
inline constexpr const char *Ellipsoid_Ellipsoid_3 =
    "The ellipsoid of the center q and the shape matrix Q, with tolerance tol.";

// Ellipsoid_Q
inline constexpr const char *Ellipsoid_Q =
    "The stored shape matrix Q, center q and tolerance (CORA's properties Q, q and TOL).";

// Ellipsoid_ball_radius
inline constexpr const char *Ellipsoid_ball_radius =
    "The radius of the ball around the center that encloses the ellipsoid: the largest "
    "semi-axis, (...); 0 for the empty ellipsoid.";

// Ellipsoid_cart_prod
inline constexpr const char *Ellipsoid_cart_prod =
    "The Cartesian product with an ellipsoid or a point (..., n2) (CORA's cartProd_), method "
    "\"outer\": exact for a point, else the ellipsoid of the product of the two bounding boxes.";

// Ellipsoid_contains
inline constexpr const char *Ellipsoid_contains =
    "Whether the ellipsoid contains the points p (..., n), a zonotope or a box, up to tol in "
    "the norm of the ellipsoid (CORA's contains_). The points answer a mask, one flag per "
    "point. Not a batch.";

// Ellipsoid_convex_hull
inline constexpr const char *Ellipsoid_convex_hull =
    "CORA's convHull_ of two ellipsoids: unite with method \"outer\".";

// Ellipsoid_distance
inline constexpr const char *Ellipsoid_distance =
    "The distance measure of CORA's distance to the points p (..., n): (x - q)' Q^-1 (x - q) "
    "- 1 as (...), negative inside; along a null direction of Q a deviation counts 1 / tol of "
    "the ellipsoid. Not a batch.";

// Ellipsoid_ellipsoid_norm
inline constexpr const char *Ellipsoid_ellipsoid_norm =
    "The norm of p (..., n) whose unit ball is the ellipsoid shifted to the origin (CORA's "
    "ellipsoidNorm), sqrt(|p' Q^+ p|), as (...); Inf outside the range of Q.";

// Ellipsoid_empty
inline constexpr const char *Ellipsoid_empty =
    "The empty ellipsoid of n dimensions (CORA's ellipsoid.empty): flagged in empty_mask(), "
    "with the center 0 (n) and Q = 0 (n, n).";

// Ellipsoid_enclose
inline constexpr const char *Ellipsoid_enclose =
    "A set that encloses this ellipsoid and E2 (CORA's enclose): needs an SDP, so "
    "Error::not_supported after the dimensions are checked. With (M, Eplus) it is E2 = M "
    "Eplus.";

// Ellipsoid_enclose_2
inline constexpr const char *Ellipsoid_enclose_2 =
    "The ellipsoid that encloses this one and its image M E + Eplus.";

// Ellipsoid_enclose_points
inline constexpr const char *Ellipsoid_enclose_points =
    "An ellipsoid that contains the points (p, n), one per row (CORA's enclosePoints): method "
    "\"cov\" (default) takes the mean as the center and the covariance's axes, scaled to the "
    "farthest point.";

// Ellipsoid_generate_random
inline constexpr const char *Ellipsoid_generate_random =
    "A random ellipsoid, as CORA's generateRandom: dimension (default that of center, else "
    "1..30), center (default N(0, 1)^n), is_degenerate (Q singular); Q is scaled to entries "
    "below 10.";

// Ellipsoid_generators
inline constexpr const char *Ellipsoid_generators =
    "The generators G (..., n, n), one per row as a zonotope's, with G' G = Q (CORA's "
    "generators, transposed): sqrt(D) U' from Q = U D U'; the empty ellipsoid has none, (0, "
    "n).";

// Ellipsoid_intersect_2
inline constexpr const char *Ellipsoid_intersect_2 =
    "The intersection with an ellipsoid: method \"outer\" (default) or \"inner\". An ellipsoid "
    "that is a point is intersected as such; the other cases need the intersection tests and "
    "solvers of the polytope and ellipsoid classes and are Error::not_supported. Not a batch.";

// Ellipsoid_intersect_strip
inline constexpr const char *Ellipsoid_intersect_strip =
    "An ellipsoid that contains the intersection with the strip ||C x - y||_2 <= phi "
    "(Gollamudi 1996; CORA's intersectStrip), and the level sigma_sq of the update. Not a "
    "batch.";

// Ellipsoid_is_bad_dir
inline constexpr const char *Ellipsoid_is_bad_dir =
    "For every row l of L (k, n): whether l is a bad direction of the Minkowski difference of "
    "this ellipsoid and E2 (CORA's isBadDir). Needs Q positive definite. Not a batch.";

// Ellipsoid_is_bigger
inline constexpr const char *Ellipsoid_is_bigger =
    "Whether the centered ellipsoid E2 - q2 lies in E - q (CORA's isBigger): the largest "
    "generalized eigenvalue of Q2 against Q is at most 1 + tol. Not a batch.";

// Ellipsoid_is_bounded
inline constexpr const char *Ellipsoid_is_bounded = "Always true: the shape matrix is finite.";

// Ellipsoid_is_empty
inline constexpr const char *Ellipsoid_is_empty =
    "Whether the ellipsoid is empty (CORA's representsa_(E, 'emptySet')).";

// Ellipsoid_is_full_dim
inline constexpr const char *Ellipsoid_is_full_dim =
    "Whether the shape matrix has full rank n (singular values up to the tolerance times the "
    "largest count as zero); an empty ellipsoid has no interior. For a batch, whether every "
    "member does. tol replaces the tolerance of the object; default: that of the object.";

// Ellipsoid_is_intersecting_2
inline constexpr const char *Ellipsoid_is_intersecting_2 =
    "Whether the ellipsoid intersects each point p, by the method.";

// Ellipsoid_isequal
inline constexpr const char *Ellipsoid_isequal =
    "Whether the ellipsoids are equal up to tol: the same shape matrices and centers, or both "
    "empty. tol default: the smaller tolerance of the two ellipsoids.";

// Ellipsoid_isnan
inline constexpr const char *Ellipsoid_isnan =
    "Always false: an ellipsoid holds numbers (CORA's isnan).";

// Ellipsoid_mink_diff
inline constexpr const char *Ellipsoid_mink_diff =
    "The ellipsoid shifted by -v, as the Minkowski difference with a point.";

// Ellipsoid_origin
inline constexpr const char *Ellipsoid_origin =
    "The ellipsoid that is the origin of R^n, n >= 1 (CORA's ellipsoid.origin): Q = 0, q = 0.";

// Ellipsoid_plus_2
inline constexpr const char *Ellipsoid_plus_2 = "The sum with an ellipsoid S, by the method.";

// Ellipsoid_q
inline constexpr const char *Ellipsoid_q = "The center q (batch..., n).";

// Ellipsoid_rand_point
inline constexpr const char *Ellipsoid_rand_point =
    "N random points (n, N) of one ellipsoid: \"standard\" (or \"uniform\", CORA's other name) is "
    "uniform in the volume, \"extreme\" uniform on the boundary. A point repeats its center.";

// Ellipsoid_semi_axes
inline constexpr const char *Ellipsoid_semi_axes =
    "The semi-axes: the square roots of the i largest eigenvalues of Q, the largest first "
    "(CORA's radius), as (..., i); the empty ellipsoid has none, (0).";

// Ellipsoid_tol
inline constexpr const char *Ellipsoid_tol = "The tolerance of the shape matrix.";

// Ellipsoid_unite
inline constexpr const char *Ellipsoid_unite =
    "A set that holds both ellipsoids (CORA's or, method \"outer\"), or this one for \"inner\": "
    "an empty operand gives the other; a point inside the other ellipsoid is absorbed; else "
    "the smallest enclosing ellipsoid needs an SDP, Error::not_supported.";

// Ellipsoid_volume
inline constexpr const char *Ellipsoid_volume =
    "The volume (...): that of the unit ball times sqrt(det Q); 0 for the empty ellipsoid.";

// Ellipsoid_zonotope
inline constexpr const char *Ellipsoid_zonotope =
    "A parallelotope that holds the ellipsoid (\"outer:box\") or lies in it (\"inner:box\"); the "
    "norm modes need the equal-area partition of the sphere: Error::not_supported.";

// EmptySet
inline constexpr const char *EmptySet = "The empty set of n dimensions.";

// EmptySet_EmptySet
inline constexpr const char *EmptySet_EmptySet = "The empty set of n >= 0 dimensions.";

// EmptySet_ball_radius
inline constexpr const char *EmptySet_ball_radius =
    "The radius of the smallest ball around the set: 0, the supremum over no point (CORA's "
    "radius).";

// EmptySet_complement
inline constexpr const char *EmptySet_complement =
    "The complement (CORA's not; `not` is a C++ keyword): the whole space of the dimension.";

// EmptySet_contains_2
inline constexpr const char *EmptySet_contains_2 =
    "Whether the empty set contains the set S: only the empty set is contained.";

// EmptySet_convex_hull
inline constexpr const char *EmptySet_convex_hull =
    "The convex hull with S (CORA's convHull_): S itself.";

// EmptySet_empty
inline constexpr const char *EmptySet_empty =
    "The empty set of n dimensions (CORA's emptySet.empty); n = 0 by default.";

// EmptySet_generate_random
inline constexpr const char *EmptySet_generate_random =
    "The empty set of dimension n, drawn as CORA's generateRandom does: given, or a random "
    "integer in 1..10 (CORA's randi(10)) taken from rng.";

// EmptySet_intersect
inline constexpr const char *EmptySet_intersect =
    "The intersection with any set of the dimension (CORA's and_): the empty set.";

// EmptySet_is_bounded
inline constexpr const char *EmptySet_is_bounded = "Whether the set is bounded: always.";

// EmptySet_is_intersecting_2
inline constexpr const char *EmptySet_is_intersecting_2 =
    "Whether the empty set intersects the set S, by the method: never.";

// EmptySet_isequal
inline constexpr const char *EmptySet_isequal =
    "Whether S is the empty set of this dimension; tol is CORA's argument (default: the "
    "repository tolerance) and relaxes nothing here.";

// EmptySet_linear_map
inline constexpr const char *EmptySet_linear_map =
    "M * E for a matrix M (..., k, n), a number or an interval matrix: the empty set of k "
    "dimensions (CORA's mtimes).";

// EmptySet_plus
inline constexpr const char *EmptySet_plus =
    "The Minkowski sum with a set, or a translation by a point v (..., n): the empty set.";

// EmptySet_project_high_dim
inline constexpr const char *EmptySet_project_high_dim =
    "The empty set in N dimensions (CORA's projectHighDim_), with the checks of lift.";

// EmptySet_representsa
inline constexpr const char *EmptySet_representsa =
    "Whether the set is also a set of CORA's type (CORA's representsa_): false for \"origin\", "
    "\"point\", \"halfspace\", \"hyperplane\", ..., true for the others; tol is checked.";

// EmptySet_volume
inline constexpr const char *EmptySet_volume = "The volume: 0 (CORA's volume_).";

// Environment
inline constexpr const char *Environment =
    "What an agent acts in: batched environments on a device.";

// Environment_action_dim
inline constexpr const char *Environment_action_dim = "The number of actions.";

// Environment_num_envs
inline constexpr const char *Environment_num_envs =
    "The number of environments that run side by side.";

// Environment_observation_dim
inline constexpr const char *Environment_observation_dim = "The number of observations.";

// Environment_reset
inline constexpr const char *Environment_reset = "Starts new episodes: the observations (N, n).";

// Environment_step
inline constexpr const char *Environment_step =
    "One step with the actions (N, m); the rows of finished episodes are ignored by the "
    "caller.";

// ExpmMixedResult
inline constexpr const char *ExpmMixedResult =
    "The result of expm_mixed: the sum of the terms to the intermediate order, the rest of "
    "the series, the powers of both parts (orders 1.. and intermediate_order + 1..) and the "
    "remainder.";

// ExpmMixedResult_enclosure
inline constexpr const char *ExpmMixedResult_enclosure =
    "The enclosure of the exponential of an interval matrix, independent of time.";

// ExpmMixedResult_enclosure_rest
inline constexpr const char *ExpmMixedResult_enclosure_rest =
    "The part of the enclosure from the rest of the series.";

// ExpmMixedResult_powers
inline constexpr const char *ExpmMixedResult_powers = "The powers of the matrix.";

// ExpmMixedResult_powers2
inline constexpr const char *ExpmMixedResult_powers2 = "The squared powers of the matrix.";

// ExpmMixedResult_remainder
inline constexpr const char *ExpmMixedResult_remainder = "The remainder of the series.";

// ExpmOneParamResult
inline constexpr const char *ExpmOneParamResult =
    "The result of expm_one_param: the matrix zonotope of the Taylor terms, the remainder "
    "box, the powers (powers[k] of order k + 1, a generator per power of the parameter) and, "
    "with an input, the zonotope of the input terms.";

// ExpmOneParamResult_constant_input
inline constexpr const char *ExpmOneParamResult_constant_input =
    "The part of the enclosure that holds the constant input.";

// ExpmOneParamResult_enclosure
inline constexpr const char *ExpmOneParamResult_enclosure =
    "The enclosure of the exponential of a matrix zonotope.";

// ExpmOneParamResult_powers
inline constexpr const char *ExpmOneParamResult_powers = "The powers of the matrix zonotope.";

// ExpmOneParamResult_remainder
inline constexpr const char *ExpmOneParamResult_remainder = "The remainder of the series.";

// ExpmResult
inline constexpr const char *ExpmResult =
    "The result of expm: the enclosure of the series, the powers of A that were multiplied "
    "(powers[k] is of order first_order + k) and the remainder box.";

// ExpmResult_enclosure
inline constexpr const char *ExpmResult_enclosure =
    "The enclosure of the exponential of an interval matrix.";

// ExpmResult_first_order
inline constexpr const char *ExpmResult_first_order =
    "The first order of the powers that are stored.";

// ExpmResult_powers
inline constexpr const char *ExpmResult_powers = "The powers of the matrix.";

// ExpmResult_remainder
inline constexpr const char *ExpmResult_remainder = "The remainder of the series.";

// Expr
inline constexpr const char *Expr =
    "A symbolic expression of the state and the input, for the dynamics of a nonlinear "
    "system.";

// Expr_diff
inline constexpr const char *Expr_diff = "The derivative with respect to the i-th variable.";

// Expr_eval
inline constexpr const char *Expr_eval =
    "The value at the point x (one number per variable), computed on the current backend.";

// Expr_var
inline constexpr const char *Expr_var = "The i-th state variable, i = 0, 1, ...";

// Falsification
inline constexpr const char *Falsification =
    "A trajectory that violates a specification: the state at time 0 and the time it is "
    "violated.";

// Falsification_time
inline constexpr const char *Falsification_time =
    "The time at which the counterexample violates the specification.";

// Falsification_x0
inline constexpr const char *Falsification_x0 = "The initial state of the counterexample.";

// Figure
inline constexpr const char *Figure =
    "One pair of axes: the layers that plot() has drawn, written as SVG or TikZ or handed on.";

// FigureGrid
inline constexpr const char *FigureGrid =
    "Figures in `rows` x `cols` cells, drawn as one picture: SVG cells, or one pgfplots "
    "groupplot.";

// FigureGrid_at
inline constexpr const char *FigureGrid_at = "The figure in cell (row, col), 0-based.";

// FigureGrid_cols
inline constexpr const char *FigureGrid_cols = "The number of columns.";

// FigureGrid_height
inline constexpr const char *FigureGrid_height = "The size of the whole drawing in pixels.";

// FigureGrid_rows
inline constexpr const char *FigureGrid_rows = "The number of rows.";

// FigureGrid_save
inline constexpr const char *FigureGrid_save = "Writes the grid as SVG to a file.";

// FigureGrid_save_tikz
inline constexpr const char *FigureGrid_save_tikz = "Writes the grid as TikZ to a file.";

// FigureGrid_share_x
inline constexpr const char *FigureGrid_share_x =
    "With `share_x` all cells have the same x limits (the union of theirs), and the x axis is "
    "labeled under the last row only; `share_y` likewise for y and the first column.";

// FigureGrid_share_y
inline constexpr const char *FigureGrid_share_y =
    "With `share_x` all cells have the same x limits (the union of theirs), and the x axis is "
    "labeled under the last row only; `share_y` likewise for y and the first column.";

// FigureGrid_svg
inline constexpr const char *FigureGrid_svg =
    "The grid as SVG text, written to `path`, as pgfplots code, and written to `path`.";

// FigureGrid_tikz
inline constexpr const char *FigureGrid_tikz = "The grid as TikZ.";

// FigureGrid_width
inline constexpr const char *FigureGrid_width = "The size of the whole drawing in pixels.";

// Figure_azimuth
inline constexpr const char *Figure_azimuth =
    "The view of a three-dimensional figure in degrees, as MATLAB's view(azimuth, elevation).";

// Figure_clip_region
inline constexpr const char *Figure_clip_region =
    "The part of the polygon where sign * (a'x - b) >= 0, cut edge by edge: how a region is "
    "limited to the axes.";

// Figure_dimension
inline constexpr const char *Figure_dimension =
    "2, or 3 once a surface is drawn (plot of three dimensions); the two cannot be mixed.";

// Figure_elevation
inline constexpr const char *Figure_elevation =
    "The view of a three-dimensional figure in degrees, as MATLAB's view(azimuth, elevation).";

// Figure_equal_axes
inline constexpr const char *Figure_equal_axes = "Whether one unit is as long on both axes.";

// Figure_layers
inline constexpr const char *Figure_layers =
    "The layers, in the order they were added; take_layers hands them on and empties the "
    "figure of them (its texts and its color counter stay).";

// Figure_legend_on
inline constexpr const char *Figure_legend_on =
    "Whether the labelled layers get a legend: off until legend() is called, as matplotlib's.";

// Figure_limits
inline constexpr const char *Figure_limits =
    "The limits of the axes, with the padding pw and ph of the plot.";

// Figure_save
inline constexpr const char *Figure_save = "Writes the figure as SVG to a file.";

// Figure_save_tikz
inline constexpr const char *Figure_save_tikz = "Writes the figure as TikZ to a file.";

// Figure_svg
inline constexpr const char *Figure_svg = "The figure as SVG text, and written to `path`.";

// Figure_take_layers
inline constexpr const char *Figure_take_layers =
    "Hands over the layers, and leaves the figure without any.";

// Figure_tikz
inline constexpr const char *Figure_tikz =
    "The figure as pgfplots code (see TikzOptions), and written to `path`.";

// Figure_title
inline constexpr const char *Figure_title =
    "Text of the figure, as LaTeX where it is written as TikZ; empty axis labels are set by "
    "plot() from the dimensions shown.";

// Figure_xlabel
inline constexpr const char *Figure_xlabel =
    "Text of the figure, as LaTeX where it is written as TikZ; empty axis labels are set by "
    "plot() from the dimensions shown.";

// Figure_xlim
inline constexpr const char *Figure_xlim =
    "The axis limits, if they are not those of the data (with a margin).";

// Figure_ylabel
inline constexpr const char *Figure_ylabel =
    "Text of the figure, as LaTeX where it is written as TikZ; empty axis labels are set by "
    "plot() from the dimensions shown.";

// Figure_ylim
inline constexpr const char *Figure_ylim =
    "The axis limits, if they are not those of the data (with a margin).";

// Figure_zlabel
inline constexpr const char *Figure_zlabel =
    "Text of the figure, as LaTeX where it is written as TikZ; empty axis labels are set by "
    "plot() from the dimensions shown.";

// Figure_zlim
inline constexpr const char *Figure_zlim =
    "The axis limits, if they are not those of the data (with a margin).";

// Fullspace
inline constexpr const char *Fullspace = "The whole space R^n.";

// Fullspace_Fullspace
inline constexpr const char *Fullspace_Fullspace = "The whole space of n >= 0 dimensions.";

// Fullspace_ball_radius
inline constexpr const char *Fullspace_ball_radius =
    "The radius of the smallest ball around the set: Inf, NaN in R^0 (CORA's radius).";

// Fullspace_box
inline constexpr const char *Fullspace_box =
    "The smallest box around the set (CORA's box): the set itself.";

// Fullspace_complement
inline constexpr const char *Fullspace_complement =
    "The complement (CORA's not; `not` is a C++ keyword): the empty set of the dimension.";

// Fullspace_contains_2
inline constexpr const char *Fullspace_contains_2 =
    "Whether the whole space contains the set S, by the method: always.";

// Fullspace_convex_hull
inline constexpr const char *Fullspace_convex_hull = "The convex hull with S: the whole space.";

// Fullspace_enclose_points
inline constexpr const char *Fullspace_enclose_points =
    "The whole space of the dimension of the points (..., N, n) (CORA's enclosePoints).";

// Fullspace_generate_random
inline constexpr const char *Fullspace_generate_random =
    "The whole space of dimension n, or of a random dimension in 1..10 (CORA's randi(10)) "
    "from rng if dimension is not given (CORA's generateRandom).";

// Fullspace_inf
inline constexpr const char *Fullspace_inf =
    "The whole space of n dimensions (CORA's fullspace.Inf).";

// Fullspace_intersect
inline constexpr const char *Fullspace_intersect = "The intersection with S (CORA's and_): S.";

// Fullspace_is_bounded
inline constexpr const char *Fullspace_is_bounded = "Whether the set is bounded: only in R^0.";

// Fullspace_is_intersecting_2
inline constexpr const char *Fullspace_is_intersecting_2 =
    "Whether the whole space intersects the set S, by the method: unless S is empty.";

// Fullspace_isequal
inline constexpr const char *Fullspace_isequal =
    "Whether S is the whole space of the same dimension: a Fullspace, or an Interval with all "
    "bounds infinite; false for any other set, for a point and for a different dimension. tol "
    "as contains.";

// Fullspace_linear_map
inline constexpr const char *Fullspace_linear_map =
    "The image under a matrix M (CORA's mtimes): the whole space of dimension m, or an "
    "interval with the zero rows of M at 0. An enclosure when M has not full row rank.";

// Fullspace_plus
inline constexpr const char *Fullspace_plus =
    "The Minkowski sum with S: the whole space, or the empty set of the dimension if S is "
    "empty (an EmptySet or an empty interval). Error::not_supported in R^0, unless S is an "
    "EmptySet.";

// Fullspace_project_high_dim
inline constexpr const char *Fullspace_project_high_dim =
    "The set in N dimensions with the new ones at 0 (CORA's projectHighDim_), the whole space "
    "again: so only N = n, as CORA, which refuses every other N with Error::not_defined "
    "(\"cannot bound new dimensions at 0\"). proj is checked as the dims of lift.";

// Fullspace_representsa
inline constexpr const char *Fullspace_representsa =
    "Whether the set is also a set of CORA's type (CORA's representsa_): true for \"interval\", "
    "\"convexSet\" and \"fullspace\", false for the others; tol is checked.";

// Fullspace_volume
inline constexpr const char *Fullspace_volume = "The volume: Inf, NaN in R^0 (CORA's volume_).";

// HomogeneousSolution
inline constexpr const char *HomogeneousSolution =
    "The homogeneous solution of one step (CORA's Htp, Hti, C_state): e^{A dt} X at the end "
    "of the step, the enclosure of the whole step, and the curvature enlargement F X it "
    "contains.";

// HomogeneousSolution_state_curvature
inline constexpr const char *HomogeneousSolution_state_curvature =
    "The curvature error of the state.";

// HomogeneousSolution_time_interval
inline constexpr const char *HomogeneousSolution_time_interval = "The solution over the step.";

// HomogeneousSolution_time_point
inline constexpr const char *HomogeneousSolution_time_point =
    "The solution at the end of the step.";

// HybridAutomaton
inline constexpr const char *HybridAutomaton =
    "A hybrid automaton of linear locations, as CORA's hybridAutomaton.";

// HybridAutomaton_HybridAutomaton
inline constexpr const char *HybridAutomaton_HybridAutomaton =
    "The automaton of the locations, which must all have the same number of states; every "
    "target names one of them.";

// HybridAutomaton_best_initial_location
inline constexpr const char *HybridAutomaton_best_initial_location =
    "The location to simulate the run x (K, n) from (CORA's bestInitialMode): of those whose "
    "invariant holds x(0), the one whose flow follows the run best.";

// HybridAutomaton_identify
inline constexpr const char *HybridAutomaton_identify =
    "The automaton fit to trajectories (CORA's identify): locations of the clusters of local "
    "affine models, invariants and guards from the observed switches and jumps.";

// HybridAutomaton_locations
inline constexpr const char *HybridAutomaton_locations = "The locations of the automaton.";

// HybridAutomaton_name
inline constexpr const char *HybridAutomaton_name = "The name of the automaton.";

// HybridAutomaton_reach
inline constexpr const char *HybridAutomaton_reach =
    "The reachable sets from problem.initial_set in problem.start_location up to t_final, the "
    "specifications checked on every set of a location where they are active.";

// HybridAutomaton_simulate
inline constexpr const char *HybridAutomaton_simulate =
    "Runs of the automaton (CORA's simulate): the flows recorded at the multiples of the time "
    "step, the jumps where a run leaves its invariant through a guard.";

// HybridReachSet
inline constexpr const char *HybridReachSet =
    "What reach returns (CORA's R and res): the branches in the order they were computed, and "
    "whether every specification held; reach stops at the first violation.";

// HybridReachSet_branches
inline constexpr const char *HybridReachSet_branches =
    "The visits of the locations, each with its location and the branch that started it.";

// HybridReachSet_verified
inline constexpr const char *HybridReachSet_verified =
    "Whether the specification holds on every branch.";

// Interval
inline constexpr const char *Interval =
    "The box {x | inf <= x <= sup} of a lower and an upper bound, batched, or a box of "
    "matrices.";

// Interval_Interval
inline constexpr const char *Interval_Interval = "The box of the bounds inf <= sup, (batch..., n).";

// Interval_abs
inline constexpr const char *Interval_abs =
    "The image of the elementwise absolute value: [max(0, inf, -sup), max(-inf, sup)].";

// Interval_acos
inline constexpr const char *Interval_acos =
    "The image under the function, elementwise: an interval hull of the images of the bounds. "
    "acos, asin, atanh need the bounds in [-1, 1] and acosh at least 1, else "
    "Error::out_of_domain.";

// Interval_acosh
inline constexpr const char *Interval_acosh =
    "The inverse hyperbolic cosine of the box, as an enclosing box.";

// Interval_asin
inline constexpr const char *Interval_asin = "The arcsine of the box, as an enclosing box.";

// Interval_asinh
inline constexpr const char *Interval_asinh =
    "The inverse hyperbolic sine of the box, as an enclosing box.";

// Interval_atan
inline constexpr const char *Interval_atan = "The arctangent of the box, as an enclosing box.";

// Interval_atan2
inline constexpr const char *Interval_atan2 =
    "The hull of atan2(y, x) at the four corners, y from this interval and x from I2, as CORA "
    "(not an enclosure where the box meets the branch cut of atan2).";

// Interval_atanh
inline constexpr const char *Interval_atanh =
    "The inverse hyperbolic tangent of the box, as an enclosing box.";

// Interval_ball_radius
inline constexpr const char *Interval_ball_radius =
    "The radius of the ball around the center that encloses the box: the 2-norm of the "
    "half-widths over all entries, (batch...) (CORA's radius).";

// Interval_boundary_point
inline constexpr const char *Interval_boundary_point =
    "The point (..., n) where the ray start + s dir, s >= 0, leaves the box; dir and start "
    "are (..., n), start defaults to the center. An unbounded ray ends at +-Inf in the "
    "coordinates of dir.";

// Interval_cart_prod
inline constexpr const char *Interval_cart_prod =
    "The Cartesian product: the coordinates of two boxes joined, or the rows of two interval "
    "matrices of one row side by side; an empty operand returns the other. A point p (..., m) "
    "is the box [p, p].";

// Interval_cat
inline constexpr const char *Interval_cat =
    "The intervals joined along dim (1: stacked, 2: side by side), as CORA's cat; boxes are "
    "columns, so dim 1 joins boxes into a box.";

// Interval_contains
inline constexpr const char *Interval_contains =
    "Whether the point p (..., n), or the matrix p (..., r, c) of an interval matrix, is in "
    "the box enlarged by tol in every entry (as within_tol): a mask of the batch shape, false "
    "for an empty member. tol default: the repository tolerance (docs/architecture.md).";

// Interval_contains_2
inline constexpr const char *Interval_contains_2 =
    "The same with CORA's method, 'exact' or 'approx' (both answer exactly, as CORA's "
    "intervalMatrix does for a box).";

// Interval_convex_hull
inline constexpr const char *Interval_convex_hull =
    "The hull of the two boxes (CORA's convHull_, which ends in or); an empty operand returns "
    "the other.";

// Interval_cos
inline constexpr const char *Interval_cos =
    "The image under cos (CORA's case analysis of the multiples of 2 pi, not the interval "
    "arithmetic of cos at the bounds), cosh (three cases around 0) and exp, elementwise.";

// Interval_cosh
inline constexpr const char *Interval_cosh =
    "The hyperbolic cosine of the box, as an enclosing box.";

// Interval_ctranspose
inline constexpr const char *Interval_ctranspose =
    "The matrix of bounds transposed (CORA's ctranspose, real).";

// Interval_diag
inline constexpr const char *Interval_diag =
    "A box (or a row) as the diagonal matrix with it on the k-th diagonal, a matrix as the "
    "box of its k-th diagonal (CORA's diag(I, k)); off the diagonal the matrix is [0, 0].";

// Interval_dirac
inline constexpr const char *Interval_dirac =
    "The derivative of order n of the Dirac delta on the box, elementwise (CORA's dirac(n, "
    "I)): [0, 0] where 0 is not in the box, else infinite bounds as CORA fixes them.";

// Interval_divide
inline constexpr const char *Interval_divide =
    "The box divided by a number d: the hull of the quotients of the bounds. d = 0 gives "
    "(-Inf, Inf); Error::out_of_domain if a quotient is NaN (CORA's mrdivide).";

// Interval_empty
inline constexpr const char *Interval_empty =
    "The empty interval of n dimensions: bounds (n), flagged empty.";

// Interval_enclose_points
inline constexpr const char *Interval_enclose_points =
    "The smallest box around the points (..., N, n): the minimum and maximum over the N "
    "points.";

// Interval_enlarge
inline constexpr const char *Interval_enlarge =
    "The box scaled by factor about its center: [c - r f, c + r f]. factor is a number or of "
    "the shape of the elements, nonnegative. An unbounded half-width stays unbounded for "
    "factor > 1 and is refused (Error::not_supported) for factor < 1.";

// Interval_exact_square
inline constexpr const char *Interval_exact_square =
    "The interval matrix of the entrywise range of M M, M in the set: the exact square.";

// Interval_exp
inline constexpr const char *Interval_exp = "The exponential of the box, as an enclosing box.";

// Interval_from_center_delta
inline constexpr const char *Interval_from_center_delta =
    "The interval matrix C +- |D|, entrywise [C - |D|, C + |D|] (CORA's intervalMatrix(C, "
    "D)); C and D are matrices (..., rows, cols) of one shape.";

// Interval_generate_random
inline constexpr const char *Interval_generate_random =
    "A random box, as CORA's generateRandom: dimension (default that of center or max_radius, "
    "else 1..10), center (default U[-2, 2]), max_radius (default U[0, 10]).";

// Interval_generate_random_matrix
inline constexpr const char *Interval_generate_random_matrix =
    "A random interval matrix (CORA's intervalMatrix.generateRandom): dimension {rows, cols} "
    "(default from center or max_radius, else 1..10 each), center 10 N(0, 1), radii 10 U[0, "
    "1].";

// Interval_half_width
inline constexpr const char *Interval_half_width =
    "(sup - inf) / 2, elementwise, of the shape of the bounds (CORA's rad).";

// Interval_horzcat
inline constexpr const char *Interval_horzcat =
    "The intervals joined side by side (CORA's horzcat; a number is a point interval).";

// Interval_inf
inline constexpr const char *Interval_inf = "The lower and the upper bounds, (batch..., elem...).";

// Interval_infimum
inline constexpr const char *Interval_infimum = "The lower bound (CORA's infimum).";

// Interval_infinity_norm
inline constexpr const char *Interval_infinity_norm =
    "The largest absolute row sum of the matrices of the set, norm(abs(A), Inf), (batch...).";

// Interval_intersect
inline constexpr const char *Interval_intersect =
    "The intersection with I2 (CORA's and): empty if the boxes are disjoint by more than eps.";

// Interval_interval_matrix
inline constexpr const char *Interval_interval_matrix =
    "The interval matrix [c - r, c + r] of the center c and the radius r (CORA's "
    "intervalMatrix(center(I), rad(I))): an interval matrix, a box as its one column.";

// Interval_is_bounded
inline constexpr const char *Interval_is_bounded =
    "Whether no bound is infinite (an empty interval is bounded): a mask of the batch shape.";

// Interval_is_empty
inline constexpr const char *Interval_is_empty =
    "Whether the interval is empty (CORA's interval.empty); for a batch, whether every member "
    "is (empty_mask() says which).";

// Interval_is_full_dim
inline constexpr const char *Interval_is_full_dim =
    "Whether no coordinate has a width within tol of zero (as within_tol); false for an empty "
    "interval: a mask of the batch shape. tol default: the repository tolerance.";

// Interval_is_intersecting_2
inline constexpr const char *Interval_is_intersecting_2 =
    "Whether each member intersects the box I2, by the method.";

// Interval_isequal
inline constexpr const char *Interval_isequal =
    "Whether the boxes have the same bounds, up to tol as within_tol; infinite bounds must "
    "agree exactly. Boxes of different shape are not equal. A point p is the box [p, p]. A "
    "mask of the batch shape (two empty members are equal). tol default: the repository "
    "tolerance.";

// Interval_kron_3
inline constexpr const char *Interval_kron_3 = "The Kronecker product of a matrix A and a box.";

// Interval_less
inline constexpr const char *Interval_less =
    "Whether this box lies strictly in I2 (CORA's lt, I < I2): inf2 < inf and sup < sup2.";

// Interval_less_equal
inline constexpr const char *Interval_less_equal =
    "Whether this box lies in I2 (CORA's le, I <= I2): inf2 <= inf and sup <= sup2 "
    "everywhere.";

// Interval_linear_map
inline constexpr const char *Interval_linear_map =
    "M * I enclosed by its interval hull: the center maps by M, the radius by |M|.";

// Interval_log
inline constexpr const char *Interval_log =
    "The image under log, elementwise: [log(inf), log(sup)]; log(0) is -Inf, and a negative "
    "bound is Error::out_of_domain.";

// Interval_matmul
inline constexpr const char *Interval_matmul =
    "[A] [B] by the sum of the hulls of the corner products, and [A] M for a matrix of "
    "numbers (M [A] is linear_map), as CORA's mtimes of interval matrices. A box is the "
    "column (n, 1); a box B gives a box.";

// Interval_matrix
inline constexpr const char *Interval_matrix =
    "The interval matrix of the bounds inf <= sup, (batch..., r, c) (CORA's intervalMatrix).";

// Interval_matrix_power
inline constexpr const char *Interval_matrix_power =
    "The k-th power of a square interval matrix (CORA's mpower): the identity for k = 0, else "
    "the product A (A (... A)) of k factors, each entry the sum of the corner hulls. A 1 x 1 "
    "base too (CORALean's matPow): sound but looser than the exact power, which power() "
    "gives.";

// Interval_max
inline constexpr const char *Interval_max =
    "The elementwise larger (smaller) of two boxes: [max(inf, inf2), max(sup, sup2)] (CORA's "
    "max and min). Y is a box or any set (its interval hull), or a number or array of the "
    "shape of the bounds. Without an argument, the upper (lower) bound.";

// Interval_min
inline constexpr const char *Interval_min = "The elementwise minimum with a set Y, as a box.";

// Interval_mink_diff_3
inline constexpr const char *Interval_mink_diff_3 =
    "The Minkowski difference with a set S, by the method.";

// Interval_minus
inline constexpr const char *Interval_minus =
    "The difference of two boxes, [inf - sup2, sup - inf2]; with a point v, the box shifted "
    "by -v, and v - I the box [v - sup, v - inf] (CORA's minus).";

// Interval_origin
inline constexpr const char *Interval_origin =
    "The origin {0} in n dimensions, n >= 1, bounds (n) (CORA's interval.origin).";

// Interval_partition
inline constexpr const char *Interval_partition =
    "The boxes of the equal grid cut: splits per coordinate, splits^n boxes in the order of "
    "nested loops (the first coordinate slowest), neighbours touching or overlapping (CORA's "
    "partition).";

// Interval_plus
inline constexpr const char *Interval_plus = "The Minkowski sum: the bounds add.";

// Interval_power
inline constexpr const char *Interval_power =
    "The elementwise power (CORA's power): the exponent is a number, numbers of the shape of "
    "the bounds or a box; integer exponents take the hull of the end powers.";

// Interval_prod
inline constexpr const char *Interval_prod =
    "The product of the rows (dim 1, a row result) or the columns (dim 2, a column) of an "
    "interval matrix, folded from the last factor (CORA's prod); default dim: 1, or 2 for a "
    "row.";

// Interval_project_high_dim
inline constexpr const char *Interval_project_high_dim =
    "The box in N dimensions with coordinate proj[j] (0-based) the j-th coordinate of this "
    "box and [0, 0] elsewhere (CORA's projectHighDim_); the empty interval stays empty.";

// Interval_quad_map
inline constexpr const char *Interval_quad_map =
    "The box around the image of the quadratic map x -> (x' Q_i x)_i over this box (CORA's "
    "quadMap); with I2, x1' Q_i x2 for x1 in this box and x2 in I2.";

// Interval_quad_map_2
inline constexpr const char *Interval_quad_map_2 =
    "The image under the quadratic map with the matrices Q and a second box I2.";

// Interval_rdivide
inline constexpr const char *Interval_rdivide =
    "The entrywise quotient (CORA's rdivide): a box over numbers, numbers over a box, or a "
    "box over a box (I .* (1 ./ D)). Error::out_of_domain over [0, 0] or a NaN quotient.";

// Interval_reduce
inline constexpr const char *Interval_reduce =
    "The box itself (CORA's reduce of an interval); order must be at least 1.";

// Interval_representsa
inline constexpr const char *Interval_representsa =
    "Whether the box is also a set of the CORA type (CORA's representsa_): \"origin\", \"point\", "
    "\"emptySet\", \"fullspace\", \"interval\", \"zonotope\", \"capsule\", ... ; for a batch "
    "whether "
    "all members are. tol default: the repository tolerance. Not a returned set: convert "
    "instead.";

// Interval_round
inline constexpr const char *Interval_round =
    "The bounds rounded to digits decimals, halves away from zero (CORA's round); type "
    "\"significant\" is refused (Error::not_supported).";

// Interval_sign
inline constexpr const char *Interval_sign =
    "The hull of the sign of the bounds: [sign(inf), sign(sup)].";

// Interval_sin
inline constexpr const char *Interval_sin =
    "The image under sin, as CORA computes it: cos(I - pi/2) (the case analysis of cos), and "
    "sinh: [sinh(inf), sinh(sup)].";

// Interval_sinh
inline constexpr const char *Interval_sinh = "The hyperbolic sine of the box, as an enclosing box.";

// Interval_split
inline constexpr const char *Interval_split =
    "The two halves of the box cut at the center of coordinate n (0-based): the lower half "
    "has the center as upper bound there, the upper half as lower bound (CORA's split).";

// Interval_sqrt
inline constexpr const char *Interval_sqrt =
    "The image under sqrt and tanh: [f(inf), f(sup)] (both increase); sqrt needs inf >= 0, "
    "else Error::out_of_domain.";

// Interval_stack
inline constexpr const char *Interval_stack =
    "A batch of intervals of one dimension (and batch shape) as one.";

// Interval_sum
inline constexpr const char *Interval_sum =
    "The sum of the entries along dim (1: down the rows, a row result; 2: along the columns, "
    "a column result); default: 1, or 2 for a single row (CORA's sum). The bounds add.";

// Interval_sup
inline constexpr const char *Interval_sup = "The upper bound sup (batch..., elem...).";

// Interval_supremum
inline constexpr const char *Interval_supremum = "The upper bound (CORA's supremum).";

// Interval_tan
inline constexpr const char *Interval_tan =
    "The image under tan: [tan(inf), tan(sup)] where the box is narrower than pi and does not "
    "reach past a pole, else (-Inf, Inf), as CORA.";

// Interval_tanh
inline constexpr const char *Interval_tanh =
    "The hyperbolic tangent of the box, as an enclosing box.";

// Interval_times
inline constexpr const char *Interval_times =
    "The entrywise product with a box or with numbers (CORA's times, I .* F): the hull of the "
    "corner products, a corner 0 * Inf taken as 0; the operands broadcast (a 1 x 1 factor is "
    "a scalar).";

// Interval_transpose
inline constexpr const char *Interval_transpose =
    "The matrix of bounds transposed (CORA's transpose; the same as ctranspose for real "
    "bounds).";

// Interval_tril
inline constexpr const char *Interval_tril =
    "The lower (upper) triangular part of an interval matrix from the k-th diagonal on, k >= "
    "0; the other entries are [0, 0] (CORA's tril and triu).";

// Interval_triu
inline constexpr const char *Interval_triu =
    "The upper triangular part of the box of matrices from the K-th diagonal.";

// Interval_unbounded
inline constexpr const char *Interval_unbounded =
    "The box (-Inf, Inf)^n of n dimensions (CORA: interval.Inf).";

// Interval_unite
inline constexpr const char *Interval_unite =
    "The smallest box around this and I2 (CORA's or); an empty operand returns the other. "
    "With a point p, the box grown to contain p.";

// Interval_vertcat
inline constexpr const char *Interval_vertcat =
    "The intervals stacked (CORA's vertcat; a number is a point interval); they agree in the "
    "columns.";

// Interval_vertex_matrices
inline constexpr const char *Interval_vertex_matrices =
    "The distinct matrices with every entry at an end of its interval, one (K, rows, cols) "
    "tensor per batch member (the batch flattened), as CORA's intervalMatrix vertices; at "
    "most 20 entries.";

// Interval_volume
inline constexpr const char *Interval_volume =
    "The volume of the box, (batch...): the product of the widths, 0 for an empty or a "
    "degenerate box (CORA's volume_).";

// Interval_zonotope
inline constexpr const char *Interval_zonotope =
    "The zonotope with the center c and the generators diag(r), r the radius reaching both "
    "ends from c (CORA's zonotope); the generators of zero radius are dropped (those of zero "
    "radius in every member of a batch).";

// LevelSet
inline constexpr const char *LevelSet =
    "The level set {x | f_i(x) ~_i 0} of symbolic functions and their comparisons.";

// LevelSet_LevelSet
inline constexpr const char *LevelSet_LevelSet =
    "The constraints f_i(x) ops_i 0 of the n states (the variables of Expr, 0-based).";

// LevelSet_comp_ops
inline constexpr const char *LevelSet_comp_ops = "The comparison of each equation.";

// LevelSet_complement
inline constexpr const char *LevelSet_complement =
    "The complement of a single constraint with '<' or '<=': -f <= 0 or -f < 0 (CORA's not).";

// LevelSet_contains_2
inline constexpr const char *LevelSet_contains_2 =
    "Whether the level set contains the points, by the method.";

// LevelSet_empty
inline constexpr const char *LevelSet_empty =
    "The empty set (the constraint 1 <= 0) and the whole space (0 x - 1 <= 0) of n "
    "dimensions, as CORA's levelSet.empty and levelSet.Inf.";

// LevelSet_fun_han
inline constexpr const char *LevelSet_fun_han =
    "The constraints at the points x (..., n), one per row: the values (..., m) (CORA's "
    "funHan).";

// LevelSet_gradient
inline constexpr const char *LevelSet_gradient =
    "The derivative of constraint i with respect to state j (CORA's der.grad).";

// LevelSet_inf
inline constexpr const char *LevelSet_inf = "The level set of all of R^n.";

// LevelSet_intersect
inline constexpr const char *LevelSet_intersect =
    "A polynomial zonotope that holds the intersection with S (CORA's and_, \"approx\"; "
    "Kochdumper et al., HSCC 2020): f == 0 expanded to second order and solved for one state; "
    "the box if that is no tighter, none if empty. One '==' constraint only (see "
    "intersect.cpp).";

// LevelSet_is_intersecting_2
inline constexpr const char *LevelSet_is_intersecting_2 =
    "Whether the level set intersects the set S, by the method.";

// LevelSet_num_equations
inline constexpr const char *LevelSet_num_equations = "The number of equations.";

// LevelSet_split_equality
inline constexpr const char *LevelSet_split_equality =
    "The set split into its equality constraints and the others (CORA's splitEquality); None "
    "for a part without constraints.";

// LevelSet_tighten_domain
inline constexpr const char *LevelSet_tighten_domain =
    "The box I contracted to the points that can satisfy every constraint f_i = 0 (CORA's "
    "tightenDomain, \"forwardBackward\"): all constraints must be '=='. None if the contraction "
    "shows that no point of I satisfies them.";

// LinParamSys
inline constexpr const char *LinParamSys =
    "The linear system x' = A x + B u + c with A in a matrix set.";

// LinParamSys_A
inline constexpr const char *LinParamSys_A = "The matrix set A of the system.";

// LinParamSys_LinParamSys
inline constexpr const char *LinParamSys_LinParamSys =
    "x' = A x + B u + c for the matrices A (n, n) of the set; B (n, m) and c (n) optional.";

// LinParamSys_dim
inline constexpr const char *LinParamSys_dim =
    "The number of states n, and of inputs (the columns of B, 0 without B).";

// LinParamSys_reach
inline constexpr const char *LinParamSys_reach =
    "The reachable sets from problem.initial_set over the steps of t_final / time_step, for "
    "every u(t) in problem.input_set (needs B) if there is one. time_point is empty if the "
    "algorithm does not compute it.";

// LinParamSys_type
inline constexpr const char *LinParamSys_type = "Whether the parameters are constant or varying.";

// LinearARX
inline constexpr const char *LinearARX =
    "The linear ARX model y(k) = sum_i A_i y(k-i) + sum_i B_i u(k-i).";

// LinearARX_A_bar
inline constexpr const char *LinearARX_A_bar = "The output matrices A-bar of the state-space form.";

// LinearARX_B_bar
inline constexpr const char *LinearARX_B_bar = "The input matrices B-bar of the state-space form.";

// LinearARX_LinearARX
inline constexpr const char *LinearARX_LinearARX =
    "The model of the output matrices A_bar (p, q, q), the input matrices B_bar (p + 1, q, m) "
    "and the sampling time.";

// LinearARX_compute_go
inline constexpr const char *LinearARX_compute_go =
    "The GO model of `steps` time points (CORA's computeGO): C (K, q, p q) maps the window of "
    "the first p outputs, D (K, K, q, m) the inputs; A, B the same for the window of the last "
    "p outputs (zero before step p - 1). Given y0 (M, p, q) and u (M, K, m), the nominal "
    "outputs.";

// LinearARX_dim
inline constexpr const char *LinearARX_dim = "The window p q of outputs.";

// LinearARX_identify
inline constexpr const char *LinearARX_identify =
    "The model of order p fit to the outputs (else the states) of trajectories, resampled at "
    "time_step (default: their mean step) (CORA's identify).";

// LinearARX_input_dim
inline constexpr const char *LinearARX_input_dim = "The number m of inputs.";

// LinearARX_order
inline constexpr const char *LinearARX_order = "The order p of the model (CORA's n_p).";

// LinearARX_output_dim
inline constexpr const char *LinearARX_output_dim = "The number q of outputs.";

// LinearARX_reach
inline constexpr const char *LinearARX_reach =
    "The reachable outputs at the multiples of the sampling time (CORA's reach), in "
    "time_point: from the window problem.initial_set of the first p outputs (p q) under u_nom "
    "+ U, the noise V entering as an input with B_0 = I (CORA's augment_u_with_v). Exact.";

// LinearARX_simulate
inline constexpr const char *LinearARX_simulate =
    "Runs from the first p outputs y0 (M, p, q) (or (p, q)) over t_final / time_step steps "
    "under the inputs u: one vector, (K, m) or (M, K, m), K = steps + 1 (steps if B_0 = 0) "
    "(CORA's simulate). The runs as a Trajectory with u and y.";

// LinearARX_time_step
inline constexpr const char *LinearARX_time_step = "The sampling time of the model.";

// LinearReset
inline constexpr const char *LinearReset = "The reset x+ = A x + B u + c of a transition.";

// LinearReset_A
inline constexpr const char *LinearReset_A = "The matrix A of the reset.";

// LinearReset_LinearReset
inline constexpr const char *LinearReset_LinearReset =
    "x+ = A x + B u + c; A (n+, n), B (n+, m) and c (n+) are optional single matrices.";

// LinearReset_evaluate
inline constexpr const char *LinearReset_evaluate =
    "The image A X + B U + c of a zonotope or a zonotope bundle X; U (a zonotope of the "
    "input) enters only with B.";

// LinearSys
inline constexpr const char *LinearSys = "The linear system x' = A x + B u, y = C x.";

// LinearSysDT
inline constexpr const char *LinearSysDT =
    "The discrete-time linear system x(k+1) = A x + B u + c + E w.";

// LinearSysDT_A
inline constexpr const char *LinearSysDT_A = "The state matrix A (n, n).";

// LinearSysDT_B
inline constexpr const char *LinearSysDT_B = "The input matrix B (n, m), if there is one.";

// LinearSysDT_C
inline constexpr const char *LinearSysDT_C = "The output matrix C (p, n), if there is one.";

// LinearSysDT_D
inline constexpr const char *LinearSysDT_D = "The feedthrough matrix D (p, m), if there is one.";

// LinearSysDT_E
inline constexpr const char *LinearSysDT_E = "The disturbance matrix E (n, r), if there is one.";

// LinearSysDT_F
inline constexpr const char *LinearSysDT_F = "The noise matrix F (p, s), if there is one.";

// LinearSysDT_LinearSysDT_2
inline constexpr const char *LinearSysDT_LinearSysDT_2 =
    "The full system; an absent matrix is described above (CORA's argument order).";

// LinearSysDT_c
inline constexpr const char *LinearSysDT_c = "The constant offset c (n), if there is one.";

// LinearSysDT_compute_go
inline constexpr const char *LinearSysDT_compute_go =
    "The GO matrices of `steps` time points and, given the nominal initial states x0 (M, n) "
    "and inputs u (M, K_u, m), the nominal run (CORA's computeGO).";

// LinearSysDT_dim
inline constexpr const char *LinearSysDT_dim = "The number n of states.";

// LinearSysDT_input_dim
inline constexpr const char *LinearSysDT_input_dim = "The number m of inputs (0 without B and D).";

// LinearSysDT_k
inline constexpr const char *LinearSysDT_k = "The output offset k (p), if there is one.";

// LinearSysDT_output_dim
inline constexpr const char *LinearSysDT_output_dim = "The number p of outputs.";

// LinearSysDT_output_set
inline constexpr const char *LinearSysDT_output_set =
    "The outputs of the reachable states R: time_point[k] = output_set(R.time_point[k], "
    "problem, k) (CORA's outputSet at every time point).";

// LinearSysDT_reach
inline constexpr const char *LinearSysDT_reach =
    "The reachable states at the multiples of the sampling time (CORA's reach, linAlg "
    "\"standard\"): time_point, from problem.initial_set under u_nom + U and W; the outputs, "
    "under V, are output_set(R, problem).";

// LinearSysDT_simulate
inline constexpr const char *LinearSysDT_simulate =
    "Runs from the rows of x0 (M, n) over t_final / time_step steps under the inputs u, the "
    "disturbances w and the noise v: each one vector, (steps, .) or (steps + 1, .) per step, "
    "or with a leading M per run (CORA's simulate). The runs as a Trajectory with x and y.";

// LinearSysDT_time_step
inline constexpr const char *LinearSysDT_time_step = "The sampling time of the system.";

// LinearSys_A
inline constexpr const char *LinearSys_A = "The dense A (formed on first use for a sparse system).";

// LinearSys_B
inline constexpr const char *LinearSys_B = "The input matrix B (n, m), if there is one.";

// LinearSys_C
inline constexpr const char *LinearSys_C = "The output matrix C (p, n), if there is one.";

// LinearSys_LinearSys
inline constexpr const char *LinearSys_LinearSys = "The autonomous system x' = A x, A (..., n, n).";

// LinearSys_affine_solution
inline constexpr const char *LinearSys_affine_solution =
    "The homogeneous solution plus the constant input u (n) (CORA's affineSolution).";

// LinearSys_canonical_form
inline constexpr const char *LinearSys_canonical_form =
    "The system with B = I, the centered input set B (U - c) and the constant input B (c + "
    "u_vec) (CORA's canonicalForm); u_vec (m, steps) is one constant input per step (default "
    "0).";

// LinearSys_correction_matrix_input
inline constexpr const char *LinearSys_correction_matrix_input =
    "The interval matrix G(A, time_step, taylor_terms) that encloses the curvature of the "
    "input solution: multiplied with u, it bounds what the input does between two time "
    "points.";

// LinearSys_correction_matrix_state
inline constexpr const char *LinearSys_correction_matrix_state =
    "The interval matrix F(A, time_step, taylor_terms) that encloses the curvature of the "
    "trajectories between two time points when multiplied with the set at the first.";

// LinearSys_dim
inline constexpr const char *LinearSys_dim = "The number of states n.";

// LinearSys_error_solution_adaptive
inline constexpr const char *LinearSys_error_solution_adaptive =
    "The error that the input solution picks up over a step, enclosed adaptively (CORA's "
    "errorSolution_adaptive): the Taylor series of Vdyn is cut where the gain falls below "
    "zeta_tabs, or at taylor_terms >= 2 if given.";

// LinearSys_expm_remainder
inline constexpr const char *LinearSys_expm_remainder =
    "The error box [-W, W] of the series sum_{i<=taylor_terms} |A|^i dt^i / i! against e^{|A| "
    "dt}; multiplied with dt it bounds the truncated series of the input.";

// LinearSys_generate_random
inline constexpr const char *LinearSys_generate_random =
    "A random system with B (n, m), C (p, n) and the eigenvalues of A in a box of the complex "
    "plane (CORA's generateRandom): n in 4..10, m in 1..3, p in 1..2 by default, the real "
    "parts in real_interval and the imaginary parts up to the smaller bound of "
    "imaginary_interval.";

// LinearSys_homogeneous_solution
inline constexpr const char *LinearSys_homogeneous_solution =
    "e^{A dt} X, the enclosure of the step and F X (CORA's homogeneousSolution); CORA's "
    "blocks argument is what alg::Decomposition uses.";

// LinearSys_identify
inline constexpr const char *LinearSys_identify =
    "The system x' = A x + B u + c fit to trajectories (CORA's identify), resampled at their "
    "mean time step; c comes apart, as LinearSys has no constant input.";

// LinearSys_init_reach
inline constexpr const char *LinearSys_init_reach =
    "The first step of the algorithm \"standard\" or \"wrapping_free\" from Rinit with the input "
    "set U and the constant input u_trans (m) (CORA's initReach); post continues from its "
    "state.";

// LinearSys_is_canonical_form
inline constexpr const char *LinearSys_is_canonical_form =
    "Whether B = I and C = I (square, equal entries; without B, never; without C, as C = I), "
    "the form canonical_form produces (CORA's isCanonicalForm).";

// LinearSys_isequal
inline constexpr const char *LinearSys_isequal =
    "Equal if the matrices agree entrywise (A, B, C), up to tol (default: the repository "
    "tolerance); operator== and != use the default.";

// LinearSys_linear_sys_dt
inline constexpr const char *LinearSys_linear_sys_dt =
    "The system sampled with the step time_step, inputs held over a step (CORA's "
    "linearSysDT): e^{A dt} and the integral of e^{A s} B over the step, from one exponential "
    "of [A B; 0 0].";

// LinearSys_nonlinear_sys
inline constexpr const char *LinearSys_nonlinear_sys =
    "The system as a NonlinearSys, x' = A x (CORA's nonlinearSys); NonlinearSys has no inputs "
    "and no output map, so a system with B or a C other than the identity is refused with "
    "Error::not_supported. Not a batch of systems.";

// LinearSys_one_step
inline constexpr const char *LinearSys_one_step =
    "One step of reach from X with the input set U and the constant input u (n) (CORA's "
    "oneStep). CORA's blocks argument is what alg::Decomposition uses; here the state is one "
    "block. Not a batch of systems.";

// LinearSys_output_set
inline constexpr const char *LinearSys_output_set =
    "The output sets y = C x of every set of R (R itself without C), as CORA's outputSet.";

// LinearSys_particular_solution_constant
inline constexpr const char *LinearSys_particular_solution_constant =
    "The solution of one step for a constant input in U (CORA's particularSolution_constant): "
    "A^-1 (e^{A dt} - I) U if A is invertible, else the truncated series. Not a batch.";

// LinearSys_particular_solution_time_varying
inline constexpr const char *LinearSys_particular_solution_time_varying =
    "The solution at the end of the step of the input u(t) in U, whose terms A^i are kept "
    "apart (CORA's particularSolution_timeVarying); U is a set of the state space.";

// LinearSys_post
inline constexpr const char *LinearSys_post =
    "The step after state (CORA's post): the algorithm of alg, whose time_step and "
    "taylor_terms are those of init_reach.";

// LinearSys_reach
inline constexpr const char *LinearSys_reach =
    "The reachable sets from problem.initial_set over ceil(t_final / time_step) steps, for "
    "every u(t) in problem.input_set (needs B) if there is one.";

// LinearSys_simulate
inline constexpr const char *LinearSys_simulate =
    "Trajectories from the points initial_state (..., N, n) at the times k*time_step, k = "
    "0..steps: exact, with the constant inputs (needs B) as rows (N, m) or one vector (m) if "
    "given. One trajectory per start point (leading dimensions flattened, row-major).";

// LinearSys_simulate_random
inline constexpr const char *LinearSys_simulate_random =
    "simulate from `points` random points of initial_set (any set), with as many random "
    "constant inputs of input_set if given; rng makes the points repeatable.";

// LinearSys_trajectory_error
inline constexpr const char *LinearSys_trajectory_error =
    "The error of the trajectories of x' = A x + u from R0 against their linearization at "
    "t_c, for t in [t_min, t_max] (CORA's trajectoryError); f holds the flow (dim) at the "
    "start and the end (one entry: the same), the series stops at `order` >= 1; u and n are "
    "vectors (dim).";

// LinearSys_validate
inline constexpr const char *LinearSys_validate =
    "Checks a problem against the system, as reach does: the initial set, the input set and "
    "t_final. Algorithms registered from Python get the same checks.";

// LinearSys_verify
inline constexpr const char *LinearSys_verify =
    "Whether every specification holds for the outputs y = C x (+ B u reached from the "
    "initial set and the input set) up to t_final. `specs` are over the output space.";

// Linearized
inline constexpr const char *Linearized =
    "The affine system of a step (CORA's linearize: linsys, linParams and linError): x' = A x "
    "+ u with u in U + u_const, expanded at (x_star, u_star).";

// Linearized_U
inline constexpr const char *Linearized_U =
    "B (U - u_star) without its center (CORA's linParams.U)";

// Linearized_f0
inline constexpr const char *Linearized_f0 = "f at the expansion point (n) (CORA's f0)";

// Linearized_sys
inline constexpr const char *Linearized_sys =
    "x' = A x with the input u in the state space (B = I)";

// Linearized_u_const
inline constexpr const char *Linearized_u_const =
    "f0 plus that center (n) (CORA's linParams.uTrans)";

// Linearized_u_star
inline constexpr const char *Linearized_u_star = "the expansion input (m) (CORA's p.u)";

// Linearized_x_star
inline constexpr const char *Linearized_x_star = "the expansion point (n) (CORA's p.x)";

// Location
inline constexpr const char *Location =
    "A location of a hybrid automaton: an invariant, the transitions that leave it and a "
    "flow.";

// Location_Location
inline constexpr const char *Location_Location =
    "The flow x' = A x + B u + c of `flow` (without an output map C) and the constant input c "
    "(n, 1; none: zero) inside `invariant`, left by `transitions`.";

// Location_Location_2
inline constexpr const char *Location_Location_2 =
    "The flow x' = A x + B u + c of a linear parametric system, with its own c.";

// Location_c
inline constexpr const char *Location_c = "The constant offset c of the flow.";

// Location_dim
inline constexpr const char *Location_dim = "The number of states.";

// Location_flow
inline constexpr const char *Location_flow = "The flow of the location.";

// Location_invariant
inline constexpr const char *Location_invariant = "The invariant of the location.";

// Location_name
inline constexpr const char *Location_name = "The name of the location.";

// Location_transitions
inline constexpr const char *Location_transitions = "The transitions that leave the location.";

// Loss
inline constexpr const char *Loss = "A training method as a composable loss over a batch.";

// Loss_at_points
inline constexpr const char *Loss_at_points =
    "The loss at points (the validation loss): the objective of the method on the outputs.";

// Loss_set_progress
inline constexpr const char *Loss_set_progress =
    "The progress of the noise's ramp-up in [0, 1] (kappa of gowal ramps down with it).";

// NetworkSystemDT
inline constexpr const char *NetworkSystemDT =
    "CORA's nonlinearSysDT of a network: the state x stays, the output is y = f(x, u) with an "
    "offset u_k added to the bias of each layer k (nonlinear_sys_dt.cpp), and C = dy / dx, D "
    "= dy / du.";

// NetworkSystemDT_next_state
inline constexpr const char *NetworkSystemDT_next_state =
    "The next state: the state x (CORA's `@(x, u) x`, step size 1).";

// NetworkSystemDT_num_inputs
inline constexpr const char *NetworkSystemDT_num_inputs = "The number of inputs.";

// NetworkSystemDT_num_outputs
inline constexpr const char *NetworkSystemDT_num_outputs = "The number of outputs.";

// NetworkSystemDT_num_states
inline constexpr const char *NetworkSystemDT_num_states = "The number of states.";

// NetworkSystemDT_output
inline constexpr const char *NetworkSystemDT_output =
    "The output y = f(x, u) (out) of the state x (in) and the offsets u.";

// NetworkSystemDT_output_jacobian_u
inline constexpr const char *NetworkSystemDT_output_jacobian_u =
    "D = dy / du (out, inputs): the block of layer k is the Jacobian of the output by that "
    "layer's pre-activation.";

// NetworkSystemDT_output_jacobian_x
inline constexpr const char *NetworkSystemDT_output_jacobian_x =
    "C = dy / dx (out, in), the network's Jacobian at x.";

// NeurNetContrSys
inline constexpr const char *NeurNetContrSys =
    "A plant controlled by a neural network that is sampled every dt.";

// NeurNetContrSys_dim
inline constexpr const char *NeurNetContrSys_dim = "The number n of states of the plant.";

// NeurNetContrSys_dt
inline constexpr const char *NeurNetContrSys_dt = "The sampling time dt of the controller.";

// NeurNetContrSys_reach
inline constexpr const char *NeurNetContrSys_reach =
    "The reachable sets from X0 with the external input set U (none: no external input) up to "
    "t_final, on zonotopes or on polynomial zonotopes.";

// NeurNetContrSys_simulate
inline constexpr const char *NeurNetContrSys_simulate =
    "The runs from the points x0 (N, n) with a constant external input u (N, n_ext) or "
    "(n_ext) per run, sampled every time_step (at most dt) with the network output held over "
    "a period.";

// NeurNetContrSys_verify
inline constexpr const char *NeurNetContrSys_verify =
    "CORA's verify: random simulations, a violating one is reached from its start (FALSIFIED "
    "if that reach does not verify), else the whole set is reached with the specifications, "
    "and split as `split` says if that does not verify (VERIFIED if every piece does).";

// NeuralNetwork
inline constexpr const char *NeuralNetwork =
    "A feed-forward network of affine layers and activations, on points and sets.";

// NeuralNetwork_NeuralNetwork_3
inline constexpr const char *NeuralNetwork_NeuralNetwork_3 =
    "The same with the activation of every layer (one per layer, the last one included).";

// NeuralNetwork_composite_layer
inline constexpr const char *NeuralNetwork_composite_layer =
    "CORA's nnCompositeLayer: the branches (blocks whose sources are -1 for the input, or "
    "their own layers) on the same input of input_size values, their outputs added or "
    "concatenated along concat_dim of the output shapes (default: flat vectors), as a graph.";

// NeuralNetwork_compute_reduced_network
inline constexpr const char *NeuralNetwork_compute_reduced_network =
    "CORA's computeReducedNetwork of the normal form: neurons whose output range lies within "
    "a bucket's tolerance are merged away, their range added to the next layer as an "
    "interval; the set X through the reduced network is in the result (a chain of ReLU, "
    "sigmoid, tanh).";

// NeuralNetwork_evaluate
inline constexpr const char *NeuralNetwork_evaluate =
    "The outputs at the points, the rows of x (N, in): (N, out).";

// NeuralNetwork_evaluate_taylm
inline constexpr const char *NeuralNetwork_evaluate_taylm =
    "The outputs on Taylor models, one per input (CORA's evaluateTaylm): per neuron the "
    "polynomial of poly_method and orders over its bounds, the error as the remainder. A "
    "chain.";

// NeuralNetwork_exp_layer
inline constexpr const char *NeuralNetwork_exp_layer =
    "CORA's nnExpLayer on n values: exp of each, after the layer `previous`.";

// NeuralNetwork_find_region_polys
inline constexpr const char *NeuralNetwork_find_region_polys =
    "CORA's findRegionPolys: regions of [-inf, inf] with a polynomial of the order each (the "
    "regression fit) whose error is below tol, from (pStart, dStart) below l_max to (pEnd, "
    "dEnd) above u_max.";

// NeuralNetwork_group_sort_layer
inline constexpr const char *NeuralNetwork_group_sort_layer =
    "CORA's nnGroupSortLayer on n values: groups of group_size consecutive neurons sorted "
    "ascending. Points and backprop only (CORA has no set version either).";

// NeuralNetwork_input_dim
inline constexpr const char *NeuralNetwork_input_dim = "The number of inputs.";

// NeuralNetwork_inv_sqrt_root_layer
inline constexpr const char *NeuralNetwork_inv_sqrt_root_layer =
    "The block of the inverse square root with n inputs, after the layer previous.";

// NeuralNetwork_max_pool2d_layer
inline constexpr const char *NeuralNetwork_max_pool2d_layer =
    "CORA's nnMaxPool2DLayer on the input (channels, height, width) in C order, for a pool "
    "(kh, kw): max(a, b) = b + relu(a - b) over the window's items in pairs, round by round "
    "(an empty stride is the pool size, as CORA's).";

// NeuralNetwork_merge_buckets
inline constexpr const char *NeuralNetwork_merge_buckets =
    "CORA's getMergeBuckets of an activation layer: its values at -inf and inf that are "
    "finite (the ReLU's: 0).";

// NeuralNetwork_nonlinear_sys_dt
inline constexpr const char *NeuralNetwork_nonlinear_sys_dt =
    "The network as a discrete-time system (CORA's nonlinearSysDT): see NetworkSystemDT.";

// NeuralNetwork_num_neurons
inline constexpr const char *NeuralNetwork_num_neurons =
    "The number of neurons in front of each layer and after the last, (num_layers + 1) "
    "entries (CORA's getNumNeurons).";

// NeuralNetwork_num_params
inline constexpr const char *NeuralNetwork_num_params =
    "The learnable parameters of a dense network: the entries of all W and b (CORA's "
    "getNumParams).";

// NeuralNetwork_output_dim
inline constexpr const char *NeuralNetwork_output_dim = "The number of outputs.";

// NeuralNetwork_reduce_generators
inline constexpr const char *NeuralNetwork_reduce_generators =
    "CORA's nnGeneratorReductionLayer.evaluateZonotopeBatch: of the batch's generators keep "
    "the max_gens - n first of the ascending lengths (CORA's order), the others become the "
    "box diag(sum |g|); (B, max_gens, n). A batch with at most max_gens - n generators is "
    "kept.";

// NeuralNetwork_root_layer
inline constexpr const char *NeuralNetwork_root_layer =
    "CORA's nnRootLayer, sqrt x (x >= 0), and nnInvSqrtRootLayer, x^(-1/2) (x > 0), on n "
    "values.";

// NeuralNetwork_sensitivity
inline constexpr const char *NeuralNetwork_sensitivity =
    "The Jacobian (out, in) of the network at the point x (in), by the chain rule (CORA's "
    "calcSensitivity of one point, whose mean(abs(S), 1) is the sensitivity of each input).";

// NeuralNetwork_softmax_layer
inline constexpr const char *NeuralNetwork_softmax_layer =
    "CORA's nnSoftmaxLayer on n values, exp(x_i - max x) / sum_j exp(x_j - max x): as 1 / "
    "sum_j exp(x_j - x_i), the differences exp layer then the sums and 1 / max(s, 1), which "
    "is the same function (two layers).";

// NeuralNetwork_softplus_layer
inline constexpr const char *NeuralNetwork_softplus_layer =
    "CORA's nnSoftPlusLayer on n values, log(1 + e^(k x)) / k: k x, softplus, 1 / k "
    "(sharpness k > 0; two layers unless k is 1).";

// NonlinDASys
inline constexpr const char *NonlinDASys =
    "The differential-algebraic system x' = f(x, y, u), 0 = g(x, y, u).";

// NonlinDASys_NonlinDASys
inline constexpr const char *NonlinDASys_NonlinDASys =
    "The system of n states, m inputs and p algebraic variables; f and g are called once, "
    "here.";

// NonlinDASys_consistent_initial_state
inline constexpr const char *NonlinDASys_consistent_initial_state =
    "The algebraic variables y with g(x0, y, u0) = 0 by Newton's method from y0 (CORA's "
    "consistentInitialState): the end point is the last Newton step, taken when its 2-norm is "
    "below 1e-10.";

// NonlinDASys_constraint_dim
inline constexpr const char *NonlinDASys_constraint_dim = "The number p of constraints.";

// NonlinDASys_dim
inline constexpr const char *NonlinDASys_dim = "The number n of states.";

// NonlinDASys_input_dim
inline constexpr const char *NonlinDASys_input_dim = "The number m of inputs.";

// NonlinDASys_reach
inline constexpr const char *NonlinDASys_reach =
    "The reachable sets from problem.initial_set with the piecewise constant inputs "
    "problem.input (a row per step), the input set and the guess y0_guess; the Lagrange "
    "remainder of a decomposition (CORA's options.index) is that of its parts. `algebraic` is "
    "per step.";

// NonlinDASys_simulate
inline constexpr const char *NonlinDASys_simulate =
    "A trajectory from the state x0 with the algebraic variables made consistent from "
    "y_guess, under the constant input u (vectors n, p, m): the classical Runge-Kutta method, "
    "y solved at every stage. The Trajectory holds the states x and, as y, the algebraic "
    "variables.";

// NonlinDASys_steady_state
inline constexpr const char *NonlinDASys_steady_state =
    "The state and the algebraic variables with f = 0 and g = 0 at u0 by Newton's method on "
    "the stacked system from (x0, y0) (CORA's steadyState).";

// NonlinearARX
inline constexpr const char *NonlinearARX =
    "The nonlinear ARX model y(k) = f(y(k-p..k-1), u(k-p..k)).";

// NonlinearARX_NonlinearARX
inline constexpr const char *NonlinearARX_NonlinearARX =
    "The model y(k) = f(window, inputs) of q outputs, m inputs and order p; f is called once.";

// NonlinearARX_compute_go
inline constexpr const char *NonlinearARX_compute_go =
    "The GO model of `steps` time points of the model linearized along the run from y0 (p, q) "
    "under u (K, m) (CORA's computeGO): C, D as LinearARX::compute_go, E (K, K, q, q) and F "
    "(K, K, p q, q) the maps of the linearization errors l(j), the nominal outputs y (1, K, "
    "q).";

// NonlinearARX_dim
inline constexpr const char *NonlinearARX_dim = "The window p q of past outputs.";

// NonlinearARX_identify
inline constexpr const char *NonlinearARX_identify =
    "The model y(k) = Theta phi(window, inputs) of order p fit to the outputs (else the "
    "states) of trajectories resampled at time_step (default: the mean step); CORA identifies "
    "the model by genetic programming, here by the algorithms of NonlinearSysDT::identify.";

// NonlinearARX_input_dim
inline constexpr const char *NonlinearARX_input_dim = "The number m of inputs.";

// NonlinearARX_next_output
inline constexpr const char *NonlinearARX_next_output =
    "f at the rows of windows (N, p q) and inputs (N, (p + 1) m) (CORA's mFile): (N, q).";

// NonlinearARX_nonlinear_sys_dt
inline constexpr const char *NonlinearARX_nonlinear_sys_dt =
    "The model as a NonlinearSysDT (CORA's nonlinearSysDT): the state is the window, the "
    "input the p + 1 latest inputs, x+ = [the window without its oldest output; f(x, u)].";

// NonlinearARX_order
inline constexpr const char *NonlinearARX_order = "The order p of the model (CORA's n_p).";

// NonlinearARX_output_dim
inline constexpr const char *NonlinearARX_output_dim = "The number q of outputs.";

// NonlinearARX_reach
inline constexpr const char *NonlinearARX_reach =
    "The reachable outputs (CORA's reach): the window of the first p outputs "
    "problem.initial_set (p q) under u_nom + U, by the reach of the state-space form [window; "
    "u(k-p..k-1)] with the input u(k), linearized at every step (NonlinearSysDT::post): the "
    "outputs, in time_point.";

// NonlinearARX_simulate
inline constexpr const char *NonlinearARX_simulate =
    "Runs from the first p outputs y0 (M, p, q) (or (p, q)) over t_final / time_step steps "
    "under the inputs u ((m), (K, m) or (M, K, m), K = steps + 1) (CORA's simulate): u and y.";

// NonlinearARX_time_step
inline constexpr const char *NonlinearARX_time_step = "The sampling time of the model.";

// NonlinearStep
inline constexpr const char *NonlinearStep =
    "One step of reach: the set over the step and at its end, and the linearization error "
    "that the next step starts from (CORA's Rnext.ti, Rnext.tp.set and Rnext.tp.error).";

// NonlinearStep_error
inline constexpr const char *NonlinearStep_error = "The linearization error.";

// NonlinearStep_time_interval
inline constexpr const char *NonlinearStep_time_interval = "The set over the step.";

// NonlinearStep_time_point
inline constexpr const char *NonlinearStep_time_point = "The set at the end of the step.";

// NonlinearSys
inline constexpr const char *NonlinearSys = "The nonlinear system x' = f(x, u).";

// NonlinearSysDT
inline constexpr const char *NonlinearSysDT =
    "The discrete-time nonlinear system x(k+1) = f(x(k), u(k)).";

// NonlinearSysDT_NonlinearSysDT_3
inline constexpr const char *NonlinearSysDT_NonlinearSysDT_3 =
    "The same with the output equation y = g(x, u) of r components.";

// NonlinearSysDT_dim
inline constexpr const char *NonlinearSysDT_dim = "The number n of states.";

// NonlinearSysDT_input_dim
inline constexpr const char *NonlinearSysDT_input_dim = "The number m of inputs.";

// NonlinearSysDT_next_state
inline constexpr const char *NonlinearSysDT_next_state =
    "f at x and the input u (CORA's mFile): rows (N, n) and (N, m) or (m), or vectors.";

// NonlinearSysDT_output
inline constexpr const char *NonlinearSysDT_output = "g at x and u (CORA's out_mFile).";

// NonlinearSysDT_output_dim
inline constexpr const char *NonlinearSysDT_output_dim = "The number p of outputs.";

// NonlinearSysDT_output_set
inline constexpr const char *NonlinearSysDT_output_set =
    "The output sets of the reachable sets R of `problem`: time_point[k] the outputs at the "
    "states time_point[k], error[k] their errors (CORA's outputSet at every time point; the "
    "states themselves and no error if alg.compute_output_set is off).";

// NonlinearSysDT_post
inline constexpr const char *NonlinearSysDT_post =
    "The step from R with the input set U (CORA's post and linReach): linearized at the "
    "center of R; the set after the step, reduced, and the error that was added (CORA's Rnext "
    "and Verror.L_x): auto [X, error] = sys.post(R, U, alg).";

// NonlinearSysDT_reach
inline constexpr const char *NonlinearSysDT_reach =
    "The reachable states from problem.initial_set under problem.input_set at the times "
    "k*time_step, k = 0..t_final/time_step: time_point, with the errors of the linearization "
    "in `error` (CORA's Verror.L_x, the first being 0); the outputs are output_set(R, ...).";

// NonlinearSysDT_simulate
inline constexpr const char *NonlinearSysDT_simulate =
    "The trajectories from the rows of initial_state (N, n) under a constant input or the "
    "signal input_signal (CORA's u), at the times k*time_step; t_final is a multiple of the "
    "sampling time. With problem.with_output also the outputs y(k).";

// NonlinearSysDT_time_step
inline constexpr const char *NonlinearSysDT_time_step = "The sampling time of the system.";

// NonlinearSys_NonlinearSys_2
inline constexpr const char *NonlinearSys_NonlinearSys_2 =
    "The system x' = f(x, u) with n states and m inputs; f is called once, here.";

// NonlinearSys_dim
inline constexpr const char *NonlinearSys_dim = "The number n of states.";

// NonlinearSys_init_reach
inline constexpr const char *NonlinearSys_init_reach =
    "The first step of reach from R0 (CORA's initReach); post continues from it.";

// NonlinearSys_input_dim
inline constexpr const char *NonlinearSys_input_dim = "The number m of inputs.";

// NonlinearSys_linearize
inline constexpr const char *NonlinearSys_linearize =
    "The affine system of a step from R with the input set U (CORA's linearize): expanded at "
    "the center of R moved by half a step of the flow, and at the center of U.";

// NonlinearSys_post
inline constexpr const char *NonlinearSys_post =
    "The step after `step` (CORA's post): as init_reach, then both sets are reduced.";

// NonlinearSys_reach
inline constexpr const char *NonlinearSys_reach =
    "The reachable sets from problem.initial_set with the input set problem.input_set.";

// NonlinearSys_simulate
inline constexpr const char *NonlinearSys_simulate =
    "Trajectories from the points initial_state (N, n) at the times k*time_step, k = "
    "0..steps, with the constant input `input` (N, m) or (m); one trajectory per start point.";

// NonlinearSys_simulate_random
inline constexpr const char *NonlinearSys_simulate_random =
    "simulate from `points` random points of initial_set (any set), each with a constant "
    "random input of input_set; rng makes them repeatable.";

// OneStep
inline constexpr const char *OneStep =
    "One step of reach (CORA's Rtp, Rti, Htp, Hti, PU, Pu, C_state, C_input): the reachable "
    "sets at the end and over the step, then the homogeneous solutions (time point, "
    "interval), the time-varying and the constant part of the input, and the two curvatures.";

// OneStep_constant
inline constexpr const char *OneStep_constant = "The constant part of the input solution.";

// OneStep_homogeneous_time_interval
inline constexpr const char *OneStep_homogeneous_time_interval =
    "The homogeneous solution over the step.";

// OneStep_homogeneous_time_point
inline constexpr const char *OneStep_homogeneous_time_point =
    "The homogeneous solution at the end of the step.";

// OneStep_input_curvature
inline constexpr const char *OneStep_input_curvature = "The curvature error of the input.";

// OneStep_state_curvature
inline constexpr const char *OneStep_state_curvature = "The curvature error of the state.";

// OneStep_time_interval
inline constexpr const char *OneStep_time_interval = "The solution over the step.";

// OneStep_time_point
inline constexpr const char *OneStep_time_point = "The solution at the end of the step.";

// OneStep_time_varying
inline constexpr const char *OneStep_time_varying = "The time-varying part of the input solution.";

// OptimizerOptions
inline constexpr const char *OptimizerOptions =
    "CORA's nnSGDOptimizer or nnAdamOptimizer, mapped onto torch's SGD and Adam "
    "(optimizer.h). The weight decay lambda is torch's coupled L2 weight_decay (also Adam's, "
    "not AdamW's decoupled one).";

// OptimizerOptions_adam
inline constexpr const char *OptimizerOptions_adam =
    "CORA's nnAdamOptimizer(lr, beta1, beta2, epsilon, lambda, amsgrad).";

// OptimizerOptions_lr
inline constexpr const char *OptimizerOptions_lr = "The learning rate.";

// OptimizerOptions_sgd
inline constexpr const char *OptimizerOptions_sgd = "CORA's nnSGDOptimizer(lr, momentum, lambda).";

// PolyLevelSet
inline constexpr const char *PolyLevelSet =
    "The polynomial equalities A x^R = b on factors, as CORALean's PolyLevelSet.";

// PolyLevelSet_A
inline constexpr const char *PolyLevelSet_A = "The matrix A of the constraints A x^R = b.";

// PolyLevelSet_PolyLevelSet
inline constexpr const char *PolyLevelSet_PolyLevelSet =
    "The rows A mu_R(x) = b of p factors: A (m, q), b (m), R one exponent column per "
    "monomial.";

// PolyLevelSet_b
inline constexpr const char *PolyLevelSet_b = "The offset b of the equalities.";

// PolyLevelSet_cart_prod
inline constexpr const char *PolyLevelSet_cart_prod =
    "Both systems, each on its own block of factors (CORALean's cartProd).";

// PolyLevelSet_compact
inline constexpr const char *PolyLevelSet_compact =
    "The monomials of equal exponents merged into the one of the least index, each sum from "
    "the last to the first (CORALean's compact; PolyZonotope::compact_gens of lhs).";

// PolyLevelSet_contains
inline constexpr const char *PolyLevelSet_contains =
    "Whether the points x (N, p) are in the box and meet every row within tol (LevelSet's "
    "test).";

// PolyLevelSet_get_subset
inline constexpr const char *PolyLevelSet_get_subset =
    "The rows at x_k = cen + rad x_k: every monomial expanded binomially in x_k, one column "
    "per power of each monomial, nothing merged (CORALean's getSubset).";

// PolyLevelSet_level_set
inline constexpr const char *PolyLevelSet_level_set =
    "The rows as a level set of the p factors, each row an equation.";

// PolyLevelSet_lhs
inline constexpr const char *PolyLevelSet_lhs =
    "The polynomial A mu_R(x) - b as a polynomial zonotope of the m rows over the factors "
    "ids: center -b, one dependent generator per monomial (a column of A), nothing merged.";

// PolyLevelSet_num_rows
inline constexpr const char *PolyLevelSet_num_rows =
    "The rows m, the monomials q and the factors p.";

// PolyLevelSet_num_vars
inline constexpr const char *PolyLevelSet_num_vars = "The number of variables.";

// PolyZonotope
inline constexpr const char *PolyZonotope =
    "The polynomial zonotope {c + G x^E + GI y} of a center, dependent and independent "
    "generators.";

// PolyZonotope_PolyZonotope
inline constexpr const char *PolyZonotope_PolyZonotope =
    "The polynomial zonotope of another set class: CORA defines them by vertices or Taylor "
    "models, Error::not_supported.";

// PolyZonotope_PolyZonotope_10
inline constexpr const char *PolyZonotope_PolyZonotope_10 =
    "The box as a polynomial zonotope with one dependent generator per dimension.";

// PolyZonotope_PolyZonotope_2
inline constexpr const char *PolyZonotope_PolyZonotope_2 =
    "The polynomial zonotope that holds a capsule.";

// PolyZonotope_PolyZonotope_3
inline constexpr const char *PolyZonotope_PolyZonotope_3 =
    "The polynomial zonotope that holds an ellipsoid.";

// PolyZonotope_PolyZonotope_4
inline constexpr const char *PolyZonotope_PolyZonotope_4 =
    "The polynomial zonotope that holds a polytope.";

// PolyZonotope_PolyZonotope_5
inline constexpr const char *PolyZonotope_PolyZonotope_5 =
    "The polynomial zonotope that holds a zonotope bundle.";

// PolyZonotope_PolyZonotope_6
inline constexpr const char *PolyZonotope_PolyZonotope_6 =
    "The set of the center c (n), the dependent generator rows G (h, n) with the exponents E "
    "of the factors id (p identifiers), and the independent generator rows GI (q, n).";

// PolyZonotope_PolyZonotope_9
inline constexpr const char *PolyZonotope_PolyZonotope_9 =
    "The zonotope as a polynomial zonotope: its generators are dependent, E = I (CORA's "
    "polyZonotope(Z)); the identifiers are 1, 2, ...";

// PolyZonotope_cart_prod
inline constexpr const char *PolyZonotope_cart_prod =
    "The Cartesian product with a zonotope (CORA's cartProd): its generators are independent.";

// PolyZonotope_center
inline constexpr const char *PolyZonotope_center =
    "The center c (n) and the generator rows G (h, n) and GI (q, n).";

// PolyZonotope_compact
inline constexpr const char *PolyZonotope_compact =
    "The set without the generators that are zero and the factors that no generator uses "
    "(CORA's compact_ \"all\", whose exponent merging the constructor does). The only method is "
    "\"all\" (the default); tol is checked and unused.";

// PolyZonotope_compact_gens
inline constexpr const char *PolyZonotope_compact_gens =
    "The dependent generators of equal exponents added into the one of the least index, the "
    "sum from the last column to the first (CORALean's compactGens); no zero generator is "
    "dropped.";

// PolyZonotope_convex_hull
inline constexpr const char *PolyZonotope_convex_hull =
    "A polynomial zonotope that contains the segments between two points of the set (CORA's "
    "convHull_ of one argument: linear_combination with itself, no hull in general) or the "
    "union of this set and S (CORA's convHull_ of two): the chords of each set, those with "
    "each other.";

// PolyZonotope_convex_hull_2
inline constexpr const char *PolyZonotope_convex_hull_2 =
    "The convex hull with a polynomial zonotope.";

// PolyZonotope_convex_hull_3
inline constexpr const char *PolyZonotope_convex_hull_3 = "The convex hull with a zonotope.";

// PolyZonotope_convex_hull_4
inline constexpr const char *PolyZonotope_convex_hull_4 = "The convex hull with a box.";

// PolyZonotope_cubic_map
inline constexpr const char *PolyZonotope_cubic_map =
    "The image of z_i = sum_k x_k (x' T[i][k] x) (CORA's cubMap), exact over the factors: one "
    "generator per ordered triple of generators. ind[i] lists the k that enter output i "
    "(default: all).";

// PolyZonotope_empty
inline constexpr const char *PolyZonotope_empty =
    "CORA's empty: a polynomial zonotope has no empty member here (CORALean's wrapper holds "
    "it), Error::not_supported.";

// PolyZonotope_enclose
inline constexpr const char *PolyZonotope_enclose =
    "A polynomial zonotope that contains the segments between the points of this set and of S "
    "(CORA's enclose): the convex hull, with one new factor.";

// PolyZonotope_exact_plus
inline constexpr const char *PolyZonotope_exact_plus =
    "The sum in which equal identifiers are the same factor (CORA's exactPlus): the "
    "dependency between the summands stays, a subset of the plus.";

// PolyZonotope_exponents
inline constexpr const char *PolyZonotope_exponents =
    "The exponent matrix E of the dependent generators.";

// PolyZonotope_generators
inline constexpr const char *PolyZonotope_generators = "The dependent generators G, one per row.";

// PolyZonotope_get_subset
inline constexpr const char *PolyZonotope_get_subset =
    "The subset in which the factors ids take the values val (CORA's getSubset): the factors "
    "leave the set; a set without generators is the point, as a PolyZonotope. Unknown "
    "identifiers are Error::wrong_value.";

// PolyZonotope_ids
inline constexpr const char *PolyZonotope_ids = "The identifiers of the factors.";

// PolyZonotope_independent_generators
inline constexpr const char *PolyZonotope_independent_generators =
    "The independent generators GI, one per row.";

// PolyZonotope_is_intersecting_2
inline constexpr const char *PolyZonotope_is_intersecting_2 =
    "Whether the set intersects the polytope P, by the method.";

// PolyZonotope_isequal
inline constexpr const char *PolyZonotope_isequal =
    "Whether the set equals S up to tol (CORA's isequal): both compacted, the identifiers "
    "aligned, the generators compared up to order (the independent ones also up to sign). A "
    "zonotope or a box is compared as a polynomial zonotope; another dimension is false.";

// PolyZonotope_jacobian
inline constexpr const char *PolyZonotope_jacobian =
    "The derivative of the dependent part along each factor in ids (default: all), as a "
    "polynomial zonotope over the same identifiers (CORA's jacobian): E[k, i] times generator "
    "i with the exponent of k lowered by one, center 0.";

// PolyZonotope_linear_combination
inline constexpr const char *PolyZonotope_linear_combination =
    "The set of the points (1 - t)/2 x + (1 + t)/2 y, t in [-1, 1], x in this set, y in S "
    "(CORA's linComb): the factors of the two sets side by side, one new factor t. A zonotope "
    "or a box is taken as a polynomial zonotope.";

// PolyZonotope_linear_combination_2
inline constexpr const char *PolyZonotope_linear_combination_2 =
    "The linear combination of the set and a zonotope.";

// PolyZonotope_linear_combination_3
inline constexpr const char *PolyZonotope_linear_combination_3 =
    "The linear combination of the set and a box.";

// PolyZonotope_linear_map
inline constexpr const char *PolyZonotope_linear_map =
    "M * pZ for a matrix M (k, n): exact, the factors stay.";

// PolyZonotope_matrix_map
inline constexpr const char *PolyZonotope_matrix_map =
    "The product of two matrix-valued sets, this one n x k and S k x m, each stored column by "
    "column (CORA's matMap): exact over the shared factors, the products of independent "
    "factors are new independent generators.";

// PolyZonotope_no_indep
inline constexpr const char *PolyZonotope_no_indep =
    "The set without its independent generators (CORA's noIndep): a subset.";

// PolyZonotope_num_dependent
inline constexpr const char *PolyZonotope_num_dependent =
    "The number of dependent generators and of factors.";

// PolyZonotope_num_factors
inline constexpr const char *PolyZonotope_num_factors = "The number of factors.";

// PolyZonotope_only_id
inline constexpr const char *PolyZonotope_only_id =
    "The part that depends on the factors ids alone (with the center) and the remainder (with "
    "the independent generators), whose sum is this set (CORA's onlyId).";

// PolyZonotope_origin
inline constexpr const char *PolyZonotope_origin =
    "The set {0} of n dimensions (CORA's polyZonotope.origin).";

// PolyZonotope_outer_approx
inline constexpr const char *PolyZonotope_outer_approx =
    "A polynomial zonotope with the small dependent generators boxed (CORA's outerApprox): "
    "those that depend on a factor outside ids, sorted by size, while their sum stays within "
    "tol times the largest generator; they leave the dependent part and join the independent "
    "box.";

// PolyZonotope_part_zonotope
inline constexpr const char *PolyZonotope_part_zonotope =
    "A polynomial zonotope that contains the set, whose dependent generators are grouped by "
    "the exponents of the factors ids, each group (except the constant one) on a new factor "
    "(CORA's partZonotope). The chosen factors stay with zero exponents.";

// PolyZonotope_plus
inline constexpr const char *PolyZonotope_plus =
    "The Minkowski sum with a zonotope, a box or a point (n, 1): they join the independent "
    "part.";

// PolyZonotope_polynomial_map
inline constexpr const char *PolyZonotope_polynomial_map =
    "The image of the polynomial z_i = sum_t coeff(i, t) prod_j x_j^E[t][j] (CORA's polyMap): "
    "coeff (m, T), one exponent vector per term. The independent part becomes dependent "
    "(docs/cora-differences.md).";

// PolyZonotope_quad_map
inline constexpr const char *PolyZonotope_quad_map =
    "The image of the quadratic map z_i = x' Q[i] x (CORA's quadMap(pZ, Q)): the dependent "
    "part is exact (all products of two generators), the independent part is enclosed.";

// PolyZonotope_reduce
inline constexpr const char *PolyZonotope_reduce =
    "A polynomial zonotope of at most order * n generators that contains this one (CORA's "
    "reduce with \"girard\"): the longest generators stay, the others become a zonotope that is "
    "reduced to order 1 and joins the independent part. Not \"adaptive\" "
    "(docs/cora-differences.md).";

// PolyZonotope_replace_id
inline constexpr const char *PolyZonotope_replace_id =
    "The set with the identifiers old_ids renamed to new_ids (CORA's replaceId): factors that "
    "get the same identifier merge, their exponents add. Without old_ids all identifiers are "
    "renamed.";

// PolyZonotope_representsa
inline constexpr const char *PolyZonotope_representsa =
    "Whether the set is also of the CORA type (CORA's representsa_), judged on the compact "
    "set; the converted set is not returned. The vertex test of \"polytope\", \"conZonotope\" and "
    "\"zonoBundle\" for a set that is no zonotope is Error::not_supported.";

// PolyZonotope_resolve
inline constexpr const char *PolyZonotope_resolve =
    "The factors ids (default: all) set to the values x (CORA's resolve): constants move to "
    "the center, equal exponents merge. A set without generators is a point, as a "
    "PolyZonotope here.";

// PolyZonotope_restore_id
inline constexpr const char *PolyZonotope_restore_id =
    "The set with the factors ids that it lacks added, unused (CORA's restoreId): their "
    "exponents are 0. Repeated identifiers in ids are Error::wrong_value.";

// PolyZonotope_restructure
inline constexpr const char *PolyZonotope_restructure =
    "A polynomial zonotope that contains the set and has no independent generators "
    "(CORALean's restructure): the independent part is boxed to one generator per coordinate, "
    "made dependent.";

// PolyZonotope_rm_id
inline constexpr const char *PolyZonotope_rm_id =
    "The set without the factors ids (CORA's rmId): the factors are fixed to 1 and equal "
    "generators merge. An identifier the set lacks is Error::wrong_value (CORA ignores it).";

// PolyZonotope_split_dep_factor
inline constexpr const char *PolyZonotope_split_dep_factor =
    "The halves along the factor with the identifier id (CORA's splitDepFactor): alpha "
    "becomes (alpha +- 1) / 2, so the halves cover the set and have the identifiers of this "
    "one.";

// PolyZonotope_split_longest_gen
inline constexpr const char *PolyZonotope_split_longest_gen =
    "The halves along the factor of the exponent largest in the longest dependent generator "
    "(CORA's splitLongestGen).";

// PolyZonotope_stack
inline constexpr const char *PolyZonotope_stack =
    "The sets one below the other, in pairs, shared identifiers staying one factor (CORA's "
    "stack).";

// PolyZonotope_subs
inline constexpr const char *PolyZonotope_subs =
    "The factors ids (default: all) replaced by the coordinates of inner, polynomials in its "
    "own factors, which are the same where the identifiers are (CORA's subs); inner has no "
    "independent generators.";

// PolyZonotope_sum
inline constexpr const char *PolyZonotope_sum =
    "The sum with polynomial zonotopes whose factors are the same where the identifiers are "
    "(CORA's sum): the centers add, the generators join over the union of the identifiers.";

// PolyZonotope_zonotope
inline constexpr const char *PolyZonotope_zonotope =
    "A zonotope that contains the set (CORA's zonotope): a generator with only even exponents "
    "is a half-length generator and moves half of itself to the center.";

// Polygon
inline constexpr const char *Polygon =
    "The polygon: a possibly non-convex region of the plane, a union of convex pieces.";

// Polygon_Polygon
inline constexpr const char *Polygon_Polygon =
    "The union of convex pieces of the plane (CORALean's Polygon.ofPieces): polytopes of two "
    "dimensions, each bounded; a halfspace polytope is kept by its vertices. None: the empty "
    "set.";

// Polygon_contains
inline constexpr const char *Polygon_contains =
    "Whether the polygon holds all the points (..., 2): some vertex triangle of a piece holds "
    "each (CORALean's containsPoint). tol: as CORA's, only 0 is modelled (default: unset).";

// Polygon_convex_hull
inline constexpr const char *Polygon_convex_hull =
    "The convex hull of the pieces (CORA's convHull_ and polytope(pgon)): the vertex polytope "
    "of the vertices of every piece, in their order.";

// Polygon_empty
inline constexpr const char *Polygon_empty =
    "The empty polygon (CORA's polygon.empty(2)): no piece; n must be 2.";

// Polygon_intersect
inline constexpr const char *Polygon_intersect =
    "The intersection (CORA's and_): every pair of pieces clipped, exactly up to rounding.";

// Polygon_is_convex
inline constexpr const char *Polygon_is_convex =
    "Whether the polygon is convex: no piece, or one piece holds all (CORALean's isConvex); "
    "true means convex, false may still be convex.";

// Polygon_is_intersecting
inline constexpr const char *Polygon_is_intersecting =
    "Whether the polygons meet: false only if every pair of pieces is separated strictly "
    "along the normal of a vertex difference (CORALean's isDisjoint).";

// Polygon_isequal
inline constexpr const char *Polygon_isequal =
    "Whether every piece of each polygon lies in a piece of the other (CORALean's "
    "isequalPieces): true means the same region; false may still be the same region.";

// Polygon_linear_combination
inline constexpr const char *Polygon_linear_combination =
    "The convex hulls of every pair of pieces, one of each (CORA's linComb).";

// Polygon_num_pieces
inline constexpr const char *Polygon_num_pieces = "The number of convex pieces.";

// Polygon_pieces
inline constexpr const char *Polygon_pieces =
    "The convex pieces, in their order, and their number.";

// Polygon_plus
inline constexpr const char *Polygon_plus =
    "The Minkowski sum with a polygon (every pair of pieces, all vertex sums) or a point (2).";

// Polygon_polytope
inline constexpr const char *Polygon_polytope = "The polygon as a polytope, if it is convex.";

// Polygon_representsa
inline constexpr const char *Polygon_representsa =
    "Whether the polygon is also a set of the CORA type: \"emptySet\" (no piece has a vertex).";

// Polygon_set_difference
inline constexpr const char *Polygon_set_difference =
    "The difference (CORA's subtract and mldivide): every piece cut by the pieces of S.";

// Polygon_split_into_convex_sets
inline constexpr const char *Polygon_split_into_convex_sets =
    "The pieces themselves (CORA's splitIntoConvexSets), each convex.";

// Polygon_triangulation
inline constexpr const char *Polygon_triangulation =
    "Triangles that cover the polygon without overlap (CORA's triangulation): the fan of the "
    "hull of every piece, after the pieces are made disjoint.";

// Polygon_unite
inline constexpr const char *Polygon_unite = "The union (CORA's or): the pieces of both.";

// Polygon_volume
inline constexpr const char *Polygon_volume =
    "The area of the region (CORA's volume_): the pieces made disjoint by clipping, summed.";

// Polytope
inline constexpr const char *Polytope =
    "The polytope {x | A x <= b, Ae x = be} in halfspace form, or conv(V) in vertex form.";

// Polytope_A
inline constexpr const char *Polytope_A =
    "The halfspace form; Error::special_error if only the vertices are held (use "
    "constraints).";

// Polytope_Ae
inline constexpr const char *Polytope_Ae = "The equality matrix Ae.";

// Polytope_Polytope
inline constexpr const char *Polytope_Polytope = "The polytope that holds a polynomial zonotope.";

// Polytope_Polytope_10
inline constexpr const char *Polytope_Polytope_10 = "The polytope of a zonotope bundle.";

// Polytope_Polytope_3
inline constexpr const char *Polytope_Polytope_3 =
    "{x | A x <= b}, and with the second form also {x | Ae x = be}: A (..., m, n), b (..., "
    "m), Ae (..., k, n), be (..., k). A row with the offset +Inf holds everywhere and is "
    "dropped (not in a batch); an offset -Inf (or an equality offset +-Inf) makes the set "
    "empty.";

// Polytope_Polytope_4
inline constexpr const char *Polytope_Polytope_4 =
    "The polytope A x <= b, Ae x = be of the given matrices and offsets.";

// Polytope_Polytope_8
inline constexpr const char *Polytope_Polytope_8 =
    "The polytope of another set class, as the member of that class (CORA's polytope(S)).";

// Polytope_Polytope_9
inline constexpr const char *Polytope_Polytope_9 = "The polytope of a constrained zonotope.";

// Polytope_V
inline constexpr const char *Polytope_V =
    "The vertices (..., p, n), one per row; Error::special_error if only the halfspaces are "
    "held.";

// Polytope_b
inline constexpr const char *Polytope_b = "The inequality offset b (m).";

// Polytope_be
inline constexpr const char *Polytope_be = "The equality offset be.";

// Polytope_box
inline constexpr const char *Polytope_box =
    "The smallest box around the polytope as a polytope of its 2n axis-aligned rows (CORA's "
    "box); R^n for R^n, the empty set for the empty set.";

// Polytope_cart_prod
inline constexpr const char *Polytope_cart_prod =
    "The Cartesian product with a polytope, a box or a point (n2), exact: halfspaces on the "
    "block diagonal, or all pairs of vertices if both are in vertex form. R^n times a point "
    "is not R^(n+n2): the point's equalities are rows. A mixed pair converts the vertex form.";

// Polytope_compact
inline constexpr const char *Polytope_compact =
    "The set without redundancy (CORA's compact_), with the tolerance tol for \"is zero\" and "
    "\"is aligned\"; method \"all\" (default, no method), \"A\", \"Ae\", \"aligned\", \"zeros\", "
    "\"AtoAe\" "
    "or \"V\". Not a batch.";

// Polytope_complement
inline constexpr const char *Polytope_complement =
    "The complement (CORA's not): one inequality gives the opposite one shifted by eps, the "
    "empty set R^n and R^n the empty set; anything else is Error::not_supported.";

// Polytope_con_zonotope
inline constexpr const char *Polytope_con_zonotope =
    "The constrained zonotope of the set (CORA's conZonotope, after Scott et al.): "
    "\"exact:supportFunc\" (default) or \"exact:vertices\". An unbounded set is "
    "Error::special_error.";

// Polytope_constraints
inline constexpr const char *Polytope_constraints =
    "CORA's constraints: the held halfspaces, or those computed from the vertices (the affine "
    "hull as equalities, the facets of the hull as unit-normal inequalities). Not a batch.";

// Polytope_contains
inline constexpr const char *Polytope_contains =
    "Whether the set contains the points (..., n), all of them, or a set (CORA's contains_): "
    "\"exact\" (default), \"exact:venum\" or \"exact:polymax\", up to tol. Not a batch.";

// Polytope_convex_hull
inline constexpr const char *Polytope_convex_hull =
    "The convex hull with a polytope, a box or a point (n) (CORA's convHull_), as a vertex "
    "polytope of the extreme vertices. The hull with R^n is R^n. Not a batch.";

// Polytope_distance
inline constexpr const char *Polytope_distance =
    "The Euclidean distance to a polytope, or of each point (..., n) to the set, shape (...): "
    "Inf for the empty set, 0 for a set that meets (CORA's distance). Not a batch.";

// Polytope_ellipsoid
inline constexpr const char *Polytope_ellipsoid =
    "An ellipsoid that encloses the bounded set (CORA's ellipsoid): \"outer\" (default; the "
    "covariance ellipsoid of the vertices); \"outer:min-vol\" and \"inner\" are "
    "Error::not_supported (semidefinite programs). Not a batch.";

// Polytope_empty
inline constexpr const char *Polytope_empty =
    "The empty set of n dimensions (CORA's polytope.empty): flagged in empty_mask(), with the "
    "row 0 <= -1 (none for n = 0) and no vertices (0, n).";

// Polytope_enclose
inline constexpr const char *Polytope_enclose =
    "The convex hull of this set and P2 (CORA's enclose).";

// Polytope_enclose_points
inline constexpr const char *Polytope_enclose_points =
    "The convex hull of the points (N, n), one per row, as a vertex polytope of the extreme "
    "ones in their order (CORA's enclosePoints: rank, QR and convhulln; a degenerate cloud is "
    "reduced to its affine hull first). Not a batch.";

// Polytope_generate_random
inline constexpr const char *Polytope_generate_random =
    "A random polytope of dimension n (default 1..10) with CORA's generateRandom options: "
    "`nr_constraints` (default about 2.5 n), `is_degenerate` (default false: no interior) and "
    "`is_bounded` (default true). Inconsistent options are refused as in CORA.";

// Polytope_hausdorff_distance
inline constexpr const char *Polytope_hausdorff_distance =
    "The Hausdorff distance to a polytope, a box or the points (N, n) (CORA's hausdorffDist): "
    "the largest distance of a vertex of one set to the other, by quadratic programs. Not a "
    "batch.";

// Polytope_inf
inline constexpr const char *Polytope_inf =
    "R^n (CORA's polytope.Inf): no constraints. CORA also stores the 2^n vertices at infinity "
    "for n <= 8; vertices are not ported, so none are held here.";

// Polytope_intersect_3
inline constexpr const char *Polytope_intersect_3 = "The intersection with a point, as a polytope.";

// Polytope_is_full_dim_subspace
inline constexpr const char *Polytope_is_full_dim_subspace =
    "Whether the polytope lies in a lower-dimensional subspace, and a basis of the span if "
    "so.";

// Polytope_is_h_rep
inline constexpr const char *Polytope_is_h_rep =
    "Whether the halfspace form (A, b, Ae, be) or the vertex form V is held.";

// Polytope_is_intersecting
inline constexpr const char *Polytope_is_intersecting =
    "Whether the set meets a polytope, a box, a zonotope, a constrained zonotope, a bundle or "
    "points (..., n) (CORA's isIntersecting_): method \"exact\" (default; a linear program) or "
    "\"approx\" (support functions along the rows; not for a polytope). Not a batch.";

// Polytope_is_v_rep
inline constexpr const char *Polytope_is_v_rep = "Whether the polytope is stored by its vertices.";

// Polytope_isequal
inline constexpr const char *Polytope_isequal =
    "Whether the set equals a polytope, a point (n) or another set (CORA's isequal): by the "
    "rows, by the vertices or by containment both ways. tol default: the repository's. Not a "
    "batch.";

// Polytope_less_equal
inline constexpr const char *Polytope_less_equal =
    "Whether this set is contained in S (CORA's le, P <= S): S contains the set, up to tol.";

// Polytope_normalize_constraints
inline constexpr const char *Polytope_normalize_constraints =
    "The same set with the rows scaled (CORA's normalizeConstraints): type \"b\" (default; the "
    "offsets to +-1, equalities to 1), \"A\" (unit-length rows), \"be\" and \"Ae\" for the "
    "equalities only. Halfspace form only.";

// Polytope_origin
inline constexpr const char *Polytope_origin =
    "The origin {0} in n >= 1 dimensions (CORA's polytope.origin): one vertex, no halfspaces "
    "(CORA also stores the simplex x >= 0, sum x <= 0 that holds only the origin).";

// Polytope_rand_point
inline constexpr const char *Polytope_rand_point =
    "N random points of the polytope as rows, of the given type.";

// Polytope_reduce
inline constexpr const char *Polytope_reduce =
    "The polytope with fewer constraints than order times n, by the method.";

// Polytope_reduce_over_domain
inline constexpr const char *Polytope_reduce_over_domain =
    "One halfspace that encloses (type \"outer\", default) or lies inside (\"inner\") the set "
    "over the box dom (CORA's reduceOverDomain): the average of the normalized rows against "
    "the offsets over dom.";

// Polytope_representsa
inline constexpr const char *Polytope_representsa =
    "Whether the set is also a set of the CORA type (\"origin\", \"point\", \"interval\", "
    "\"hyperplane\", \"halfspace\", \"emptySet\", \"fullspace\", \"conZonotope\", ...); the "
    "converted "
    "set is not returned. \"zonotope\" and \"parallelotope\" are Error::not_supported, as in "
    "CORA. Not a batch.";

// Polytope_set_difference
inline constexpr const char *Polytope_set_difference =
    "The pieces of the set difference this \\ S (CORA's mldivide): polytopes whose union is "
    "the closure of the difference. Only full-dimensional operands (CORA's other branches are "
    "Error::not_supported); a corrected version of CORA's, which keeps only the last piece.";

// Polytope_unite
inline constexpr const char *Polytope_unite =
    "The convex hull of the union (CORA's or is convHull_): convex_hull.";

// Polytope_volume
inline constexpr const char *Polytope_volume =
    "The volume: Inf if unbounded, 0 if empty or flat (CORA's volume_, by the hull of the "
    "vertices). Not a batch.";

// Polytope_zono_bundle
inline constexpr const char *Polytope_zono_bundle =
    "The bundle of the strips along the rows of the bounded set (CORA's zonoBundle). Not a "
    "batch.";

// Polytope_zonotope
inline constexpr const char *Polytope_zonotope =
    "A zonotope around the bounded set (CORA's zonotope): \"outer\" (default) is the box of the "
    "covariance ellipsoid of the vertices (CORA's ellipsoid is a semidefinite program), "
    "\"inner\" and \"exact\" are Error::not_supported. Not a batch.";

// ReachState
inline constexpr const char *ReachState =
    "What a step carries to the next (CORA's options.Rhom, Rhom_tp, Raux, Rpar, Rtrans): the "
    "homogeneous sets over the step and at its end, the first input solution (aux), the sum "
    "of the input solutions so far (par; a box if wrapping-free) and the constant input "
    "(trans).";

// ReachState_aux
inline constexpr const char *ReachState_aux = "The auxiliary set of the input solution.";

// ReachState_homogeneous
inline constexpr const char *ReachState_homogeneous = "The homogeneous solution of the step.";

// ReachState_homogeneous_time_point
inline constexpr const char *ReachState_homogeneous_time_point =
    "The homogeneous solution at the end of the step.";

// ReachState_par
inline constexpr const char *ReachState_par =
    "The set of the parameter-dependent part of the input.";

// ReachState_trans
inline constexpr const char *ReachState_trans = "The set of the translation of the input.";

// ReachStep
inline constexpr const char *ReachStep =
    "The sets of one step of init_reach or post with the state for the next (CORA's "
    "Rfirst/Rnext .ti and .tp, and the options they update).";

// ReachStep_state
inline constexpr const char *ReachStep_state = "The state that the next step starts from.";

// ReachStep_time_interval
inline constexpr const char *ReachStep_time_interval = "The reachable set over the step.";

// ReachStep_time_point
inline constexpr const char *ReachStep_time_point = "The reachable set at the end of the step.";

// ReplayBuffer
inline constexpr const char *ReplayBuffer =
    "The transitions an agent learns from, on the device, as a ring.";

// ReplayBuffer_add
inline constexpr const char *ReplayBuffer_add =
    "Stores the rows of t after the last stored one (the oldest rows are overwritten when "
    "full).";

// ReplayBuffer_sample
inline constexpr const char *ReplayBuffer_sample =
    "`batch` rows drawn uniformly with replacement; an error while the buffer is empty.";

// Rng
inline constexpr const char *Rng =
    "A fast, deterministic source of uniform and normal random numbers.";

// Rng_normal
inline constexpr const char *Rng_normal = "Fills out[0..n) with scale * N(0, 1).";

// Rng_uniform
inline constexpr const char *Rng_uniform = "Fills out[0..n) with U[lo, hi).";

// Specification
inline constexpr const char *Specification =
    "A specification on reachable sets: a set and the kind of check.";

// Specification_check
inline constexpr const char *Specification_check = "Whether the set R satisfies the specification.";

// Specification_check_2
inline constexpr const char *Specification_check_2 =
    "Whether the set R, which exists over the times `time`, satisfies the specification: one "
    "that is active in another window is satisfied. A timed specification needs the time.";

// Specification_check_points
inline constexpr const char *Specification_check_points =
    "Whether the points (N, n), one per row, satisfy it; `times` (empty, one, or N) are their "
    "times, which a timed specification needs. A custom one is Error::not_supported.";

// Specification_custom
inline constexpr const char *Specification_custom =
    "A predicate on the set (CORA's specification(func, 'custom')): it holds where `holds` "
    "returns true. It has no set.";

// Specification_first_violation
inline constexpr const char *Specification_first_violation =
    "The index of the first set that violates the specification, or -1.";

// Specification_formula
inline constexpr const char *Specification_formula =
    "The formula of a logic specification; Error::wrong_value for another type.";

// Specification_invariant
inline constexpr const char *Specification_invariant =
    "The reachable sets must intersect the set S (CORA's specification(S, 'invariant')).";

// Specification_isequal
inline constexpr const char *Specification_isequal =
    "Same type, window, locations and set up to tol (CORA's isequal on one specification); a "
    "custom predicate cannot be compared (Error::not_supported).";

// Specification_locations
inline constexpr const char *Specification_locations =
    "The locations in which it is active; empty: everywhere.";

// Specification_logic
inline constexpr const char *Specification_logic =
    "A temporal logic formula that the traces must satisfy (CORA's specification(eq, "
    "'logic')). It has no set and no check on sets; the formula's own operations decide it.";

// Specification_project
inline constexpr const char *Specification_project =
    "The projection of the set onto the dimensions `dims` (0-based); custom: not_supported.";

// Specification_safe_set
inline constexpr const char *Specification_safe_set =
    "The reachable sets must lie in the set S (CORA's specification(S, 'safeSet')).";

// Specification_set
inline constexpr const char *Specification_set =
    "The set of a safe or unsafe specification; Error::wrong_value for a custom one.";

// Specification_time
inline constexpr const char *Specification_time =
    "The time window in which it is active; none: the whole horizon.";

// Specification_type
inline constexpr const char *Specification_type = "The kind of the specification.";

// Specification_unsafe_set
inline constexpr const char *Specification_unsafe_set =
    "The reachable sets must not touch the set S (CORA's specification(S, 'unsafeSet')).";

// Specification_with_locations
inline constexpr const char *Specification_with_locations =
    "The same specification, active in these locations of a hybrid automaton (0-based).";

// Specification_with_time
inline constexpr const char *Specification_with_time =
    "The same specification, active in [t0, t1] (CORA's specification(S, type, time)).";

// Stl
inline constexpr const char *Stl = "A formula of signal temporal logic (CORALean's STL.Tree).";

// StlExpr
inline constexpr const char *StlExpr =
    "An arithmetic expression over the state: a variable x(i), a number, and sums, "
    "differences, products and integer powers of them (CORALean's STL.Expr). A number "
    "converts to an expression.";

// StlExpr_StlExpr
inline constexpr const char *StlExpr_StlExpr = "The number c (CORA: a numeric operand).";

// StlExpr_index
inline constexpr const char *StlExpr_index = "The index of the variable.";

// StlExpr_is_linear
inline constexpr const char *StlExpr_is_linear =
    "Whether the expression is built from variables and numbers by sums, differences and "
    "products with a number (the predicate is then linear, CORA's isLinearPredicate).";

// StlExpr_isequal
inline constexpr const char *StlExpr_isequal =
    "Same structure; sums and products compare up to the order of their operands.";

// StlExpr_name
inline constexpr const char *StlExpr_name =
    "The name of a variable, e.g. \"x2\", and its 0-based index.";

// StlExpr_power
inline constexpr const char *StlExpr_power =
    "The power with the integer exponent k; Error::not_supported for a non-integer exponent.";

// StlExpr_value
inline constexpr const char *StlExpr_value = "The value of a number.";

// StlExpr_variable
inline constexpr const char *StlExpr_variable =
    "The variable of that name and 0-based index (CORA names the i-th of stl('x', n) x<i+1>).";

// StlExpr_variable_names
inline constexpr const char *StlExpr_variable_names =
    "The names of the variables in the expression, as getVariables orders them.";

// StlExpr_variables
inline constexpr const char *StlExpr_variables =
    "The n variables name1, ..., namen (CORA's stl(name, n)); "
    "Error::wrong_input_in_constructor for an empty name or n < 1.";

// StlInterval
inline constexpr const char *StlInterval = "A time interval of open or closed ends.";

// StlInterval_and_
inline constexpr const char *StlInterval_and_ = "The intersection of two intervals.";

// StlInterval_contains
inline constexpr const char *StlInterval_contains =
    "Whether the number t lies in it, the bounds compared up to tol.";

// StlInterval_dim
inline constexpr const char *StlInterval_dim = "Always 1.";

// StlInterval_empty
inline constexpr const char *StlInterval_empty =
    "The empty interval; only n = 1 (STL intervals are one-dimensional, Error::wrong_value).";

// StlInterval_infimum
inline constexpr const char *StlInterval_infimum =
    "The lower bound and whether it is attained; the empty interval gives (NaN, true).";

// StlInterval_interval
inline constexpr const char *StlInterval_interval =
    "The closed one-dimensional Interval [lower, upper] of the bounds (ends ignored).";

// StlInterval_is_empty_object
inline constexpr const char *StlInterval_is_empty_object =
    "Whether it is the empty interval (CORA's isemptyobject).";

// StlInterval_isequal
inline constexpr const char *StlInterval_isequal =
    "Bounds equal up to tol and the same open and closed ends; two empty ones are equal.";

// StlInterval_left_closed
inline constexpr const char *StlInterval_left_closed = "Whether the lower end is closed.";

// StlInterval_left_closure
inline constexpr const char *StlInterval_left_closure =
    "The interval with its lower end closed (unchanged if empty).";

// StlInterval_lower
inline constexpr const char *StlInterval_lower =
    "The lower bound (0 for the empty interval, as CORALean); the upper one may be infinite.";

// StlInterval_minkowski_difference
inline constexpr const char *StlInterval_minkowski_difference =
    "The Minkowski difference {t | t + sub subset of this}; type \"exact\" or \"inner\" (the same "
    "result here, as CORA); unbounded this and sub give an unbounded result (CORA: NaN "
    "bound).";

// StlInterval_minus
inline constexpr const char *StlInterval_minus =
    "The differences {s - t} of the times, the lower bound clamped to 0 (closed there).";

// StlInterval_minus_2
inline constexpr const char *StlInterval_minus_2 =
    "The times moved down by c, the lower bound clamped to 0.";

// StlInterval_minus_3
inline constexpr const char *StlInterval_minus_3 =
    "The times moved down by the one-dimensional Interval J, the lower bound clamped to 0.";

// StlInterval_plus
inline constexpr const char *StlInterval_plus =
    "The sum of the times: {s + t}; empty if either is.";

// StlInterval_plus_2
inline constexpr const char *StlInterval_plus_2 =
    "Every time moved by the number c (the lower bound must stay non-negative, else "
    "Error::wrong_input_in_constructor, as CORA).";

// StlInterval_plus_3
inline constexpr const char *StlInterval_plus_3 =
    "The bounds moved by the infimum and supremum of the one-dimensional Interval J.";

// StlInterval_representsa
inline constexpr const char *StlInterval_representsa =
    "Whether it is a set of that type: \"emptySet\", \"stlInterval\", \"point\" (a closed interval "
    "of radius within tol of zero) or \"origin\" (a closed interval of both bounds within tol "
    "of 0); other types are Error::not_supported.";

// StlInterval_right_closed
inline constexpr const char *StlInterval_right_closed = "Whether the upper end is closed.";

// StlInterval_right_closure
inline constexpr const char *StlInterval_right_closure =
    "The interval with its upper end closed (unchanged if empty or unbounded).";

// StlInterval_supremum
inline constexpr const char *StlInterval_supremum =
    "The upper bound and whether it is attained; the empty interval gives (NaN, true).";

// StlInterval_to_left
inline constexpr const char *StlInterval_to_left =
    "[0, lower] with the end open where this is closed; Error::empty_set if empty.";

// StlInterval_to_right
inline constexpr const char *StlInterval_to_right =
    "[upper, inf) with the end open where this is closed; Error::empty_set if empty.";

// StlInterval_upper
inline constexpr const char *StlInterval_upper = "The upper end of the interval.";

// Stl_Stl
inline constexpr const char *Stl_Stl = "The formula true or false (CORA's stl(true), stl(false)).";

// Stl_and_
inline constexpr const char *Stl_and_ = "The conjunction with another formula.";

// Stl_assign_identifiers
inline constexpr const char *Stl_assign_identifiers =
    "The formula with its non-temporal sub-formulas numbered 1, 2, ... left to right, and the "
    "numbered sub-formulas.";

// Stl_combine_next
inline constexpr const char *Stl_combine_next =
    "Nested next operators merged and pushed through temporal & and |.";

// Stl_conjunctive_normal_form
inline constexpr const char *Stl_conjunctive_normal_form =
    "The conjunctive and the disjunctive normal form over the maximal non-logic parts.";

// Stl_desugar
inline constexpr const char *Stl_desugar =
    "Only until and the logic: release, finally, globally and next rewritten.";

// Stl_disjunctive_normal_form
inline constexpr const char *Stl_disjunctive_normal_form =
    "The disjunctive normal form of the formula.";

// Stl_eliminate_true_false
inline constexpr const char *Stl_eliminate_true_false =
    "The formula without true and false under the logic and temporal operators.";

// Stl_get_clauses
inline constexpr const char *Stl_get_clauses =
    "The conjuncts (\"cnf\") or the disjuncts (\"dnf\") of the formula; Error::wrong_value for "
    "another type.";

// Stl_get_times
inline constexpr const char *Stl_get_times =
    "The times at which the identified atomic sub-formulas are evaluated.";

// Stl_get_variables
inline constexpr const char *Stl_get_variables =
    "The names of the variables in the formula, shortest name first, then alphabetically.";

// Stl_globally
inline constexpr const char *Stl_globally = "The formula that holds globally over a time interval.";

// Stl_id
inline constexpr const char *Stl_id = "The identifier of an atomic sub-formula (0 for none).";

// Stl_implies
inline constexpr const char *Stl_implies = "The implication of another formula.";

// Stl_is_linear_predicate
inline constexpr const char *Stl_is_linear_predicate = "Whether the formula is a linear predicate.";

// Stl_is_predicate
inline constexpr const char *Stl_is_predicate =
    "Whether the formula is a conjunction of comparisons; and whether those are linear.";

// Stl_isequal
inline constexpr const char *Stl_isequal =
    "Same structure; and, or and comparisons' operands compare as isequal of CORA, window "
    "bounds by value (identifiers are ignored).";

// Stl_maximum_time
inline constexpr const char *Stl_maximum_time =
    "The latest and the earliest time the formula looks at.";

// Stl_minimum_time
inline constexpr const char *Stl_minimum_time =
    "The smallest time at which the formula can be decided.";

// Stl_model_check_trace
inline constexpr const char *Stl_model_check_trace =
    "Whether the uniformly sampled trace satisfies the formula at its first time: x is (m, "
    "n), one state per row (column k holds the k-th variable), t the m times. Not uniform: "
    "Error::not_supported.";

// Stl_negation_normal_form
inline constexpr const char *Stl_negation_normal_form =
    "Negations only at atomic formulas, which negate into the comparison that fails.";

// Stl_next
inline constexpr const char *Stl_next =
    "X[a] this: this holds a time units later (a >= 0 and not NaN, else "
    "Error::wrong_input_in_constructor).";

// Stl_not_
inline constexpr const char *Stl_not_ = "~this, this & other, this | other, ~this | other.";

// Stl_or_
inline constexpr const char *Stl_or_ = "The disjunction with another formula.";

// Stl_release
inline constexpr const char *Stl_release =
    "The formula that releases another formula, over a time interval.";

// Stl_robustness
inline constexpr const char *Stl_robustness =
    "The robustness of the trace (CORA's robustness on x, t): positive if it satisfies the "
    "formula, negative if not, the distance of the predicates' states to the boundary at "
    "best; a trace not uniformly sampled is interpolated linearly.";

// Stl_temporal
inline constexpr const char *Stl_temporal = "Whether a temporal operator occurs in the formula.";

// Stl_until
inline constexpr const char *Stl_until =
    "The formula that holds until another formula, over a time interval.";

// Taylm
inline constexpr const char *Taylm =
    "A Taylor model: a polynomial in variables on a box, plus a remainder interval.";

// Taylm_bounds
inline constexpr const char *Taylm_bounds =
    "The bounds of the model over its variables (CORA's interval with method \"int\").";

// Taylm_constant
inline constexpr const char *Taylm_constant = "The constant c in `vars` variables.";

// Taylm_evaluate
inline constexpr const char *Taylm_evaluate =
    "The value of the expression f on the models x (one per variable of f): an enclosure of "
    "its range over the variables' box, where the dependency stays as far as f is polynomial.";

// Taylm_from_interval
inline constexpr const char *Taylm_from_interval =
    "The models x_i = mid + rad a_i of the coordinates of the box (finite bounds, one "
    "variable per coordinate), CORA's taylm(interval).";

// Taylm_from_range
inline constexpr const char *Taylm_from_range =
    "A model with no dependency on the variables that holds the box [lo, hi]: the midpoint as "
    "the constant, the half-width as the remainder.";

// Taylm_from_zonotope
inline constexpr const char *Taylm_from_zonotope =
    "The models c_i + G(i, :) a of the coordinates of the zonotope (one variable per "
    "generator), CORA's taylm(zonotope).";

// Taylm_interval
inline constexpr const char *Taylm_interval = "The same as a box of one dimension.";

// Taylm_max_order
inline constexpr const char *Taylm_max_order = "The largest order of a term.";

// Taylm_minus
inline constexpr const char *Taylm_minus = "The difference of two models.";

// Taylm_minus_2
inline constexpr const char *Taylm_minus_2 = "The model minus a number.";

// Taylm_num_vars
inline constexpr const char *Taylm_num_vars = "The number of variables.";

// Taylm_plus
inline constexpr const char *Taylm_plus =
    "The sum and the difference with a model of the same variables, and with a number.";

// Taylm_plus_2
inline constexpr const char *Taylm_plus_2 = "The model plus a number.";

// Taylm_power
inline constexpr const char *Taylm_power =
    "The n-th power for an integer n >= 0 (CORA's power/mpower), by repeated products.";

// Taylm_times
inline constexpr const char *Taylm_times =
    "The product with a model of the same variables, and with a number: the terms above "
    "max_order and the remainders go to the remainder.";

// Taylm_times_2
inline constexpr const char *Taylm_times_2 = "The model scaled by a number.";

// Taylm_uminus
inline constexpr const char *Taylm_uminus =
    "The negated model (CORA's uminus) and the model itself (CORA's uplus).";

// Td3Agent
inline constexpr const char *Td3Agent =
    "The TD3 agent: two critics, delayed updates and noise on the target.";

// Td3Agent_Td3Agent
inline constexpr const char *Td3Agent_Td3Agent =
    "The TD3 agent of an actor and two critic networks.";

// Trajectory
inline constexpr const char *Trajectory =
    "Measured or simulated trajectories: times, states, inputs and outputs, batched.";

// TrajectoryError
inline constexpr const char *TrajectoryError =
    "What trajectory_error returns (CORA's E_err, c_tilde, d_tilde): the set that encloses "
    "the error of the linearized trajectory, and the boxes of the coefficients and the offset "
    "it gives n' x.";

// TrajectoryError_c_tilde
inline constexpr const char *TrajectoryError_c_tilde =
    "The interval c-tilde of the Krylov error bound.";

// TrajectoryError_d_tilde
inline constexpr const char *TrajectoryError_d_tilde =
    "The interval d-tilde of the Krylov error bound.";

// TrajectoryError_error
inline constexpr const char *TrajectoryError_error = "The error set of the step.";

// Trajectory_Trajectory
inline constexpr const char *Trajectory_Trajectory =
    "The trajectories from the arrays above; a rank lower than stated means one trajectory (u "
    "(K_u, m)) or one trajectory and one realization (x and y (K, n)). The time vector t (K) "
    "or the sampling time gives the times; with both, the time step is checked against t.";

// Trajectory_concat
inline constexpr const char *Trajectory_concat =
    "The trajectories of all `parts` as one object, the shorter ones padded with NaN; the "
    "parts share the sampling time and the dimensions.";

// Trajectory_constant_time_step
inline constexpr const char *Trajectory_constant_time_step =
    "Whether every time step equals time_step (CORA's constant_dt).";

// Trajectory_data_points
inline constexpr const char *Trajectory_data_points =
    "The pairs of successive states with their inputs (CORA's getDataPoints); one realization "
    "per trajectory. derivatives: also the derivatives by central differences.";

// Trajectory_from_points
inline constexpr const char *Trajectory_from_points =
    "What `simulate` returns: the runs from the points x[k] (..., N, n) at time point k, one "
    "trajectory per start point (leading dimensions flattened, row-major). The times are t, "
    "or k * time_step; y[k] (..., N, p) are the outputs, if any.";

// Trajectory_initial_state
inline constexpr const char *Trajectory_initial_state =
    "The initial states (M, n): x at the first time point of the first realization.";

// Trajectory_locations
inline constexpr const char *Trajectory_locations =
    "The location of every point (M, K; -1 after a run stops) of a hybrid automaton's runs, "
    "if they were simulated (CORA's loc).";

// Trajectory_name
inline constexpr const char *Trajectory_name = "The name of the trajectory.";

// Trajectory_num_samples
inline constexpr const char *Trajectory_num_samples = "The number S of samples (CORA's n_s).";

// Trajectory_num_steps
inline constexpr const char *Trajectory_num_steps = "The number K of steps (CORA's n_k).";

// Trajectory_num_trajectories
inline constexpr const char *Trajectory_num_trajectories = "The number M of trajectories.";

// Trajectory_points
inline constexpr const char *Trajectory_points =
    "The points of every time point, points_at(0), ..., points_at(K - 1) (the outputs if "
    "`outputs`): what `simulate` of a flow returned before.";

// Trajectory_points_at
inline constexpr const char *Trajectory_points_at =
    "The states of the first realization at time point k, one row per trajectory (M, n); the "
    "inverse of from_points for the states (and the outputs, if outputs).";

// Trajectory_t
inline constexpr const char *Trajectory_t = "The times of the samples.";

// Trajectory_time_step
inline constexpr const char *Trajectory_time_step = "The mean time step (CORA's dt).";

// Trajectory_u
inline constexpr const char *Trajectory_u = "The inputs (M, S, m), if there are any.";

// Trajectory_uniform_time_step
inline constexpr const char *Trajectory_uniform_time_step =
    "The trajectories resampled at the multiples of time_step (default: the mean step) by "
    "linear interpolation, extrapolated at the end (CORA's uniformTimeStepSize); unchanged if "
    "the steps are uniform already.";

// Trajectory_with_locations
inline constexpr const char *Trajectory_with_locations =
    "The same runs with the locations of their points.";

// Trajectory_x
inline constexpr const char *Trajectory_x = "The states (M, S, n), if there are any.";

// Trajectory_y
inline constexpr const char *Trajectory_y = "The outputs (M, S, p), if there are any.";

// Transition
inline constexpr const char *Transition =
    "A jump of a hybrid automaton: a guard, a reset and a target location.";

// Transition_Transition
inline constexpr const char *Transition_Transition =
    "The jump to the location `target` (0-based) through `guard`, mapped by `reset`; the "
    "dimension of the guard is that of the state before the jump.";

// Transition_guard
inline constexpr const char *Transition_guard = "The guard of the transition.";

// Transition_reset
inline constexpr const char *Transition_reset = "The reset of the transition.";

// Transition_target
inline constexpr const char *Transition_target = "The index of the target location.";

// VerifyResult
inline constexpr const char *VerifyResult =
    "The outcome of verify (CORA's res, fals and savedata).";

// VerifyResult_computation_time
inline constexpr const char *VerifyResult_computation_time =
    "seconds spent, as CORA's savedata.tComp";

// VerifyResult_falsification
inline constexpr const char *VerifyResult_falsification =
    "A counterexample, if the specification was violated.";

// VerifyResult_iterations
inline constexpr const char *VerifyResult_iterations = "passes of the adaptive loop";

// VerifyResult_num_steps
inline constexpr const char *VerifyResult_num_steps = "the number of steps of the last pass";

// VerifyResult_time_step
inline constexpr const char *VerifyResult_time_step = "the step size of the last pass";

// VerifyResult_verified
inline constexpr const char *VerifyResult_verified =
    "Whether the specification holds for every reachable state.";

// ZonoBundle
inline constexpr const char *ZonoBundle =
    "The zonotope bundle: the intersection of several zonotopes.";

// ZonoBundle_ZonoBundle
inline constexpr const char *ZonoBundle_ZonoBundle =
    "The intersection of the zonotopes (CORA's zonoBundle(list)): at least one, of one "
    "dimension and one batch shape.";

// ZonoBundle_ZonoBundle_2
inline constexpr const char *ZonoBundle_ZonoBundle_2 =
    "The bundle of a constrained zonotope or a polytope (CORA's zonoBundle(S)).";

// ZonoBundle_ZonoBundle_3
inline constexpr const char *ZonoBundle_ZonoBundle_3 =
    "The zonotope bundle of a polytope: the zonotopes that intersect to it.";

// ZonoBundle_cart_prod
inline constexpr const char *ZonoBundle_cart_prod =
    "The Cartesian product with a bundle (every pair of members), a zonotope, a box or a "
    "point (n2), member by member: exact.";

// ZonoBundle_con_zonotope
inline constexpr const char *ZonoBundle_con_zonotope =
    "The same set as a constrained zonotope: the first member intersected exactly with the "
    "others in order (CORA's conZonotope(bundle)).";

// ZonoBundle_contains
inline constexpr const char *ZonoBundle_contains =
    "Whether the bundle contains points (..., n) (all), a zonotope, a box or a bundle, up to "
    "tol. method \"exact\", \"exact:zonotope\", \"exact:polytope\" (the polytope of the bundle) or "
    "\"approx\" (as \"exact\" for points only); not a batch.";

// ZonoBundle_empty
inline constexpr const char *ZonoBundle_empty =
    "The empty set of n >= 1 dimensions: the zonotopes {0} and {e_1}, which share no point. "
    "CORA's has one zonotope whose center has no column.";

// ZonoBundle_enclose
inline constexpr const char *ZonoBundle_enclose =
    "A bundle that encloses this one and S, member by member (S needs as many members).";

// ZonoBundle_enclose_3
inline constexpr const char *ZonoBundle_enclose_3 =
    "The same with the second set M this + S for a square M: M Z_i + S for a zonotope S, and "
    "M Z_i + the zonotope of the box around S for a bundle S.";

// ZonoBundle_generate_random
inline constexpr const char *ZonoBundle_generate_random =
    "A random bundle, as CORA's generateRandom: dimension (default 1..10) and nr_zonotopes "
    "(default 2..5), all members random zonotopes about one center, each moved so that the "
    "center stays inside.";

// ZonoBundle_intersect
inline constexpr const char *ZonoBundle_intersect =
    "The intersection with a bundle, a zonotope or a box (CORA's and_): exact, the members of "
    "both.";

// ZonoBundle_is_intersecting
inline constexpr const char *ZonoBundle_is_intersecting =
    "Whether the bundle meets a bundle, a zonotope, a box or points (..., n) (all inside). "
    "Type \"exact\" asks whether the bundle of both is empty; \"approx\" tests the boxes, S's "
    "enlarged by tol. Not a batch; tol is used for points and \"approx\" only (as CORA).";

// ZonoBundle_isequal
inline constexpr const char *ZonoBundle_isequal =
    "Whether the bundles are the same set: the members agree one by one, else each contains "
    "the other. Not a batch; tol: the repository one.";

// ZonoBundle_linear_map
inline constexpr const char *ZonoBundle_linear_map =
    "M * bundle for a matrix M (..., k, n) (CORA's mtimes): every member mapped, an "
    "enclosure.";

// ZonoBundle_origin
inline constexpr const char *ZonoBundle_origin =
    "The origin {0} in n >= 1 dimensions: one member without generators (CORA's origin).";

// ZonoBundle_parallel_sets
inline constexpr const char *ZonoBundle_parallel_sets = "The number of zonotopes in the bundle.";

// ZonoBundle_plus
inline constexpr const char *ZonoBundle_plus =
    "The Minkowski sum with a point v (..., n), a zonotope, a box or a bundle: every member "
    "plus every member of S (k1 k2 members, Althoff and Krogh, CDC 2011, Prop. 2: an "
    "enclosure; CORA adds the box of a bundle S, docs/cora-differences.md).";

// ZonoBundle_polytope
inline constexpr const char *ZonoBundle_polytope =
    "The halfspace form: the intersection of the polytopes of the members (CORA's polytope).";

// ZonoBundle_quad_map
inline constexpr const char *ZonoBundle_quad_map =
    "An enclosure of {(x' Q_i x)_i | x in bundle}: every member's quad_map (CORA's quadMap).";

// ZonoBundle_rand_point
inline constexpr const char *ZonoBundle_rand_point =
    "N random points as rows (N, n): type \"standard\" or \"extreme\", as ConZonotope::rand_point "
    "of the constrained zonotope. Not a batch.";

// ZonoBundle_reduce
inline constexpr const char *ZonoBundle_reduce =
    "Every member reduced to at most order * n generators (CORA's reduce), method \"girard\".";

// ZonoBundle_replace
inline constexpr const char *ZonoBundle_replace =
    "The bundle with member `index` (0-based) replaced by Z (CORA's replace).";

// ZonoBundle_representsa
inline constexpr const char *ZonoBundle_representsa =
    "Whether the bundle is also a set of the CORA type (\"origin\", \"interval\", \"emptySet\", "
    "\"conZonotope\", \"polytope\", ...); the converted set is not returned. Not a batch.";

// ZonoBundle_split
inline constexpr const char *ZonoBundle_split =
    "The two sets (CORA's split(zB, N)) cut at the middle of coordinate N (0-based) of the "
    "box around the bundle: the intersections with the two halves of the box; and for every "
    "coordinate (split(zB)). Not a batch.";

// ZonoBundle_split_2
inline constexpr const char *ZonoBundle_split_2 = "The two bundles that halve it.";

// ZonoBundle_unite
inline constexpr const char *ZonoBundle_unite =
    "An enclosure of the union with a bundle, a zonotope or a box (CORA's or): the union of "
    "the constrained zonotopes (ConZonotope::unite), as a bundle. Not a batch.";

// ZonoBundle_zonotope
inline constexpr const char *ZonoBundle_zonotope =
    "The member of least volume, the product of the sums of |G| per row (CORA's zonotope): an "
    "enclosure of the bundle. Not a batch.";

// ZonoBundle_zonotopes
inline constexpr const char *ZonoBundle_zonotopes =
    "The members (CORA's Z) and their number (CORA's parallelSets).";

// Zonotope
inline constexpr const char *Zonotope =
    "The set {c + G b | |b|_inf <= 1} of a center and generators, batched, or a set of "
    "matrices.";

// ZonotopeExpmMixedResult
inline constexpr const char *ZonotopeExpmMixedResult =
    "The result of expm_mixed of a matrix zonotope: the terms to the intermediate order, the "
    "rest of the series, the powers of orders 1 to the intermediate order, those of the "
    "second part and the remainder box.";

// ZonotopeExpmMixedResult_enclosure
inline constexpr const char *ZonotopeExpmMixedResult_enclosure =
    "The enclosure of the exponential of a matrix zonotope.";

// ZonotopeExpmMixedResult_enclosure_rest
inline constexpr const char *ZonotopeExpmMixedResult_enclosure_rest =
    "The part of the enclosure from the rest of the series.";

// ZonotopeExpmMixedResult_powers
inline constexpr const char *ZonotopeExpmMixedResult_powers = "The powers of the matrix zonotope.";

// ZonotopeExpmMixedResult_powers2
inline constexpr const char *ZonotopeExpmMixedResult_powers2 =
    "The squared powers of the matrix zonotope.";

// ZonotopeExpmMixedResult_remainder
inline constexpr const char *ZonotopeExpmMixedResult_remainder = "The remainder of the series.";

// Zonotope_Zonotope
inline constexpr const char *Zonotope_Zonotope =
    "The zonotope of the center c (batch..., n) and the generators G (batch..., h, n), one "
    "generator per row.";

// Zonotope_Zonotope_2
inline constexpr const char *Zonotope_Zonotope_2 =
    "The zonotope of another set class, as the member of that class (CORA's zonotope(S)).";

// Zonotope_Zonotope_3
inline constexpr const char *Zonotope_Zonotope_3 = "The zonotope that holds a capsule.";

// Zonotope_Zonotope_7
inline constexpr const char *Zonotope_Zonotope_7 =
    "The zonotope of least volume that a zonotope bundle is contained in.";

// Zonotope_Zonotope_8
inline constexpr const char *Zonotope_Zonotope_8 = "The zonotope that holds a polynomial zonotope.";

// Zonotope_abs
inline constexpr const char *Zonotope_abs =
    "|c| and |G| entrywise, as CORA computes it: not the image of the set under abs.";

// Zonotope_ball_radius
inline constexpr const char *Zonotope_ball_radius =
    "An upper bound (...) of the distance from the center: the smaller of the sum of the "
    "generator lengths and the 2-norm of the radius of the box around the zonotope.";

// Zonotope_batch_shape
inline constexpr const char *Zonotope_batch_shape =
    "The shape of the batch of sets, () for one set.";

// Zonotope_boundary_point_2
inline constexpr const char *Zonotope_boundary_point_2 =
    "The point where the ray from the given start point (inside the zonotope) in direction "
    "dir leaves it.";

// Zonotope_box
inline constexpr const char *Zonotope_box =
    "The box around the zonotope as a zonotope: the same center, one axis generator per "
    "dimension with the radius of that dimension.";

// Zonotope_cart_prod
inline constexpr const char *Zonotope_cart_prod =
    "The Cartesian product with a zonotope, a box or a point (n2): centers stack, generators "
    "go on the block diagonal.";

// Zonotope_center
inline constexpr const char *Zonotope_center =
    "The center c (batch..., elem...) and the generators G (batch..., h, elem...).";

// Zonotope_compact
inline constexpr const char *Zonotope_compact =
    "Without the generators of norm <= tol (method \"zeros\", the default); \"all\" also merges "
    "the parallel ones, \"aligned\" leaves the set as it is (as CORA). \"all\" is not for a "
    "batch.";

// Zonotope_constraints_satisfied
inline constexpr const char *Zonotope_constraints_satisfied =
    "Whether C x < d for every x in the zonotope (sufficient: false says nothing); C (k, n) "
    "and d (..., k). For a batch, whether it holds for every member.";

// Zonotope_contains
inline constexpr const char *Zonotope_contains =
    "Whether the zonotope contains the points p (..., n), a zonotope or a box, up to tol; "
    "method \"exact\", \"exact:venum\", \"approx\" or \"approx:st\". The points answer a mask, one "
    "flag per point (..., a 0-d mask for one point). Not a batch.";

// Zonotope_convex_hull
inline constexpr const char *Zonotope_convex_hull =
    "A zonotope that encloses the convex hull of the zonotope and a zonotope, a box or a "
    "point.";

// Zonotope_corners
inline constexpr const char *Zonotope_corners =
    "The corners c + G s for every sign vector s in {-1, 1}^m, as rows (..., 2^m, n): they "
    "contain the vertices, so a convex set holds Z if it holds them. At most 30 generators.";

// Zonotope_cubic_map
inline constexpr const char *Zonotope_cubic_map =
    "An enclosure of {(x' T_i x) x | x in Z}: T[i][k] are the (n, n) matrices of output i, "
    "z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k that enter output i (empty: all).";

// Zonotope_cubic_map_2
inline constexpr const char *Zonotope_cubic_map_2 =
    "An enclosure of {(x1' T_i x2) x3 | x1 in Z, x2 in Z2, x3 in Z3}, with z_i as above.";

// Zonotope_dominant_directions
inline constexpr const char *Zonotope_dominant_directions =
    "n generators (as columns, (n, n)) that span a parallelotope of small volume around the "
    "zonotope: of the filter_length1 longest generators, the n-subsets of the filter_length2 "
    "largest determinants, and of them the least volume (CORA: n + 5 and n + 3). Not a batch.";

// Zonotope_elem_rank
inline constexpr const char *Zonotope_elem_rank =
    "The rank of the elements (1 for vectors, 2 for matrices), their shape, the batch shape "
    "and the number h of generators.";

// Zonotope_elem_shape
inline constexpr const char *Zonotope_elem_shape =
    "The shape of one element: (n) for vectors, (r, c) for matrices.";

// Zonotope_enclose
inline constexpr const char *Zonotope_enclose =
    "A zonotope that encloses both (CORA's enclose): the generators in common are combined as "
    "in linear_combination, the others of the longer one are kept.";

// Zonotope_enclose_2
inline constexpr const char *Zonotope_enclose_2 =
    "The same with the second zonotope M * Z + Zplus (CORA's enclose(Z, M, Zplus)), for a "
    "square M (..., n, n): the enclosure of a set and its image under a map and a shift.";

// Zonotope_enclose_many
inline constexpr const char *Zonotope_enclose_many =
    "A box in the frame whose first axis is the direction (n), as a zonotope, around the "
    "zonotopes (each reduced to order 1), and the inverse of the frame. Not a batch.";

// Zonotope_enclose_points
inline constexpr const char *Zonotope_enclose_points =
    "A zonotope that contains the points (N, n): method \"maiga\" (default) or \"stursberg\"; "
    "with a frame U (n, n) (orthogonal) the box around the points in that frame.";

// Zonotope_exact_plus
inline constexpr const char *Zonotope_exact_plus =
    "The Minkowski sum in which the first min(m, m2, k) generators are added pairwise (the "
    "sums of points with the same coefficients on them), a subset of the plus; k defaults to "
    "all.";

// Zonotope_filter_out
inline constexpr const char *Zonotope_filter_out =
    "The indices (0-based) of the zonotopes of a list that no other one contains (CORA's "
    "filterOut keeps the cells that no union of the others covers; this is the easy cover).";

// Zonotope_from_interval_matrix
inline constexpr const char *Zonotope_from_interval_matrix =
    "The matrix zonotope of an interval matrix A (an Interval of matrix bounds): the center "
    "matrix and one generator per entry, column by column (CORA's "
    "intervalMatrix.matZonotope).";

// Zonotope_generate_random
inline constexpr const char *Zonotope_generate_random =
    "A random zonotope, as CORA's generateRandom: dimension (default that of center, else "
    "1..10), center, nr_generators (default 2 dimension), distribution of the lengths "
    "(\"uniform\", \"exp\", \"gamma\").";

// Zonotope_generator_length
inline constexpr const char *Zonotope_generator_length =
    "The Euclidean length of every generator, a row (..., 1, m).";

// Zonotope_generators
inline constexpr const char *Zonotope_generators =
    "The generators G (batch..., h, elem...), one per row.";

// Zonotope_hausdorff_distance_to_box
inline constexpr const char *Zonotope_hausdorff_distance_to_box =
    "A bound on the Euclidean Hausdorff distance between the zonotope and its box, (...): "
    "method \"exact\" (sampled directions, CORA's default for n <= 3), \"naive\" (the norm of the "
    "radius, the default above), \"wgreedy\" or \"wopt\". \"ell\" is not supported.";

// Zonotope_intersect
inline constexpr const char *Zonotope_intersect =
    "A zonotope that encloses the intersection with a zonotope. Two boxes intersect exactly "
    "(an error if they do not meet, as the empty set is not a class yet). Otherwise "
    "\"averaging\" weights the generators of both; \"conZonotope\" (CORA's default) needs "
    "ConZonotope.";

// Zonotope_intersect_strip
inline constexpr const char *Zonotope_intersect_strip =
    "A zonotope that encloses the intersection with the strips |C x - y| <= phi (C (k, n), "
    "phi and y (k)): center c + L (y - C c), generators [(I - L C) G, L diag(phi)] for a gain "
    "L.";

// Zonotope_is_bounded
inline constexpr const char *Zonotope_is_bounded = "Always true: a zonotope is bounded.";

// Zonotope_is_full_dim
inline constexpr const char *Zonotope_is_full_dim =
    "Whether the generators span the space (their rank is n; singular values up to tol count "
    "as zero), and with the second form also a basis (n, r) of their span (the identity if "
    "full). Not a batch. tol default: the repository tolerance (docs/architecture.md).";

// Zonotope_is_full_dim_subspace
inline constexpr const char *Zonotope_is_full_dim_subspace =
    "Whether the zonotope lies in a lower-dimensional subspace, and a basis of the span if "
    "so.";

// Zonotope_is_intersecting
inline constexpr const char *Zonotope_is_intersecting =
    "Whether the zonotope and a zonotope, a box or points (..., n) (a mask, one flag per "
    "point) intersect, with S enlarged by tol (default: the repository tolerance). method "
    "\"exact\" decides by a linear program, \"approx\" tests the boxes around the sets. Not a "
    "batch.";

// Zonotope_isequal
inline constexpr const char *Zonotope_isequal =
    "Whether the zonotope equals a zonotope, a box or a point (n): the centers agree (as "
    "within_tol) and so do the generators after compact \"all\", up to order and sign. Not a "
    "batch. tol default: the repository tolerance.";

// Zonotope_linear_combination
inline constexpr const char *Zonotope_linear_combination =
    "Encloses the segments between matching points of Z and Z2 = M*Z + t (same generator "
    "factors): 2m + 1 generators.";

// Zonotope_linear_map
inline constexpr const char *Zonotope_linear_map =
    "M * Z for a matrix M (..., k, n): exact, {M x | x in Z} (NumPy's M @ x for every point; "
    "for a matrix zonotope M (k, r) times every matrix (r, c)). The batch dims of M "
    "broadcast.";

// Zonotope_mat_zonotope
inline constexpr const char *Zonotope_mat_zonotope =
    "The same set as a matrix zonotope of n x 1 matrices (CORA's zonotope.matZonotope).";

// Zonotope_matrix
inline constexpr const char *Zonotope_matrix =
    "The matrix zonotope {C + sum_i b_i G_i | |b|_inf <= 1} of the center C (batch..., r, c) "
    "and the generators G (batch..., h, r, c).";

// Zonotope_mink_diff
inline constexpr const char *Zonotope_mink_diff =
    "The Minkowski difference with a zonotope, by the method.";

// Zonotope_minnorm
inline constexpr const char *Zonotope_minnorm =
    "The distance from the center to the boundary () (the largest ball about the center in "
    "the set; 0 if the set is flat) and the nearest point of the boundary (n). Not a batch.";

// Zonotope_nr_generators
inline constexpr const char *Zonotope_nr_generators = "The number h of generators.";

// Zonotope_origin
inline constexpr const char *Zonotope_origin =
    "The origin {0} in n dimensions (no generators), n >= 1.";

// Zonotope_plus
inline constexpr const char *Zonotope_plus =
    "The Minkowski sum: the centers add, the generators are joined.";

// Zonotope_plus_2
inline constexpr const char *Zonotope_plus_2 =
    "The Minkowski sum with a box: its center adds, its radius becomes n axis generators.";

// Zonotope_polytope
inline constexpr const char *Zonotope_polytope =
    "The same set in halfspace form (CORA's polytope): the facets [C; -C] x <= [d; d'] of the "
    "cross products of its generators, in CORALean's order and arithmetic. Not a batch.";

// Zonotope_project_high_dim
inline constexpr const char *Zonotope_project_high_dim =
    "The zonotope in N dimensions whose state dims[i] is state i of this one and zero "
    "elsewhere (CORA's projectHighDim_); dims lists positions 0..N-1, a repeated one keeps "
    "the last.";

// Zonotope_quad_map
inline constexpr const char *Zonotope_quad_map =
    "An enclosure of {(x' Q_i x)_i | x in Z}: Q[i] are the (n, n) matrices of the outputs. "
    "Its center and generators are those of CORA's quadMap (squares, then the mixed terms); "
    "with at most one nonzero Q a single box generator. (matZonotope entries of Q are not "
    "supported.)";

// Zonotope_quad_map_2
inline constexpr const char *Zonotope_quad_map_2 =
    "An enclosure of {(x1' Q_i x2)_i | x1 in Z, x2 in Z2}.";

// Zonotope_rand_point
inline constexpr const char *Zonotope_rand_point =
    "N random points c + G b, rows (..., N, n): b ~ U[-1, 1]^m for type \"standard\", b from "
    "the corners {-1, 1}^m (points on the boundary) for \"extreme\".";

// Zonotope_rank
inline constexpr const char *Zonotope_rank =
    "The rank of the generators (singular values up to tol count as zero). Not a batch. tol "
    "default: the repository tolerance (docs/architecture.md; CORA's own default is 0).";

// Zonotope_reduce
inline constexpr const char *Zonotope_reduce =
    "A zonotope of at most order * n generators (n the dimension) that contains this one, by "
    "Girard's method: the longest generators stay, the others become a box. Not a batch.";

// Zonotope_reduce_adaptive
inline constexpr const char *Zonotope_reduce_adaptive =
    "CORA's reduce(Z, 'adaptive', diag_percent): the generators of least Girard metric are "
    "boxed while the box's distance stays within diag_percent of ||box(Z)|| (CORALean's "
    "reduceAdaptive); the others stay in order, then n box generators. Not a batch.";

// Zonotope_reduce_pca
inline constexpr const char *Zonotope_reduce_pca =
    "CORA's reduce(Z, 'pca', 1): with more nonzero generators than dimensions, the box of the "
    "generators in their principal axes (the left singular vectors of G G'). Not a batch.";

// Zonotope_reduce_under_approx
inline constexpr const char *Zonotope_reduce_under_approx =
    "A zonotope inside this one with at most order * n generators (CORA's reduceUnderApprox), "
    "method \"yang\", \"raghuraman\" or \"kochdumper\". Not a batch.";

// Zonotope_representsa
inline constexpr const char *Zonotope_representsa =
    "Whether the zonotope is also a set of the CORA type (\"origin\", \"point\", \"interval\", "
    "\"capsule\", ...), judged after dropping the zero generators. Not a batch.";

// Zonotope_rotate
inline constexpr const char *Zonotope_rotate =
    "The rotation by angle (radians) in the plane of the two states dims (0-based, "
    "different): the center and every generator turn by [cos -sin; sin cos] there. Exact in "
    "real numbers.";

// Zonotope_simplex
inline constexpr const char *Zonotope_simplex =
    "A simplex (n + 1 halfspaces) that contains the zonotope (CORA's simplex). Not a batch.";

// Zonotope_split
inline constexpr const char *Zonotope_split =
    "The two halves of the box around the zonotope cut at the center of coordinate N "
    "(0-based) (CORA's split(Z, N)), and the list for every coordinate (split(Z)). The pieces "
    "enclose Z. CORA indexes the nonzero generators of the box, so a flat coordinate shifts "
    "or breaks it.";

// Zonotope_split_2
inline constexpr const char *Zonotope_split_2 =
    "The two zonotopes that halve it along the generator of largest length.";

// Zonotope_split_3
inline constexpr const char *Zonotope_split_3 =
    "The two halves along generator N (0-based) of the zonotope reduced to at most max_order "
    "(CORA's split(Z, N, maxOrder)): centers c -+ g_N/2, that generator halved. They cover Z.";

// Zonotope_split_first_gen
inline constexpr const char *Zonotope_split_first_gen =
    "The two halves along the generator g_j of largest sum_k |g_j' g_k| (CORA's "
    "splitFirstGen, which passes the index to a split by coordinate; CORA.cpp splits that "
    "generator). No generator: the zonotope twice. Not a batch.";

// Zonotope_split_longest_gen
inline constexpr const char *Zonotope_split_longest_gen =
    "The two halves along the longest generator, centers c + g/2 first (CORA's "
    "splitLongestGen); no generator: the zonotope twice. Not a batch.";

// Zonotope_stack
inline constexpr const char *Zonotope_stack =
    "A batch of zonotopes of one dimension (and batch shape) as one; those with fewer "
    "generators than the most are padded with zero generators.";

// Zonotope_stacked
inline constexpr const char *Zonotope_stacked =
    "The vector zonotope of a matrix zonotope's matrices stacked column by column (CORA's "
    "matZonotope.zonotope, MATLAB's vec): rows * cols dimensions.";

// Zonotope_tensor_multiplication
inline constexpr const char *Zonotope_tensor_multiplication =
    "A zonotope (0, H) that encloses {sum_jkl M[i, j, k, l] x_j x_k x_l | x in Z} for a "
    "zonotope centered at the origin and a tensor M (n, n, n, n).";

// Zonotope_tensor_multiplication_zono
inline constexpr const char *Zonotope_tensor_multiplication_zono =
    "The same for a tensor in a zonotope {M_c + sum_i b_i M_i | |b|_inf <= 1} (M_c and the "
    "M_i third-order tensors): the Minkowski sum of the results for M_c and for every M_i.";

// Zonotope_transpose
inline constexpr const char *Zonotope_transpose =
    "The transpose of every matrix of a matrix zonotope: exact.";

// Zonotope_underapproximate_2
inline constexpr const char *Zonotope_underapproximate_2 =
    "A zonotope inside this one, as the rows of S select generators.";

// Zonotope_unite
inline constexpr const char *Zonotope_unite =
    "A zonotope that contains the union with the sets Zs (CORA's or): method \"linprog\" "
    "(default), \"iterative\" or \"parallelotope\". Not a batch.";

// Zonotope_vertex_matrices
inline constexpr const char *Zonotope_vertex_matrices =
    "The 2^h corner matrices C +- G_1 +- ... +- G_h of a matrix zonotope, one tensor (K, "
    "rows, cols) per batch member, each once, in ascending lexicographic order. At most 20 "
    "generators.";

// Zonotope_volume
inline constexpr const char *Zonotope_volume =
    "The volume (...): method \"exact\" (default) is 2^n times the sum of |det| over the "
    "n-subsets of generators, \"alamo\" is a lower bound.";

// Zonotope_zonotope_norm
inline constexpr const char *Zonotope_zonotope_norm =
    "The norm () of the point p (n) w.r.t. the zonotope centered at the origin (its center is "
    "ignored): min s with G beta = p, |beta|_inf <= s, by a linear program; infinity if p is "
    "not in the span of the generators. Not a batch.";

// Zonotope_zonotope_norm_minimizer
inline constexpr const char *Zonotope_zonotope_norm_minimizer =
    "The norm and the minimizer beta (m) (an empty (0) if the norm is infinite); a warning if "
    "the center is not the origin, as the minimizer is then not valid.";

// acos
inline constexpr const char *acos = "The arccosine of an expression.";

// acosh
inline constexpr const char *acosh = "The inverse hyperbolic cosine of an expression.";

// add
inline constexpr const char *add = "The specifications of both lists in one (CORA's add).";

// asin
inline constexpr const char *asin = "The arcsine of an expression.";

// asinh
inline constexpr const char *asinh = "The inverse hyperbolic sine of an expression.";

// atan
inline constexpr const char *atan = "The arctangent of an expression.";

// atanh
inline constexpr const char *atanh = "The inverse hyperbolic tangent of an expression.";

// backend
inline constexpr const char *backend =
    "The backend of `spec`: \"eigen\", \"lean\", \"torch\" (CPU), \"torch:cuda\" or "
    "\"torch:cuda:1\", "
    "the torch ones with an optional \",custom_backward\" (the hand-written backward pass of "
    "the matrix exponential). The same spec gives the same backend object.";

// backprop
inline constexpr const char *backprop =
    "neuralNetwork.backprop: the input gradient at the point x (in) of the output gradient g "
    "(out).";

// backprop_zonotope_batch
inline constexpr const char *backprop_zonotope_batch =
    "neuralNetwork.backpropZonotopeBatch of a ReLU chain with the lines held: the zonotope (c "
    "(n), G (n, h)) forward, every error a generator, then grad_c (k) and grad_gen (k, q) "
    "backward.";

// binary_pairs
inline constexpr const char *binary_pairs =
    "The entries of the table, by operation, then class; then those registered at run time.";

// cart_prod
inline constexpr const char *cart_prod = "The Cartesian product {(x, y) | x in S1, y in S2}.";

// checks_enabled
inline constexpr const char *checks_enabled =
    "Whether this thread checks inputs: its innermost ChecksScope, else the process default.";

// compare_agents
inline constexpr const char *compare_agents = "Compares agents on an environment.";

// compute_fgsm_attack
inline constexpr const char *compute_fgsm_attack =
    "neuralNetwork.computeFGSMAttack of a ReLU chain: x (n) moved by epsilon along the sign "
    "of the gradient of the loss whose derivative at the output is softmax(y) - t.";

// contains
inline constexpr const char *contains =
    "Whether S2 is a subset of S1 enlarged by tol in the infinity norm. tol default: the "
    "repository tolerance (docs/architecture.md).";

// convex_hull
inline constexpr const char *convex_hull = "A set that encloses the convex hull of S1 and S2.";

// cora_color
inline constexpr const char *cora_color =
    "The color of `identifier`: a CORA name (\"CORA:reachSet\", \"CORA:next\", ...), a palette "
    "name (\"CORA:blue\") or its number (\"CORA:color3\"); \":light\" or \":dark\" mixes it by "
    "`alpha`.";

// cora_vnncomp_options
inline constexpr const char *cora_vnncomp_options =
    "CORA's getDefaultVNNCOMPoptions of a benchmark (a year suffix _2024 is dropped): the "
    "conzonotope bounding with zonotack, the PGD attack around it.";

// cos
inline constexpr const char *cos = "The cosine of an expression.";

// cosh
inline constexpr const char *cosh = "The hyperbolic cosine of an expression.";

// current_tolerance
inline constexpr const char *current_tolerance =
    "The tolerance on this thread without an argument: its innermost ToleranceScope, else the "
    "process default; empty if both are unset.";

// dependent_terms
inline constexpr const char *dependent_terms =
    "The dependent terms of the Taylor series of exp(M r): {r^2 [M]^2 (exact), I + [M] r + "
    "[M]^2 r^2 / 2 (the loop's H)}, each rebuilt from center and radius. A is square.";

// dtype
inline constexpr const char *dtype =
    "This thread's dtype: its innermost DTypeScope, else the process default.";

// evaluate_interval_batch_custom
inline constexpr const char *evaluate_interval_batch_custom =
    "evaluate_interval_batch with the backward pass of CORA's backpropIntervalBatch.";

// evaluate_network
inline constexpr const char *evaluate_network = "The layers in order on the zonotope.";

// evaluate_zonotope_batch_custom
inline constexpr const char *evaluate_zonotope_batch_custom =
    "evaluate_zonotope_batch with the backward pass of CORA's backpropZonotopeBatch (exact: "
    "through the lines' bounds, CORA's exact_backprop). The gradients of dr (if any) and of "
    "the centers and generators go back to c, G and the weights.";

// exp
inline constexpr const char *exp = "The exponential of an expression.";

// explain
inline constexpr const char *explain =
    "neuralNetwork.explain, CORA's method standard: the features (0-based) freed in the "
    "order.";

// expm
inline constexpr const char *expm =
    "The enclosure of exp(M) over the set: the series to order max_order (default 10) with "
    "the dependent terms of the second order and the remainder, at the step r = 1.";

// expm_3
inline constexpr const char *expm_3 =
    "The series continued from initial_power = [A]^initial_order: its terms from that order "
    "on, with the remainder (the lower ones are the caller's); r is not used, as in CORA.";

// expm_absolute_bound
inline constexpr const char *expm_absolute_bound =
    "The bound of the absolute value of the matrix exponential of an interval matrix at time "
    "t.";

// expm_different_algorithms
inline constexpr const char *expm_different_algorithms =
    "The same, and style 4: the enclosure of expm at the step 1.";

// expm_independent
inline constexpr const char *expm_independent =
    "The enclosure of exp(M) with every power evaluated on its own, without the dependent "
    "terms (CORA's expmInd), from order 0 with [A]^0 = I.";

// expm_independent_2
inline constexpr const char *expm_independent_2 =
    "The same continued from initial_power = [A]^initial_order, as expm does.";

// expm_independent_mixed
inline constexpr const char *expm_independent_mixed =
    "The series in two parts with independent powers: the sum to intermediate_order >= 1, and "
    "the rest of it up to max_order with the remainder (CORA's expmIndMixed).";

// expm_mixed
inline constexpr const char *expm_mixed =
    "The series in two parts: the sum to intermediate_order >= 2 with the dependent terms, "
    "and the rest of it up to max_order with the remainder.";

// expm_norm_infinity
inline constexpr const char *expm_norm_infinity =
    "CORA's closed-form bound of the infinity norm of the exponential's remainder at time t "
    "(expmNormInf), and its matrix bound (expmAbsoluteBound) for square A.";

// expm_one_param
inline constexpr const char *expm_one_param =
    "The Taylor series of exp(M r) to max_order for the matrices C + b G_1 of a set with one "
    "generator (CORALean's K(r), Althoff and Dolan, ACC 2012), with the remainder box beside "
    "it.";

// expm_taylor_horner_scaling
inline constexpr const char *expm_taylor_horner_scaling =
    "The exponential by CORA's other algorithms, for the order max_order: style 0 the Taylor "
    "series, 1 Horner's scheme, 2 Horner on [A] / 2^p squared p times. Nothing where the norm "
    "is too large.";

// exponential_remainder
inline constexpr const char *exponential_remainder =
    "The remainder box [-W, W] of the Taylor series to order max_order: W = exp(|M|) - sum "
    "|M|^i / i!; Inf where exp(|M|) is not a number. A is square.";

// fourier_motzkin_bounds
inline constexpr const char *fourier_motzkin_bounds =
    "The factor box of {x in [-1, 1]^q | C x <= d}, C (p, q), d (p, 1), after k passes of "
    "Koller et al., ICLR 2026, Prop. 3 from the unit box "
    "(`conZonotope.fourierMotzkinBounds`).";

// generate_random
inline constexpr const char *generate_random =
    "neuralNetwork.generateRandom on CORA.cpp's units: the sizes given (0: drawn from "
    "size_draws in that order) and per layer the units of W (m, n) and b (m).";

// init_weights
inline constexpr const char *init_weights =
    "neuralNetwork.initWeights on CORA.cpp's draws: the new W (a box) of every layer in which "
    "(all if empty), none for a layer kept; per layer drawn again the units (glorot m n) or, "
    "with normals, shi's m n standard normals, which the oracle only scales.";

// input_neuron_order
inline constexpr const char *input_neuron_order =
    "neuralNetwork.getInputNeuronOrder (0-based): \"in-order\", \"snake\" or \"sensitivity\" at x; "
    "the input size is (C, H, W) or empty.";

// intersect
inline constexpr const char *intersect = "The intersection of S1 and S2 (CORA's and).";

// inverse
inline constexpr const char *inverse =
    "The inverse of untimed specifications of one type (CORA's inverse): safe sets become the "
    "unsafe set of their intersection; one unsafe set becomes a safe set; several unsafe sets "
    "become the unsafe sets that cover the complement of their union.";

// is_empty
inline constexpr const char *is_empty =
    "Whether the list holds no specification (CORA's isempty: a specification always has a "
    "set).";

// is_intersecting
inline constexpr const char *is_intersecting =
    "Whether S1 and S2 intersect, up to tol (same default).";

// isequal
inline constexpr const char *isequal =
    "Whether S1 and S2 are the same set, up to tol (same default; what tol relaxes is the "
    "class's: the bounds of an interval, the center and generators of a zonotope).";

// lean
inline constexpr const char *lean = "The id of the lean backend.";

// lean_Certified
inline constexpr const char *lean_Certified =
    "An answer of the oracle: `value` as CORA's operation would answer, a proof when `proved` "
    "(otherwise the oracle found none, which says nothing).";

// lean_Certified_proved
inline constexpr const char *lean_Certified_proved = "Whether CORALean proved it.";

// lean_Certified_value
inline constexpr const char *lean_Certified_value = "Whether the property holds.";

// lean_Fullspace
inline constexpr const char *lean_Fullspace =
    "The whole space R^n, and its operations of the oracle.";

// lean_Fullspace_Fullspace
inline constexpr const char *lean_Fullspace_Fullspace = "The whole space of n dimensions.";

// lean_Fullspace_box
inline constexpr const char *lean_Fullspace_box =
    "The box around the whole space, as a whole space.";

// lean_Fullspace_center
inline constexpr const char *lean_Fullspace_center = "The center of the whole space.";

// lean_Fullspace_complement
inline constexpr const char *lean_Fullspace_complement = "The complement of the whole space.";

// lean_Fullspace_contains
inline constexpr const char *lean_Fullspace_contains =
    "Whether the set contains / meets a box: contains proves the containment, is_intersecting "
    "the disjointness.";

// lean_Fullspace_convex_hull
inline constexpr const char *lean_Fullspace_convex_hull =
    "The convex hull of the whole space and another one.";

// lean_Fullspace_dim
inline constexpr const char *lean_Fullspace_dim = "The dimension.";

// lean_Fullspace_enclose_points
inline constexpr const char *lean_Fullspace_enclose_points =
    "R^n of the dimension of the points (n, N), and R^N.";

// lean_Fullspace_inf
inline constexpr const char *lean_Fullspace_inf = "R^n, and the oracle's box of it.";

// lean_Fullspace_intersect
inline constexpr const char *lean_Fullspace_intersect =
    "The intersection with a set: that set. The Minkowski sum, the convex hull: R^n.";

// lean_Fullspace_interval
inline constexpr const char *lean_Fullspace_interval =
    "The set and its interval hull (-Inf, Inf)^n; the empty interval at n = 0.";

// lean_Fullspace_is_bounded
inline constexpr const char *lean_Fullspace_is_bounded = "Whether the whole space is bounded.";

// lean_Fullspace_is_full_dim
inline constexpr const char *lean_Fullspace_is_full_dim =
    "Whether the whole space has a nonempty interior.";

// lean_Fullspace_is_intersecting
inline constexpr const char *lean_Fullspace_is_intersecting =
    "Whether the whole space intersects another set.";

// lean_Fullspace_isequal
inline constexpr const char *lean_Fullspace_isequal = "Whether the whole space equals another one.";

// lean_Fullspace_lift
inline constexpr const char *lean_Fullspace_lift =
    "The whole space lifted to N dimensions, its coordinates at the positions dims.";

// lean_Fullspace_plus
inline constexpr const char *lean_Fullspace_plus =
    "The Minkowski sum of the whole space and another set.";

// lean_Fullspace_project
inline constexpr const char *lean_Fullspace_project =
    "The projection onto dims, and the embedding into N dimensions (proj as dims of lift).";

// lean_Fullspace_project_high_dim
inline constexpr const char *lean_Fullspace_project_high_dim =
    "The whole space in N dimensions with its coordinates at the positions dims.";

// lean_Fullspace_radius
inline constexpr const char *lean_Fullspace_radius =
    "The radius and the volume (Inf, Inf for 0 < n), and the complement (the empty set).";

// lean_Fullspace_volume
inline constexpr const char *lean_Fullspace_volume = "The volume of the whole space.";

// lean_LinearSys
inline constexpr const char *lean_LinearSys =
    "The reachability of x' = A x + B u, computed by CORALean.";

// lean_LinearSys_reach
inline constexpr const char *lean_LinearSys_reach =
    "The reachable sets from X0 over [0, t_final] by the algorithm \"standard\" in steps of "
    "alg.time_step (t_final / time_step must be an integer); the Taylor series has "
    "alg.taylor_terms terms, zonotopes are reduced to alg.zonotope_order.";

// lean_MatrixVertices
inline constexpr const char *lean_MatrixVertices =
    "The result of vertices: the corner matrices and a box E that encloses the rounding "
    "errors.";

// lean_MatrixVertices_E
inline constexpr const char *lean_MatrixVertices_E = "The error of the vertices.";

// lean_MatrixVertices_V
inline constexpr const char *lean_MatrixVertices_V = "The vertices of the interval matrix.";

// lean_ReachSet
inline constexpr const char *lean_ReachSet =
    "The reachable sets of a linear system: at the end of the steps and over them.";

// lean_ReachSet_time_interval
inline constexpr const char *lean_ReachSet_time_interval = "The sets over the steps.";

// lean_ReachSet_time_point
inline constexpr const char *lean_ReachSet_time_point = "The sets at the end of the steps.";

// lean_Vertices
inline constexpr const char *lean_Vertices =
    "The vertices of a set as columns of V, and a box E that encloses the rounding errors.";

// lean_Vertices_E
inline constexpr const char *lean_Vertices_E = "The error of the vertices.";

// lean_Vertices_V
inline constexpr const char *lean_Vertices_V = "The vertices of the box.";

// log
inline constexpr const char *log = "The natural logarithm of an expression.";

// make_loss
inline constexpr const char *make_loss =
    "The loss of the options, e.g. make_loss(SetOptions{...}); the options are validated.";

// matrix_power
inline constexpr const char *matrix_power =
    "The power A^k of a square matrix zonotope: the identity for k = 0, A for k = 1, else ((A "
    "A) A) ... with k factors, every product Zonotope::matmul.";

// normal_form
inline constexpr const char *normal_form =
    "neuralNetwork.normalForm of a chain of dense layers: the linear layers up to each "
    "activation fused, W_k W and W_k b + b_k (activations \"relu\", \"sigmoid\", \"tanh\", "
    "\"identity\" at the end).";

// order_pattern
inline constexpr const char *order_pattern =
    "neuralNetwork.getOrderPattern: the orders of the refinable layers' neurons from those "
    "given per layer (none: all 1).";

// plus
inline constexpr const char *plus =
    "The Minkowski sum S1 + S2, in the class of the operand of lower precedence.";

// powers_2
inline constexpr const char *powers_2 =
    "The powers of an interval matrix up to the maximal order, from the initial order.";

// propagate_bounds
inline constexpr const char *propagate_bounds =
    "The passes below take a chain of dense layers with ReLU or identity activations. The "
    "bounds of propagateBounds are those of each layer's outputs ((n), undefined: none), as "
    "NeuralNetwork's.";

// refinable_layers
inline constexpr const char *refinable_layers = "The layers of a network that can be refined.";

// refine
inline constexpr const char *refine =
    "neuralNetwork.refine: the orders of every layer after one step, from the orders given "
    "per layer and the heuristic per layer (empty: none); type \"all\", \"layer\" or \"neuron\", "
    "kind \"approx_error\", \"layer_bias\" or \"all\".";

// register_binary
inline constexpr const char *register_binary =
    "Registers the function f for the operation op on the classes left and right.";

// robustness_2
inline constexpr const char *robustness_2 =
    "The robustness of a trajectory: the least over the points in the specification's window "
    "(Inf if none), the trajectory interpolated at the window's center if no point is in it.";

// serves
inline constexpr const char *serves =
    "Whether the running oracle serves the op (`ping` lists it), e.g. \"zonotope.enlarge\"; an "
    "older oracle does not serve the newer ops. Asked once per oracle process.";

// set_checks_enabled
inline constexpr const char *set_checks_enabled =
    "The process default of the checks, for threads without a ChecksScope (initially true, or "
    "false if the environment has CORACPP_CHECKS=0).";

// set_default_backend
inline constexpr const char *set_default_backend =
    "The process default for threads without a BackendScope: initially $CORACPP_BACKEND, else "
    "Eigen in every build (libtorch only when chosen).";

// set_default_dtype
inline constexpr const char *set_default_dtype =
    "The process default dtype of new lean objects, for threads without a DTypeScope "
    "(initially \"binary64\"); an error on an unknown spec.";

// set_default_tolerance
inline constexpr const char *set_default_tolerance =
    "The process default for threads without a ToleranceScope; std::nullopt restores "
    "default_tol.";

// set_num_threads
inline constexpr const char *set_num_threads =
    "Sets the width of every pool to `n`; `n < 1` goes back to the default above. (libtorch's "
    "inter-op pool can be sized only once, so later calls leave it.)";

// sin
inline constexpr const char *sin = "The sine of an expression.";

// sinh
inline constexpr const char *sinh = "The hyperbolic sine of an expression.";

// split_logic
inline constexpr const char *split_logic =
    "The specifications of a list apart: those that are no temporal logic, and those that are "
    "(CORA's splitLogic), each in the order of the list.";

// sqrt
inline constexpr const char *sqrt = "The square root, a^(1/2).";

// tan
inline constexpr const char *tan = "The tangent of an expression.";

// tanh
inline constexpr const char *tanh = "The hyperbolic tangent of an expression.";

// td_target
inline constexpr const char *td_target =
    "The target r + (1 - terminated) gamma q of the rewards (B), flags (B) and values (B, 1).";

// tensor_ops
inline constexpr const char *tensor_ops = "Every operation of Tensor, as ops.def lists them.";

// unite
inline constexpr const char *unite = "A set that encloses the union of S1 and S2 (CORA's or).";

// use_cora_colors
inline constexpr const char *use_cora_colors =
    "Chooses the colors of everything plotted afterwards, as CORA's `useCORAcolors`: "
    "\"CORA:default\" (the next color of CORA's order, filled) or \"CORA:contDynamics\".";

// validate
inline constexpr const char *validate =
    "Raises CORA's error (CORA:wrongFieldValue, notSupported) for a value out of its range.";

// vnncomp_options
inline constexpr const char *vnncomp_options =
    "The VNN-COMP preset: CORA's, with Phase 2's bounds chosen on the dev sets "
    "(zonotope-alpha, backward_bound, alpha_method by benchmark).";

// volume_loss
inline constexpr const char *volume_loss =
    "CORA's volume loss of the generators (B, q, k): the mean over the batch of the sum over "
    "the outputs of log(2 r), r the sum of the absolute generators; zero (with gradient zero) "
    "where r = 0.";

} // namespace cora::docs

// ---------------------------------------  END OF CODE  ---------------------------------------- //
