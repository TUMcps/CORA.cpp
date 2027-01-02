# Identifiers of the generators of a zonotope

A zonotope may name the factor of every generator. Equal identifiers are the same factor in two sets, as in
`PolyZonotope` and from the same counter (`PolyZonotope::fresh_ids`).

```python
from cora.sets import PolyZonotope, Zonotope

Z = Zonotope([0, 0], [[1, 0], [0, 1]], id=PolyZonotope.fresh_ids(2))
Z.exact_plus(-Z.linear_map([[1, 0], [0, 1]]))   # {0}: the same factors
Z + Z                                           # the Minkowski sum: the second set gets new factors
```

Identifiers are optional. A set without them behaves as before: `exact_plus` adds by position. With `k`, and with
checks off, it always does. One set with and one without identifiers is an error unless `k` is given.

## What each operation does with them

**Kept**: the generator of the result stands for the same factor. **Fresh**: it gets a new identifier, so it is tied
to nothing. A set made from a set with identifiers has identifiers; the Minkowski sum of one with and one without
has them too.

| Operation | Identifiers |
| --- | --- |
| `linear_map`, `matmul_right`, `*` by a number, `-Z`, `enlarge` | kept |
| `+` a point, `mink_diff` of a point, `rotate`, `lift`, `project`, `project_high_dim` | kept |
| `reshape`, `stacked`, `transpose`, `mat_zonotope`, copies, `with_tensor_shape` | kept |
| `linear_map` of an interval matrix, `plus` of an interval | kept; the box generators are fresh |
| `plus`, `cart_prod` | first set kept, second fresh; with a point kept |
| `exact_plus` | by identifiers: kept. By position: a pair keeps it if both have the same, the rest is kept |
| `compact` | kept; `"all"` gives merged generators a fresh one |
| `enclose`, `convex_hull`, `linear_combination` | the mean of two generators of one identifier at one position keeps it; all others fresh |
| `stack` | generator `k` keeps the identifier that every member with a generator `k` has, else fresh |
| `split` | `split_first_gen`, `split_longest_gen`: the halved generator fresh, others kept. By coordinate, direction or plane: fresh. A piece that is `Z` itself keeps them |
| `reduce`: `girard`, `combastel`, `cluster`, `methA`, `methB`, `methC`, `constOpt`, `pca`, `adaptive`, `reduce_idx` | the generators that stay keep theirs, those of the box or parallelotope are fresh |
| `reduce`: `scott`, `valero`, `redistribute`, `minVolume` and the other one-by-one methods | unchanged generators keep theirs, widened or rescaled ones are fresh |
| `reduce`: `scale`, `scaleHausdorff`, `sadraddini`, `methE`, `methF` | all fresh; kept if nothing is reduced |
| `reduce`: an own method | its result's; fresh if it has none |
| `reduce_under_approx` | `yang`, `kochdumper`: unchanged generators keep theirs. The other methods: all fresh |
| `box`, `abs`, `matmul`, `quad_map`, `cubic_map`, `tensor_multiplication` | fresh |
| `mink_diff` of a set, `intersect`, `intersect_strip`, `unite`, `enclose_many` | fresh |
| other set classes, `interval`, `polytope` | dropped (`ConZonotope` has none) |
| `PolyZonotope(Z)`, `Z.poly_zonotope()` | kept |
| `Zonotope(pZ)`, `pZ.zonotope()` | a dependent generator that is one factor of exponent 1 keeps it, else fresh; always set |

Keeping an identifier means: for every value of the factors of the operands, the result holds the image with the
generators of the kept identifiers at those values. The factors of the fresh generators are free.

A batch has one list for all members. `print` and `to_json` write the identifiers where a set has them; MATLAB's
`zonotope` has none.
