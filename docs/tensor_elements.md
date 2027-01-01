# Sets of tensors

A set of vectors can remember that its elements are tensors, such as images `(3, H, W)`. In memory it stays a set of vectors (the entries in C order), and every operation computes on these vectors. The operations below know the shape and keep it. Every other operation gives the result of the set of vectors.

```python
import numpy as np
from cora.sets import ConZonotope, Interval, PolyZonotope, Zonotope
```

## An image with brightness and tint

`elem_shape` names the shape of an element: the center has it, and each generator has it. Brightness is one generator for the whole image, a tint one generator per channel. The sum broadcasts the shapes as NumPy does, and a generator stays one generator.

```python
shape = (3, 8, 8)
image = np.random.default_rng(0).uniform(size=shape)
bright = Zonotope(image, 0.05 * np.ones((1, *shape)), elem_shape=shape)

G = np.zeros((3, 3, 1, 1))
G[[0, 1, 2], [0, 1, 2]] = 0.02                  # one generator per channel
tint = Zonotope(np.zeros((3, 1, 1)), G, elem_shape=(3, 1, 1))

X = bright + tint
assert X.elem_shape == list(shape) and X.generators.shape == (4, *shape)
assert X.rand_point(5).shape == (5, *shape)     # points have the shape, too
darker = X + np.full((3, 1, 1), -0.1)           # one number per channel
```

`Interval(inf, sup, elem_shape=...)` and `ConZonotope(c, G, A, b, elem_shape=...)` work the same way, and so does `PolyZonotope(c, G, GI, E, id, elem_shape=...)` with the center `(elem...)` and the generators `(h, elem...)`.

## Polynomial zonotopes

A `PolyZonotope` keeps the shape in the same operations, and in `get_subset`, `subs`, `restructure` and `compact`. It has no storage of matrix sets: two axes are an ordinary shape here, unlike for `Zonotope` and `Interval`. An operation that does not know the shape computes on the vectors. Conversions from and to a shaped `Zonotope` or `Interval` keep the shape, and one of two axes becomes a matrix set.

```python
features = PolyZonotope(Interval(np.zeros((3, 2)), np.ones((3, 2)), elem_shape=(3, 2)))
assert features.elem_shape == [3, 2] and features.G.shape == (6, 3, 2)
assert features.sum(axis=1).elem_shape == [3]   # sum over an axis of the elements
```

### Products of two sets

`P @ X` and `P * X` of two sets treat them as independent, as `+` does: the factors of the second set are new ones, also in `P @ P`. `P.exact_matmul(X)` and `P.exact_times(X)` keep the dependencies, as `exact_plus` does: an identifier is the same factor in both sets. `@` is NumPy's `matmul` of the elements (a set of vectors has the shape `(n,)`), `*` works entry by entry, and both broadcast. A `Zonotope` or an `Interval` on one side is converted. The independent generators enclose the products of two independent factors by new ones; `matrix_map` is the same product for matrices stored column by column.

```python
S = PolyZonotope(np.ones((2, 2)), np.ones((1, 2, 2)), None, [[1]], elem_shape=(2, 2))
together = S.exact_times(-1.0 * S)   # x * (-x) with one x
apart = S * (-1.0 * S)               # x * (-y)
assert np.all(together.interval().sup - together.interval().inf <= apart.interval().sup - apart.interval().inf)
```

## A graph network with an uncertain graph

Three nodes with two features, node 1 uncertain, a complete graph with self loops, and the edge 1-3 uncertain. The adjacency matrix is a set of one factor, +1 with the edge and -1 without it. The message passing `P = D^(-1/2) A D^(-1/2)` is a set, too, and the layers are `P X W`, all over the same factors.

```python
from cora.nn import InvSqrtRoot, NeuralNetwork, ReLU

A = np.ones((3, 3))
A[0, 2] = A[2, 0] = 0.5
g = np.zeros((1, 3, 3))
g[0, 0, 2] = g[0, 2, 0] = 0.5
A = PolyZonotope(A, g, None, [[1]], elem_shape=(3, 3))
edge = A.id[0]

low, high = np.ones((3, 2)), np.ones((3, 2))
low[0], high[0] = 0.9, 1.1
nodes = PolyZonotope(Interval(low, high, elem_shape=(3, 2)))
W1, W2 = np.array([[0.5, 0.2], [-0.3, 0.8]]), np.array([[1.0, -0.6], [0.4, 0.7]])

d = A.sum(axis=1)                                          # the degrees
options = {"poly_method": "regression", "add_approx_error_to_gi": False}
s = NeuralNetwork([InvSqrtRoot(d.dim)]).evaluate(d, **options)  # 1 / sqrt(d)
P = s.with_elem_shape((3, 1)).exact_times(A).exact_times(s.with_elem_shape((1, 3)))
H = NeuralNetwork([ReLU(6)]).evaluate(P.exact_matmul(nodes) @ W1)
Y = P.exact_matmul(H) @ W2
assert Y.elem_shape == [3, 2]

with_edge, without = Y.get_subset([edge], [1.0]), Y.get_subset([edge], [-1.0])
assert np.all(with_edge.interval().sup <= Y.interval().sup + 1e-9)
assert np.all(without.interval().inf >= Y.interval().inf - 1e-9)
```

`add_approx_error_to_gi=False` puts the errors of the inverse square root on new factors, which the products keep: the error of one degree is the same number wherever it appears. With independent generators, the default, the set is a little wider here and holds about a thousand generators instead of 168. The inverse square root is enclosed by a line (there is no polynomial of order 2), and `poly_method="regression"` gives a much tighter one than the default on this range. With these two options `Y` is the set of MATLAB CORA's `nnGCNLayer` with `invsqrt_order = 1`.

`Y.get_subset([edge], [1.0])` encloses the network on the complete graph, `[-1.0]` on the graph without the edge. `P.matmul(nodes)` instead of `exact_matmul` would take the graph of each layer on its own and give a wider set. `reduce` keeps the shape and may remove factors.

## Valid pixels

A pixel lies in `[0, 1]`. A constrained zonotope holds exactly the images of `X` that are valid.

```python
box = Interval(np.zeros(shape), np.ones(shape), elem_shape=shape)
valid = ConZonotope(X).intersect(box)
assert valid.elem_shape == list(shape)
assert np.all(valid.interval().sup <= 1 + 1e-6)
```

## A convolution network

A network that starts with a convolution takes points and sets in its input shape. A convolution runs on the center and on the generators as a batch of images; its matrix is never built.

```python
from cora.nn import Conv2d, Linear, NeuralNetwork, ReLU

rng = np.random.default_rng(1)
conv = Conv2d(rng.normal(size=(4, 3, 3, 3)) / 9, np.zeros(4 * 8 * 8), [3, 8, 8], pads=[1, 1, 1, 1])
nn = NeuralNetwork([conv, ReLU(), Linear(rng.normal(size=(2, 256)) / 16, np.zeros(2))])
assert nn.input_shape == list(shape)

Y = nn.evaluate(X)
assert np.all(Y.contains(nn.evaluate(X.rand_point(20)), tol=1e-6))
```

The verifier (`NeuralNetwork.verify`) does not use the shape.

## Matrix products

`M @ S` and `S @ M` are NumPy's `matmul` of the elements, on their last two or last axis. Elements `(c, h, w)`:

| Expression | Shape of `M` | Result | Meaning |
| --- | --- | --- | --- |
| `M @ S` | `(k, h)` | `(c, k, w)` | every channel alike |
| `M @ S` | `(c, k, h)` | `(c, k, w)` | each channel by its own matrix |
| `S @ M` | `(w, k)` | `(c, h, k)` | on the last axis |
| `M @ S.with_elem_shape([n])` | `(k, n)` | `(k)` | a map of all `n = c h w` entries |

```python
M = rng.normal(size=(5, 8))
assert (M @ X).elem_shape == [3, 5, 8]
assert (X @ M.T).elem_shape == [3, 8, 5]
n = X.dim
assert (rng.normal(size=(4, n)) @ X.with_elem_shape([n])).elem_shape == [4]
```

A one-axis `v` loses its axis, as in NumPy: `X @ v` of elements `(c, h, w)` with `v` of `(w,)` has the elements `(c, h)`, and `v @ X` with `v` of `(h,)` has `(c, w)`.

```python
assert (X @ rng.normal(size=8)).elem_shape == [3, 8]
assert (rng.normal(size=8) @ X).elem_shape == [3, 8]
```

## What keeps the shape

Scaling, `times` with one factor per entry or per channel, shifts, the Minkowski sum, the reductions, `interval`, `ConZonotope.intersect`, the conversions between intervals, zonotopes, constrained and polynomial zonotopes, and `NeuralNetwork.evaluate` of a polynomial zonotope: a convolution network, or activations alone (`NeuralNetwork([ReLU(n)])`), which keep the shape and the identifiers of the set. The sum of two intervals of different shapes is the interval around the sum: an interval cannot tie the entries of a channel.

## Limits

- Noise on every pixel on its own takes one generator per entry. The generators of `n` entries then hold `n * n` numbers: 75 MB for `(3, 32, 32)`, 180 GB for `(3, 224, 224)`. Use few generators that move many entries where the property allows it.
- A shape of two axes gives `Zonotope` and `Interval` a [matrix set](architecture.md), whether it comes from `elem_shape=(r, c)`, `with_elem_shape((r, c))` or a product. Its operations are those of matrix sets: `project` and `split` count its entries column by column, many operations of vectors refuse it, and its sum does not broadcast (use `(1, r, c)` for that). `with_elem_shape([r * c])` gives the set of vectors.
- `LinearSys`, `LinearSysDT` and a network with a vector input take a set of tensors or matrices as the set of its vectors.
- `vertices`, `support_vector` and other operations that do not know the shape return vectors.
- The shape is in memory only; `print_code` and `to_json` write the set of vectors.
