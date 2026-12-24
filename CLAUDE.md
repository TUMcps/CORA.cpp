# Working on CORA.cpp

`AGENTS.md` is for assistants that use the library; this file is for those that change it. The rules are in
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md); easiest to miss:

- CORALean first: compute what its definition says, never a formula of CORA that it refutes.
- One name, one algorithm, on every backend; no silent replacement.
- Certified = a theorem in CORALean and a bit-exact test of the public call.
- No tolerance in a claim such as "verified" or "contained".
- Every ported function has both kinds of tests: without the oracle, and bit for bit against it.
- `Tensor` operations and set classes, not loops over `std::vector<double>`.
- Benchmark settings may change where that helps: simple rules, verdicts and times before and after; a lost verdict or a
  much slower run is the maintainers' decision.
- No compatibility code before the first release.
- Generated files (`docs/coverage/`, `docs/paper/generated/`, `AGENTS.md`, the stubs) come from their scripts.

Before a push: `scripts/with_env.sh python scripts/check_local.py`.
