# Rotor design decisions

- The primitive is a bilateral integer phase shift, not a global canonical angle. The existing coordinate–momentum algebra is unchanged.
- The rotor number is dimensionless and its spectrum is ℤ; electron number in the pair-only model is 2n.
- Finite cutoffs are numerical, symmetric and noncyclic. Exact total rotor number is a physical constraint.
- Use the existing ambient-product realization and factor-qualified tensor-product infrastructure rather than a second independent solver.
- The first implementation provides a Josephson link constructor with externally supplied dimensionless link phase and bounded scalar-rotor crystallographic generation. A dynamical electromagnetic gauge field, nontrivial internal order-parameter symmetry and microscopic charge-sector matching are separate extensions.
- Validation is provided as a regression test suite; execution must be confirmed by Julia/CI.
