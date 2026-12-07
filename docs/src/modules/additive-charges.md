# Heterogeneous Additive Charges

A conserved occupation charge in a composite representation is a weighted sum of explicitly addressed local number operators. The integer coefficients are dimensionless in a chosen charge unit; for a superconducting system with distinct microscopic electron and collective pair degrees of freedom, the electron-number charge is $N=N_f+2N_r$ and physical electric charge is $-eN$. The interpretation requires a physical model that avoids double counting the same microscopic electrons.

```julia
using Phundamental
using Phundamental.Algebra: commutator

space = CompositeStateSpace(FermionFockSpace(2), RotorHilbertSpace(1))
algebra = CompositeAlgebra(FermionAlgebra(2), RotorAlgebra(1))
basis = CompositeBasis(FermionOccupationBasis([1, 2]), RotorNumberBasis([1]))
N = AdditiveCharge(:electron_number, ChargeTerm(1, 1), ChargeTerm(1, 2), ChargeTerm(2, 1, 2))
sector = AdditiveChargeConstraint(N, 0)
rep = Representation(:fermion_rotor, space, algebra, basis;
    constraints=(sector,), truncation=factortruncation(2, NumericalTruncation(4)))

Nf = atfactor(1, nf(1)) + atfactor(1, nf(2))
Nr = atfactor(2, nr(1))
T = atfactor(2, phase_shift(1)) * atfactor(1, c(2)) * atfactor(1, c(1))
H = 0.3 * Nf + 1.1 * Nr * Nr + 0.7 * (T + T')
@assert charge_conserved(algebra, N, H)
@assert charge_changes(algebra, N, T) == [0]
model = ManyBodyModel(rep, H)
solution = solve(ExactDiagonalization(), model)
```

## Mathematical and numerical contracts

A creation operator carries its mode's weight, an annihilation operator carries the negative weight, and a rotor shift of integer power k carries k times its weight. For a homogeneous monomial O of grade d, the ambient relation is [Q,O] = d O. Grades add under products and take their union under sums. The pair conversion term therefore carries 2 - 1 - 1 = 0, even though neither Nf nor Nr is separately conserved. The public charge_operator function constructs the corresponding symbolic observable.

The charge_changes and charge_conserved functions are conservative structural certificates, independent of the finite numerical cutoff. Nonzero-grade terms that cancel by exact algebraic identities must be simplified separately. Unsupported operators fail explicitly; no conservation is inferred from a projected matrix. Generic model solver capabilities reject a Hamiltonian with an unproven declared charge. Low-level realize remains available for intentionally projected observables and reports their physical and numerical leakage.

AdditiveChargeConstraint belongs to the exact representation constraints or PhysicalSubspace constraints, not to FactorConstraint or NumericalTruncation. Multiple independently named constraints can be intersected. Factors use explicit one-based labels and may repeat families; supported charge-bearing factors are fermionic, bosonic and compact rotor. Integer weights may be signed. The finite computational basis is constructed with local constraints first and suffix-bound pruning of the joint charge, without materializing rejected composite states. charge_value evaluates the exact integer charge on a computational basis state. Factor-local numerical cutoffs remain explicit and are not inferred from global constraints.

The generic exact diagonalization, Lanczos and time-evolution pathways retain the existing representation-level physical constraints. Additional optimized FermionSector projection is explicitly rejected when a joint additive charge is present. The initial implementation does not provide a packed charge-sector backend, symbolic cancellation of arbitrary nonzero-grade terms, dynamical gauge constraints, automatic transformation of charge descriptors, or a microscopic derivation of the fermion–rotor model.
