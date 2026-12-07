# Compact U(1) rotor algebra

A compact superconducting phase is a coordinate on S¹. The exact ambient Hilbert space for each rotor is L²(S¹), with the integer number basis indexed by m ∈ ℤ. In the Cooper-pair convention n|m⟩ = m|m⟩ and Uᵏ|m⟩ = |m+k⟩. The generators obey [nᵢ,Uⱼᵏ] = δᵢⱼ k Uⱼᵏ, commuting numbers and shifts on separate sites, UᵏUˡ = Uᵏ⁺ˡ on one site and (Uᵏ)† = U⁻ᵏ. The commutators do not contain ℏ because number is dimensionless. The conjugate angular momentum is ℏn; electron number in an isolated pair-only description is 2n. A globally canonical self-adjoint angle is not assumed.

## Symbolic and numerical API

```julia
using Phundamental
using Phundamental.Algebra: commutator, canonicalize
using LinearAlgebra

rep = rotor_representation(2; cutoff=8, total_number=0)
n₁, n₂ = nr(1), nr(2)
U₁ = phase_shift(1)
commutator(rep.algebra, n₁, U₁)

E_C, E_J, A = 1.0, 3.0, 0.2
H = 4E_C * (n₁ * n₁ + n₂ * n₂) + josephson_link(1, 2, E_J; link_phase=A)
model = ManyBodyModel(rep, H)
result = realize(H, rep; check_physical_closure=true)
solution = solve(ExactDiagonalization(), model)
energies = solution.energies
```

The link is -J cos(φᵢ - φⱼ - Aᵢⱼ) with a real, dimensionless link phase. Under a local phase redefinition φᵢ → φᵢ + χᵢ the link phase must transform as Aᵢⱼ → Aᵢⱼ + χᵢ - χⱼ. The helper constructs the Hermitian combination; it does not introduce a dynamical electromagnetic field or impose Gauss's law. The general charging term is assembled from number products and scalar offset charges. Number conservation is exact for closed Josephson links.

`RotorAlgebra`, `RotorHilbertSpace`, `RotorNumberBasis`, `RotorNumberOperator`, `PhaseShiftOperator`, `nr`, `phase_shift`, `phase_cos`, `phase_sin`, `rotor_total_number`, `rotor_representation` and `josephson_link` provide the foundational API. Integer shift powers support arbitrary harmonics without introducing a discontinuous angle operator. `phase_shift(i, 0)` is the identity.

## Physical sectors and numerical truncation

The exact rotor has an unbounded bilateral number spectrum, not a bosonic occupation spectrum. A finite cutoff K retains -K through +K. Cutoffs can differ by mode; a separate exact total-number constraint can select a sector. The generic realization applies complete products in the ambient space before projecting: P U† U P = P, while (P U† P)(P U P) has a boundary defect. The cutoff is never wrapped cyclically. Increase the cutoff until energies and observables converge; operator-norm boundary leakage for an individual shift need not vanish with increasing cutoff.

For composite representations use `factortruncation` and `factorconstraint` for factor-local cutoffs and number constraints and `atfactor` for repeated algebra families. Rotors commute with independent fermion, boson and spin factors. Coupling a rotor to microscopic fermions requires declaring the physical charge and avoiding double counting; see [Heterogeneous Additive Charges](additive-charges.md) for the exact joint charge constraint and pair-conversion example.

## Validation scope

The regression suite checks exact shift inversion and fusion, commutator signs, mixed supports, finite-boundary defects, exact number-sector closure, Hermiticity, analytic charging energies, composite factor routing and truncation/physical leakage. The generic finite-basis path is exponential in the number of rotors; the initial implementation does not add an optimized packed rotor backend, automatic dynamical gauge-action generation, microscopic pairing, or a self-consistent Nambu solver. Standard crystallographic transformations are supported for a scalar rotor per site with trivial internal point-group representation. Time reversal is antiunitary: number and the pair-raising operator are even, while complex scalar coefficients are conjugated. Other order-parameter representations require a custom symmetry action. The bounded operator enumerator starts with n, U and U† and accepts an explicit max_operator_degree to control both higher powers and harmonics; global charge conservation must be imposed through a physical admissibility condition when generating a Hamiltonian family.
