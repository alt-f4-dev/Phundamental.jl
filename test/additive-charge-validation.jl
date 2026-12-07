using Test
using LinearAlgebra
using Phundamental
using Phundamental.Algebra: commutator, canonicalize

@testset "Heterogeneous additive charge sectors" begin
    space = CompositeStateSpace(FermionFockSpace(2), RotorHilbertSpace(1))
    algebra = CompositeAlgebra(FermionAlgebra(2), RotorAlgebra(1))
    descriptor = CompositeBasis(FermionOccupationBasis([1, 2]), RotorNumberBasis([1]))
    charge = AdditiveCharge(:electron_number, ChargeTerm(1, 1), ChargeTerm(1, 2), ChargeTerm(2, 1, 2))
    constraint = AdditiveChargeConstraint(charge, 0)
    truncation = factortruncation(2, NumericalTruncation(2))
    full = Representation(:fermion_rotor, space, algebra, descriptor; truncation=truncation)
    sector = Representation(:fermion_rotor_charge, space, algebra, descriptor; constraints=(constraint,), truncation=truncation)
    Q = charge_operator(algebra, charge)
    Nf = atfactor(1, nf(1)) + atfactor(1, nf(2))
    Nr = atfactor(2, nr(1))
    U = atfactor(2, phase_shift(1))
    pair = atfactor(1, c(2)) * atfactor(1, c(1))
    transfer = U * pair
    g, ef, ec = 0.7, 0.3, 1.1
    H = ef * Nf + ec * Nr * Nr + g * (transfer + transfer')

    @test charge_changes(algebra, charge, transfer) == [0]
    @test charge_changes(algebra, charge, transfer') == [0]
    @test charge_changes(algebra, charge, U) == [2]
    @test charge_changes(algebra, charge, pair) == [-2]
    @test charge_changes(algebra, charge, U + U') == [-2, 2]
    @test charge_changes(algebra, charge, 0 * U) == []
    @test charge_conserved(algebra, charge, H)
    @test !charge_conserved(algebra, charge, U + U')
    @test charge_conserved(algebra, charge, phase_shift(1) * c(2) * c(1))
    @test length(charge_constraints(sector)) == 1
    @test isconstrained(sector)
    @test representationdimension(sector) === nothing

    basis = computational_basis(sector)
    fullbasis = computational_basis(full)
    @test length(fullbasis) == 20
    @test length(basis) == 2
    @test all(i -> charge_value(charge, basis, i) == 0, 1:length(basis))
    @test matrix(Q, basis) == zeros(2, 2)
    @test matrix(commutator(Q, H), fullbasis) ≈ zeros(20, 20)
    @test norm(matrix(commutator(Nf, H), fullbasis)) > 0
    @test norm(matrix(commutator(Nr, H), fullbasis)) > 0

    result = realize(H, basis; check_physical_closure=true)
    @test result.diagnostics[:physical_leakage] == 0
    @test result.diagnostics[:truncation_leakage] == 0
    indices = [fullbasis.index[s] for s in basis.states]
    @test Matrix(result.matrix) ≈ Matrix(matrix(H, fullbasis)[indices, indices])
    @test ishermitian(result.matrix)
    model = ManyBodyModel(sector, H)
    @test numerical_capabilities(model).numerically_realizable
    spectrum = solve(ExactDiagonalization(), model)
    gap = 2ef + ec
    @test spectrum.energies ≈ [(gap - sqrt(gap^2 + 4g^2))/2, (gap + sqrt(gap^2 + 4g^2))/2]
    @test groundenergy(solve(LanczosSolver(nev=1), model)) ≈ spectrum.energies[1]

    # A cutoff may hide a nonconserving operator, so the ambient grading must still reject it.
    boundary = Representation(:boundary, space, algebra, descriptor; constraints=(AdditiveChargeConstraint(charge, 2),), truncation=factortruncation(2, NumericalTruncation(0)))
    boundary_basis = computational_basis(boundary)
    @test length(boundary_basis) == 1
    leakage = realize(transfer + transfer', boundary_basis; check_physical_closure=true)
    @test leakage.diagnostics[:physical_leakage] == 0
    @test leakage.diagnostics[:truncation_leakage] == 1
    forbidden = realize(U, boundary_basis)
    @test iszero(norm(forbidden.matrix))
    @test forbidden.diagnostics[:physical_leakage] == 1
    @test forbidden.diagnostics[:truncation_leakage] == 0
    @test_throws ArgumentError realize(U, boundary_basis; check_physical_closure=true)
    bad = ManyBodyModel(boundary, U + U')
    @test !numerical_capabilities(bad).numerically_realizable
    @test_throws ArgumentError solve(ExactDiagonalization(), bad)
    @test_throws ArgumentError solve(LanczosSolver(nev=1), bad)
    @test_throws ArgumentError hamiltonian_matrix(bad)
    @test !numerical_capabilities(ManyBodyModel(boundary, zeros(1, 1))).numerically_realizable
    @test_throws ArgumentError computational_basis(model, FermionSector(nparticles=0))

    # Independent joint charge constraints and exact finite sectors without numerical truncation.
    spin_difference = AdditiveCharge(:spin_difference, ChargeTerm(1, 1), ChargeTerm(1, 2, -1))
    odd_sector = Representation(:odd, space, algebra, descriptor; constraints=(AdditiveChargeConstraint(charge, 1), AdditiveChargeConstraint(spin_difference, 1)), truncation=truncation)
    @test length(computational_basis(odd_sector)) == 1
    @test numerical_capabilities(ManyBodyModel(odd_sector, H)).numerically_realizable
    ffspace = CompositeStateSpace(FermionFockSpace(1), FermionFockSpace(1))
    ffalgebra = CompositeAlgebra(FermionAlgebra(1), FermionAlgebra(1))
    ffbasis = CompositeBasis(FermionOccupationBasis([1]), FermionOccupationBasis([1]))
    ffcharge = AdditiveCharge(:total, ChargeTerm(1, 1), ChargeTerm(2, 1))
    ffrep = Representation(:finite, ffspace, ffalgebra, ffbasis; constraints=(AdditiveChargeConstraint(ffcharge, 1),))
    hop = atfactor(1, c(1))' * atfactor(2, c(1))
    @test ambientdimension(ffrep) == 4
    @test representationdimension(ffrep) === nothing
    @test length(computational_basis(ffrep)) == 2
    @test charge_conserved(ffalgebra, ffcharge, hop + hop')
    @test eigvals(Hermitian(Matrix(matrix(hop + hop', ffrep)))) ≈ [-1, 1]
    @test_throws ArgumentError charge_changes(ffalgebra, ffcharge, c(1))

    # The exact charge descriptor is not a numerical cutoff or a factor-local constraint.
    @test_throws ArgumentError ChargeTerm(0, 1)
    @test_throws ArgumentError ChargeTerm(1, 1, 0)
    @test_throws ArgumentError AdditiveCharge(:duplicate, ChargeTerm(1, 1), ChargeTerm(1, 1, 2))
    invalid = AdditiveCharge(:invalid, ChargeTerm(3, 1))
    @test_throws ArgumentError charge_operator(algebra, invalid)
    invalid_rep = Representation(:invalid, space, algebra, descriptor; constraints=(AdditiveChargeConstraint(invalid, 0),), truncation=truncation)
    invalid_capabilities = numerical_capabilities(invalid_rep)
    @test !invalid_capabilities.numerically_realizable
    @test !invalid_capabilities.basis_constructible
    @test invalid_capabilities.unresolved_constraints
    @test any(reason -> occursin("charge factor 3 is absent", reason), invalid_capabilities.reasons)
    @test !numerical_capabilities(ManyBodyModel(invalid_rep, H)).numerically_realizable
    @test_throws ArgumentError computational_basis(invalid_rep)
    @test_throws ArgumentError solve(ExactDiagonalization(), ManyBodyModel(invalid_rep, H))
    @test_throws ArgumentError computational_basis(Representation(:wrapped, space, algebra, descriptor; constraints=(factorconstraint(1, constraint),), truncation=truncation))
    @test_throws ArgumentError computational_basis(Representation(:empty, space, algebra, descriptor; constraints=(AdditiveChargeConstraint(charge, 99),), truncation=truncation))

    physical = PhysicalSubspace(space; constraints=(constraint,))
    physical_rep = Representation(:physical, space, algebra, descriptor; physical_subspace=physical, truncation=truncation)
    @test length(computational_basis(physical_rep)) == 2
    @test length(charge_constraints(physical_rep)) == 1
    @test length(charge_constraints(with_truncation(sector, factortruncation(2, NumericalTruncation(3))))) == 1
end
