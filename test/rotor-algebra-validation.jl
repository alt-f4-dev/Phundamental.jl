using Test
using LinearAlgebra
using Phundamental
using Phundamental.Algebra: commutator, canonicalize

@testset "Compact U(1) rotor algebra" begin
    algebra = RotorAlgebra(2)
    rep = rotor_representation(2; cutoff=2)
    Irep = Matrix{ComplexF64}(I, 25, 25)
    n = nr(1)
    U = phase_shift(1)
    @test ambientdimension(rep) === nothing
    @test length(computational_basis(rep)) == 25
    @test numerical_capabilities(rep; operator=U).numerically_realizable
    @test numerical_capabilities(rotor_representation(2)).requires_truncation
    @test_throws ArgumentError computational_basis(rotor_representation(2))
    @test_throws ArgumentError PhaseShiftOperator(1, 0)

    for k in (-3, -1, 1, 2)
        Uk = phase_shift(1, k)
        @test matrix(commutator(algebra, n, Uk), rep) == k * matrix(Uk, rep)
        @test matrix(commutator(algebra, nr(2), Uk), rep) == zeros(25, 25)
        @test matrix(canonicalize(algebra, Uk' * Uk), rep) == Irep
    end

    @test canonicalize(algebra, U' * U) isa IdentityOperator
    @test canonicalize(algebra, U * U) isa PhaseShiftOperator
    @test matrix(U' * U, rep) == Irep
    @test matrix(U * U', rep) == Irep
    Um = matrix(U, rep)
    @test Um' * Um != Irep
    @test matrix(n * U - U * n, rep) == Um
    @test realize(U, rep).diagnostics[:truncation_leakage] == 1
    @test realize(U, rep).diagnostics[:physical_leakage] == 0
    @test matrix(phase_cos(1) * phase_cos(1) + phase_sin(1) * phase_sin(1), rep) ≈ Irep
    @test body_order(algebra, U * phase_shift(2, -1)) == 2
    @test support_size(U * phase_shift(2, -1)) == 2
    candidates = Phundamental.Crystallography.enumerate_operator_candidates(algebra; max_body_order=2, max_operator_degree=2)
    @test any(op -> op isa PhaseShiftOperator && op.mode == 1 && op.power == 2, candidates)
    @test any(op -> op isa OperatorProduct && body_order(algebra, op) == 1 && all(f -> f isa RotorNumberOperator, op.factors), candidates)

    sector = rotor_representation(2; cutoff=3, total_number=0)
    @test length(computational_basis(sector)) == 7
    H = nr(1) * nr(1) + nr(2) * nr(2) + josephson_link(1, 2, 0.7; link_phase=0.31)
    realized = realize(H, sector; check_physical_closure=true)
    @test ishermitian(realized.matrix)
    solution = solve(ExactDiagonalization(), ManyBodyModel(sector, H))
    @test groundenergy(solution) ≈ minimum(eigvals(Hermitian(Matrix(realized.matrix))))
    @test realized.diagnostics[:physical_leakage] == 0
    @test realized.diagnostics[:truncation_leakage] > 0
    @test_throws ArgumentError realize(U, sector; check_physical_closure=true)
    @test matrix(commutator(algebra, nr(1) + nr(2), H), sector) ≈ zeros(7, 7)

    single = rotor_representation(1; cutoff=2)
    @test diag(matrix(nr(1), single)) == collect(-2:2)
    @test matrix(commutator(RotorAlgebra(1), nr(1), phase_shift(1); hbar=2), single) == matrix(phase_shift(1), single)
    @test realize(phase_shift(1, -1), single).diagnostics[:truncation_leakage] == 1
    @test eigvals(Hermitian(Matrix(matrix(nr(1) * nr(1), single)))) ≈ [0, 1, 1, 4, 4]
    composite = Representation(:rotor_spin, CompositeStateSpace(RotorHilbertSpace(1), SpinHilbertSpace([1//2])),
        CompositeAlgebra(RotorAlgebra(1), SpinAlgebra(1)), CompositeBasis(RotorNumberBasis([1]), SpinProductBasis([1]));
        truncation=factortruncation(1, NumericalTruncation(2)))
    @test length(computational_basis(composite)) == 10
    @test matrix(commutator(composite.algebra, nr(1), Sz(1)), composite) == zeros(10, 10)
    @test matrix(atfactor(1, U)' * atfactor(1, U), composite) == Matrix{ComplexF64}(I, 10, 10)
    @test matrix(canonicalize(composite.algebra, atfactor(1, U)' * atfactor(1, U)), composite) == Matrix{ComplexF64}(I, 10, 10)

    repeated = Representation(:two_rotors, CompositeStateSpace(RotorHilbertSpace(1), RotorHilbertSpace(1)),
        CompositeAlgebra(RotorAlgebra(1), RotorAlgebra(1)), CompositeBasis(RotorNumberBasis([1]), RotorNumberBasis([1]));
        truncation=(factortruncation(1, NumericalTruncation(1)), factortruncation(2, NumericalTruncation(2))))
    @test length(computational_basis(repeated)) == 15
    @test matrix(commutator(repeated.algebra, atfactor(1, n), atfactor(2, U)), repeated) == zeros(15, 15)
    @test matrix(canonicalize(repeated.algebra, atfactor(2, U)' * atfactor(2, U)), repeated) == Matrix{ComplexF64}(I, 15, 15)
end
