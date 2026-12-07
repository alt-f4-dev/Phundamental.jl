# Exact integer-weighted occupation charges on explicitly addressed tensor factors.

"""One contribution weight*n_mode to an additive charge. The factor identifies the underlying occupation algebra."""
struct ChargeTerm
    factor::Int
    mode::Int
    weight::Int

    function ChargeTerm(factor::Integer, mode::Integer, weight::Integer=1)
        factor > 0 && mode > 0 || throw(ArgumentError("charge factor and mode must be positive"))
        !iszero(weight) || throw(ArgumentError("charge weight must be nonzero"))
        return new(Int(factor), Int(mode), Int(weight))
    end
end

"""Named dimensionless integer charge with distinct factor/mode addresses."""
struct AdditiveCharge{T<:Tuple}
    name::Symbol
    terms::T

    function AdditiveCharge(name::Symbol, terms::ChargeTerm...)
        isempty(terms) && throw(ArgumentError("an additive charge requires at least one term"))
        addresses = [(t.factor, t.mode) for t in terms]
        allunique(addresses) || throw(ArgumentError("duplicate charge address; combine weights explicitly"))
        ordered = Tuple(sort(collect(terms); by=t -> (t.factor, t.mode)))
        return new{typeof(ordered)}(name, ordered)
    end
end

"""Exact physical constraint fixing an additive charge to an integer eigenvalue."""
struct AdditiveChargeConstraint{C<:AdditiveCharge}
    charge::C
    total::Int

    function AdditiveChargeConstraint(charge::C, total::Integer) where {C<:AdditiveCharge}
        return new{C}(charge, Int(total))
    end
end

function _charge_factor(algebra::CompositeAlgebra, term::ChargeTerm)
    1 <= term.factor <= length(algebra.factors) || throw(ArgumentError("charge factor $(term.factor) is absent"))
    factor = algebra.factors[term.factor]
    factor isa Union{FermionAlgebra,BosonAlgebra,RotorAlgebra} || throw(ArgumentError("charge terms require fermion, boson or rotor number generators"))
    1 <= term.mode <= factor.nmodes || throw(ArgumentError("charge mode $(term.mode) is absent in factor $(term.factor)"))
    return factor
end

function _validate_charge(algebra::AbstractOperatorAlgebra, charge::AdditiveCharge)
    algebra isa CompositeAlgebra && length(algebra.factors) >= 2 || throw(ArgumentError("additive charge constraints require at least two tensor factors in a CompositeAlgebra"))
    for term in charge.terms
        _charge_factor(algebra, term)
    end
    return nothing
end

"""
    charge_constraints(rep)

Return the exact cross-factor charge constraints carried by a representation, including its PhysicalSubspace. Names identify independent declarations and must be unique.
"""
function charge_constraints(rep::Representation)
    raw = isnothing(rep.physical_subspace) ? rep.constraints : (rep.constraints..., rep.physical_subspace.constraints...)
    constraints = AdditiveChargeConstraint[]
    for constraint in raw
        if constraint isa FactorConstraint && constraint.constraint isa AdditiveChargeConstraint
            throw(ArgumentError("additive charges are representation-level constraints, not factor-local constraints"))
        end
        constraint isa AdditiveChargeConstraint || continue
        any(c -> isequal(c, constraint), constraints) && continue
        _validate_charge(rep.algebra, constraint.charge)
        any(c -> c.charge.name === constraint.charge.name, constraints) && throw(ArgumentError("duplicate additive charge name $(constraint.charge.name)"))
        push!(constraints, constraint)
    end
    return Tuple(constraints)
end

"""
    charge_operator(algebra, charge)

Construct the symbolic number-weighted charge. Physical electric charge is obtained by multiplying by the chosen charge unit, e.g. -e.
"""
function charge_operator(algebra::AbstractOperatorAlgebra, charge::AdditiveCharge)
    _validate_charge(algebra, charge)
    terms = AbstractOperatorExpr[]
    for term in charge.terms
        factor = _charge_factor(algebra, term)
        number = factor isa FermionAlgebra ? nf(term.mode) : factor isa BosonAlgebra ? nb(term.mode) : nr(term.mode)
        push!(terms, term.weight * atfactor(term.factor, number))
    end
    return length(terms) == 1 ? only(terms) : OperatorSum(terms)
end

function _charge_weight(charge::AdditiveCharge, factor::Int, mode::Int)
    for term in charge.terms
        term.factor == factor && term.mode == mode && return BigInt(term.weight)
    end
    return BigInt(0)
end

function _charge_primitive_change(algebra::CompositeAlgebra, charge::AdditiveCharge, op::AbstractPrimitiveOperator)
    op isa IdentityOperator && return BigInt(0)
    index = _composite_factor_index(algebra, op)
    1 <= index <= length(algebra.factors) || throw(ArgumentError("operator refers to an absent tensor factor"))
    inner = _unwrap_factor(op)
    _operator_compatible(algebra.factors[index], inner) || throw(ArgumentError("operator is incompatible with its charge factor"))
    if inner isa Union{FermionCreate,BosonCreate}
        return _charge_weight(charge, index, inner.mode)
    elseif inner isa Union{FermionAnnihilate,BosonAnnihilate}
        return -_charge_weight(charge, index, inner.mode)
    elseif inner isa PhaseShiftOperator
        return inner.power * _charge_weight(charge, index, inner.mode)
    elseif inner isa Union{IdentityOperator,NumberOperator,RotorNumberOperator,SpinX,SpinY,SpinZ,SpinPlus,SpinMinus,MajoranaOperator,PositionOperator,MomentumOperator}
        return BigInt(0)
    end
    throw(ArgumentError("no additive-charge grading is defined for $(typeof(inner))"))
end

_charge_grades(algebra, charge, op::AbstractPrimitiveOperator) = Set([_charge_primitive_change(algebra, charge, op)])

function _charge_grades(algebra, charge, op::ScaledOperator)
    return iszero(op.coefficient) ? Set{BigInt}() : _charge_grades(algebra, charge, op.operator)
end

function _charge_grades(algebra, charge, op::OperatorSum)
    grades = Set{BigInt}()
    for term in op.terms
        union!(grades, _charge_grades(algebra, charge, term))
    end
    return grades
end

function _charge_grades(algebra, charge, op::OperatorProduct)
    grades = Set([BigInt(0)])
    for factor in op.factors
        local_grades = _charge_grades(algebra, charge, factor)
        grades = Set{BigInt}(a + b for a in grades for b in local_grades)
    end
    return grades
end

"""
    charge_changes(algebra, charge, expression)

Return sorted possible integer charge transfers by grading the symbolic expression in the ambient algebra. Products add grades and sums take their union; zero scalar terms contribute no grades. This is a conservative structural analysis: algebraically cancelling nonzero-grade terms must be simplified separately. No numerical projection is involved.
"""
function charge_changes(algebra::AbstractOperatorAlgebra, charge::AdditiveCharge, expression::AbstractOperatorExpr)
    _validate_charge(algebra, charge)
    return sort!(collect(_charge_grades(algebra, charge, expression)))
end

"""Certify charge conservation when every structurally possible charge transfer is zero."""
charge_conserved(algebra::AbstractOperatorAlgebra, charge::AdditiveCharge, expression::AbstractOperatorExpr) = all(iszero, charge_changes(algebra, charge, expression))
