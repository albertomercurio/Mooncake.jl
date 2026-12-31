module MooncakeGPUArraysExt

using GPUArrays: AbstractGPUArray
using LinearAlgebra, Random, Mooncake
using Base: IEEEFloat
import Mooncake:
    MinimalCtx, @is_primitive, @foldable, CoDual, Dual, NoRData, NoTangent, MaybeCache, IncCache,
    primal, tangent, arrayify, zero_fcodual, frule!!, rrule!!, tangent_type,
    zero_tangent_internal, randn_tangent_internal, increment_internal!!, set_to_zero_internal!!,
    tangent_to_primal_internal!!, primal_to_tangent_internal!!, _dot_internal, _scale_internal,
    _add_to_primal_internal, TestUtils
import Mooncake.TestUtils: populate_address_map_internal, AddressMap

const GPUDiffArray = AbstractGPUArray{<:Union{IEEEFloat,Complex{<:IEEEFloat}}}

# A GPU array is its own tangent.
@foldable tangent_type(::Type{P}) where {P<:GPUDiffArray} = P
@foldable tangent_type(::Type{P}, ::Type{NoRData}) where {P<:GPUDiffArray} = P
tangent_type(::Type{<:AbstractGPUArray{<:Integer}}) = NoTangent
tangent_type(::Type{<:AbstractGPUArray{<:Integer}}, ::Type{NoRData}) = NoTangent
tangent(p::GPUDiffArray, ::NoRData) = p
arrayify(x::A, dx::A) where {A<:GPUDiffArray} = (x, dx)

function zero_tangent_internal(x::GPUDiffArray, dict::MaybeCache)
    return get!(() -> zero(x), dict, x)::typeof(x)
end
function randn_tangent_internal(rng::AbstractRNG, x::GPUDiffArray, dict::MaybeCache)
    return get!(() -> copyto!(similar(x), randn(rng, eltype(x), size(x))), dict, x)::typeof(x)
end
function increment_internal!!(c::IncCache, x::A, y::A) where {A<:GPUDiffArray}
    (x === y || haskey(c, x)) && return x
    c[x] = true
    x .+= y
    return x
end
set_to_zero_internal!!(::Mooncake.SetToZeroCache, x::GPUDiffArray) = fill!(x, 0)
function _add_to_primal_internal(c::MaybeCache, x::P, y::P, unsafe::Bool) where {P<:GPUDiffArray}
    return get!(() -> x .+ y, c, (x, y, unsafe))::P
end
function primal_to_tangent_internal!!(t, x::GPUDiffArray, c::MaybeCache)
    haskey(c, x) && return c[x]::typeof(t)
    return c[x] = copyto!(t, x)
end
function tangent_to_primal_internal!!(x::GPUDiffArray, t, c::MaybeCache)
    haskey(c, x) && return c[x]::typeof(x)
    return c[x] = copyto!(x, t)
end
function _dot_internal(c::MaybeCache, x::P, y::P) where {P<:GPUDiffArray}
    return get!(() -> Float64(real(dot(x, y))), c, (x, y))::Float64
end
function _scale_internal(c::MaybeCache, x::Float64, y::P) where {P<:GPUDiffArray}
    return get!(() -> real(eltype(P))(x) .* y, c, y)::P
end
function TestUtils.has_equal_data_internal(x::P, y::P, ::Bool, ::IdDict{Any,Bool}) where {P<:GPUDiffArray}
    return isapprox(x, y; atol=(√eps(real(eltype(P)))), nans=true)
end
function populate_address_map_internal(m::AddressMap, p::A, t::A) where {A<:GPUDiffArray}
    k, v = pointer_from_objref(p), pointer_from_objref(t)
    haskey(m, k) && (@assert m[k] == v)
    m[k] = v
    return m
end
Mooncake.__verify_fdata_value(::IdDict{Any,Nothing}, p::GPUDiffArray, f::GPUDiffArray) =
    size(p) == size(f) ? nothing : throw(Mooncake.InvalidFDataException("p has size $(size(p)) but f has size $(size(f))"))
Mooncake._copy_output(x::AbstractGPUArray) = copy(x)
Mooncake._copy_to_output!!(dst::P, src::P) where {P<:AbstractGPUArray} = copyto!(dst, src)
Mooncake._can_copy_to_output(dst::P, src::P) where {P<:AbstractGPUArray} = size(dst) == size(src)

# d⟨x, y⟩ = ⟨dx, y⟩ + ⟨x, dy⟩. The pullback conjugates dz for x, since `dot` is antilinear in it.
for T in (:(<:IEEEFloat), :(<:Complex{<:IEEEFloat}))
    @eval @is_primitive MinimalCtx Tuple{typeof(dot),AbstractGPUArray{$T},AbstractGPUArray{$T}}
end
function frule!!(::Dual{typeof(dot)}, x::Dual{<:GPUDiffArray}, y::Dual{<:GPUDiffArray})
    (px, dx), (py, dy) = arrayify(x), arrayify(y)
    return Dual(dot(px, py), dot(dx, py) + dot(px, dy))
end
function rrule!!(::CoDual{typeof(dot)}, x::CoDual{<:GPUDiffArray}, y::CoDual{<:GPUDiffArray})
    (px, dx), (py, dy) = arrayify(x), arrayify(y)
    function dot_pb!!(dz)
        dx .+= conj(dz) .* py
        dy .+= dz .* px
        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(dot(px, py)), dot_pb!!
end

end
