module LayoutTests
using Test
import MantleBLAS as MB

L(s,d)=MB.Layout(s,d)
offsets(l)=[l(i) for i in 0:MB.layout_size(l)-1]
# Random injective power-of-two layouts: every CuTe divisibility condition holds.
function random_layout(rng,bits;nested=false)
    sizes=Int[]; while sum(trailing_zeros,sizes;init=0)<bits; push!(sizes,2^rand(rng,1:min(3,bits-sum(trailing_zeros,sizes;init=0)))); end
    strides=first(MB.compact_strides(Tuple(sizes),1))
    order=shuffle(rng,eachindex(sizes))
    s,d=Tuple(sizes[order]),Tuple(strides[order])
    nested && length(s)>=3 ? L((s[1:2],s[3:end]...),(d[1:2],d[3:end]...)) : L(s,d)
end
shuffle(rng,v)=(v=collect(v); for i in length(v):-1:2; j=rand(rng,1:i); v[i],v[j]=v[j],v[i]; end; v)
# A deterministic generator without the Random stdlib (64-bit xorshift).
mutable struct Xorshift; state::UInt64; end
function next!(g::Xorshift); x=g.state; x⊻=x<<13; x⊻=x>>7; x⊻=x<<17; g.state=x; end
rand(g::Xorshift,r::UnitRange)=first(r)+Int(next!(g)%UInt64(length(r)))
rand(g::Xorshift,::Type{Bool})=isodd(next!(g))

function algebra()
    @testset "CuTe layout algebra: tutorial examples" begin
        # media/docs/cpp/cute/02_layout_algebra.md of the pinned CUTLASS checkout.
        @test MB.coalesce(L((2,(1,6)),(1,(6,2))))===L(12,1)
        @test MB.coalesce(L((2,(1,6)),(1,(6,2))),(1,1))===L((2,6),(1,2))
        @test MB.coalesce(L((4,1),(1,0)))===L(4,1)
        @test MB.composition(L((6,2),(8,2)),L((4,3),(3,1)))===L(((2,2),3),((24,2),8))
        @test MB.composition(L(20,2),L((5,4),(4,1)))===L((5,4),(8,2))
        @test MB.composition(L((10,2),(16,4)),L((5,4),(1,5)))===L((5,(2,2)),(16,(80,4)))
        a=L((12,(4,8)),(59,(13,1)))
        @test MB.composition(a,(L(3,4),L(8,2)))===L((3,(2,4)),(236,(26,1)))
        @test MB.composition(a,(3,8))===L((3,(4,2)),(59,(13,1)))
        @test MB.complement(L(4,1),24)===L(6,4)
        @test MB.complement(L(6,4),24)===L(4,1)
        @test MB.complement(L((4,6),(1,4)),24)===L(1,0)
        @test MB.complement(L(4,2),24)===L((2,3),(1,8))
        @test MB.complement(L((2,4),(1,6)),24)===L(3,2)
        @test MB.complement(L((2,2),(1,6)),24)===L((3,2),(2,12))
        @test MB.logical_divide(L((4,2,3),(2,1,8)),L(4,2))===L(((2,2),(2,3)),((4,1),(2,8)))
        a=L((9,(4,8)),(59,(13,1))); tiler=(L(3,3),L((2,4),(1,8)))
        zd=MB.zipped_divide(a,tiler)
        @test MB.layout_mode(zd,1)===MB.composition(a,tiler)===L((3,(2,4)),(177,(13,2)))
        @test map(MB.shape_size,MB.layout_shape(zd))==(24,12)
        @test MB.tiled_divide(a,tiler)===L(((3,(2,4)),3,(2,2)),((177,(13,2)),59,(26,1)))
        @test MB.flat_divide(a,tiler)===L((3,(2,4),3,(2,2)),(177,(13,2),59,(26,1)))
        @test MB.logical_product(L((2,2),(4,1)),L(6,1))===L(((2,2),(2,3)),((4,1),(2,8)))
        # A 2x5 row-major block over a 3x4 column-major tiler, blocked and raked.
        @test MB.blocked_product(L((2,5),(5,1)),MB.Layout((3,4)))===L(((2,3),(5,4)),((5,10),(1,30)))
        @test MB.raked_product(L((2,5),(5,1)),MB.Layout((3,4)))===L(((3,2),(4,5)),((10,5),(30,1)))
        @test MB.make_ordered_layout((2,2,2,2),(0,2,3,1))===L((2,2,2,2),(1,4,8,2))
        @test MB.Layout(((2,3),4))===L(((2,3),4),((1,2),6))
        @test MB.upcast(L((8,4),(1,8)),4)===L((2,4),(1,2)) && MB.downcast(L((2,4),(1,2)),4)===L((8,4),(1,8))
        @test MB.max_common_vector(L((8,4),(1,8)),L((8,4),(1,8)))==32
        @test MB.max_common_vector(L((8,4),(1,8)),L((8,4),(4,1)))==1
        @test MB.max_common_vector(L((4,8),(1,4)),L((2,2,8),(1,16,2)))==2
        @test_throws ArgumentError MB.composition(L((3,4),(1,5)),L(4,4))
        @test_throws ArgumentError MB.composition(MB.Layout(4,MB.RuntimeStride(1)),MB.Layout(2))
    end
    @testset "CuTe layout algebra: post-conditions" begin
        rng=Xorshift(0x9e3779b97f4a7c15)
        for _ in 1:200
            a=random_layout(rng,rand(rng,2:7);nested=rand(rng,Bool))
            n=MB.layout_size(a)
            # coalesce keeps the function and size, at depth one
            c=MB.coalesce(a)
            @test offsets(c)==offsets(a) && all(x->x isa Integer,MB.wrap_tuple(MB.layout_shape(c)))
            # composition: r(i) == a(b(i)) for b within a's domain
            b=random_layout(rng,trailing_zeros(n))
            @test offsets(MB.composition(a,b))==[a(b(i)) for i in 0:n-1]
            sub=MB.Layout(2^rand(rng,0:trailing_zeros(n)-1),2^rand(rng,0:1))
            MB.layout_span(sub)<=n && @test offsets(MB.composition(a,sub))==[a(sub(i)) for i in 0:MB.layout_size(sub)-1]
            # right inverse: a ∘ right_inverse(a) is the identity on its domain; left inverse undoes a
            ri=MB.right_inverse(a)
            @test offsets(MB.composition(a,ri))==collect(0:MB.layout_size(ri)-1)
            @test MB.layout_size(ri)==n   # a compact layout is a bijection onto [0, n)
            li=MB.left_inverse(a)
            @test all(i->li(a(i))==i,0:n-1)
            # complement: ordered, disjoint from a, and together they cover the cotarget
            t=MB.Layout(2^rand(rng,1:3),2^rand(rng,0:2))
            k=MB.complement(t,4n)
            @test issorted(offsets(k)) && allunique(offsets(k))
            @test isempty(intersect(Set(offsets(k)[2:end]),Set(offsets(t))))
            @test allunique(offsets(MB.make_layout(t,k))) && MB.layout_cosize(MB.make_layout(t,k))>=4n
            # divide: the tile mode is a ∘ tiler, the rest its complement; products concatenate
            if MB.layout_cosize(t)<=n
                d=MB.logical_divide(a,t)
                @test offsets(MB.layout_mode(d,1))==[a(t(i)) for i in 0:MB.layout_size(t)-1]
                @test offsets(d)==offsets(MB.composition(a,MB.make_layout(t,MB.complement(t,n))))
            end
            p=MB.logical_product(MB.coalesce(t),MB.Layout(2^rand(rng,0:2)))
            @test allunique(offsets(p)) && MB.layout_mode(p,1)===MB.coalesce(t)
        end
    end
    @testset "Swizzle" begin
        for (b,m,s) in ((1,0,1),(2,1,3),(3,3,3),(3,4,3),(2,2,-2),(0,4,1))
            sw=MB.Swizzle(b,m,s)
            n=1<<(m+abs(s)+b)
            @test sort([sw(i) for i in 0:n-1])==0:n-1          # a bijection on its domain
            @test all(i->sw(sw(i))==i,0:4n-1)                   # an involution
            @test all(i->sw(i)&((1<<m)-1)==i&((1<<m)-1),0:n-1)  # units of 2^M stay whole
            @test sw(Int32(5)) isa Int32
        end
        sw=MB.Swizzle(3,3,3); base=L((8,64),(64,1))
        s=MB.composition(sw,base)
        @test all(c->s(c)==sw(base(c)),Iterators.product(0:7,0:63))
        @test MB.layout_cosize(s)==512 && MB.layout_shape(s)==(8,64)
        # Composing a swizzled layout with a tiler composes its inner layout.
        part=MB.composition(s,(MB.Layout(2,4),64))
        @test all(c->part(c)==s((4c[1],c[2])),Iterators.product(0:1,0:63))
        @test MB.composition(MB.Swizzle(2,3,3),MB.Swizzle(1,5,3))===MB.Swizzle(3,3,3)
        @test_throws ArgumentError MB.Swizzle(3,0,2)
    end
end

function cpu()
    algebra()
    @testset "static layout algebra" begin
        l = MB.Layout((8,4),(1,12))
        nested = MB.split_layout(l,1,(2,4))
        transposed = MB.permute_layout(l,(2,1))
        @test isbitstype(typeof(l))
        @test isbitstype(typeof(Val(l)))
        @test MB.layout_size(l)==32
        @test MB.layout_span(l)==44
        @test all(i->l(i)==nested(i),0:31)
        @test all(i->l(MB.layout_coords(l,i))==l(i),0:31)
        composed = MB.compose_layout(l,MB.Layout((4,8),(8,1)))
        @test all(i->composed(i)==l(MB.Layout((4,8),(8,1))(i)),0:31)
        @test MB.layout_span(composed)==44
        @test all(c->l(c)==transposed(reverse(c)),Iterators.product(0:7,0:3))
        @test l((Int32(2),Int32(3))) isa Int32
        @test nested(Int32(17)) isa Int32
        runtime = MB.Layout((8,4),(1,MB.RuntimeStride{1}()))
        @test all(i->runtime(i,(12,))==l(i),0:31)
        @test runtime((Int32(2),Int32(3)),(Int32(12),)) isa Int32
        @test_throws ArgumentError MB.layout_span(MB.compose_layout(runtime,MB.Layout((4,8),(8,1))),(-12,))
        @test !MB.layout_inbounds(l,(8,0))
        @test MB.layout_inbounds(l,31)
        @test_throws ArgumentError MB.Layout((0,4),(1,4))
        @test_throws ArgumentError MB.Layout((8,4),(1,))
        @test_throws ArgumentError MB.Layout((8,4),(1,-1))
        @test_throws ArgumentError MB.RuntimeStride(0)
        @test_throws ArgumentError MB.split_layout(l,1,(3,3))
        @test_throws ArgumentError MB.permute_layout(l,(1,1))
    end
    @testset "blocked padding and independent copy maps" begin
        # 128-byte blocks and 16-byte padding, represented in Float16 elements.
        pad = MB.BlockPad(64,8)
        flat = MB.Layout((128,32),(1,128))
        blocked = MB.compose_layout(pad,flat)
        @test map(pad,(63,64,65,127,128))==(63,72,73,135,144)
        @test pad(Int32(64)) isa Int32
        @test all(i->blocked(i)==pad(flat(i)),0:4095)
        @test MB.layout_span(blocked)==4600
        # 128 lanes each copy eight consecutive half elements, four iterations.
        ownership = MB.LogicalMap(MB.Layout((128,8,4),(8,1,1024)),(128,32))
        src = MB.Layout((128,32),(1,MB.RuntimeStride{1}()))
        plan = MB.CopyPlan(ownership,src,blocked;width=8,alignment_bytes=16)
        @test isbitstype(typeof(Val(plan)))
        @test MB.validate_copy(plan;runtime_strides=(136,))
        @test MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=2)
        @test !MB.copy_vector_legal(plan,0,1,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,128,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,0,0,-1;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test MB.source_offset(plan,17,3,1,(136,))==11+9*136
        @test MB.destination_offset(plan,17,3,1)==pad(17*8+3+1024)
        scattered = MB.CopyPlan(ownership,src,MB.Layout((128,32),(32,1));width=8,alignment_bytes=16)
        @test MB.validate_copy(scattered;runtime_strides=(136,))
        @test MB.copy_vector_legal(scattered,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        duplicate = MB.LogicalMap(MB.Layout((128,8,4),(0,1,1024)),(128,32))
        @test_throws ArgumentError MB.validate_copy(MB.CopyPlan(duplicate,flat,flat))
        @test_throws ArgumentError MB.validate_copy(plan;runtime_strides=(136,),destination_elements=4096)
        @test_throws ArgumentError MB.validate_copy(plan;runtime_strides=(-136,))
        @test_throws UndefKeywordError MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,))
        @test_throws ArgumentError MB.validate_copy(MB.CopyPlan(ownership,flat,MB.Layout((128,32),(0,1))))
    end
    @testset "reference operand ownership" begin
        # Reference wave32 read ownership: duplicated reads are legitimate.
        # No claim is made about opaque cooperative-matrix component order.
        a = MB.LogicalMap(MB.Layout((((16,2),(2,2)),16,4),(((4,0),(64,0)),128,1)),(128,16))
        b = MB.LogicalMap(MB.Layout((((16,2),(2,2)),16,(2,2)),(((2,0),(0,32)),128,(1,64))),(128,16))
        @test all(t->all(v->all(f->a(t,v,f)==(64*((t÷32)&1)+4*(t&15)+f,v),0:3),0:15),0:127)
        @test all(t->all(v->all(f->b(t,v,f)==(32*(t÷64)+2*(t&15)+(f%2)+64*(f÷2),v),0:3),0:15),0:127)
        @test length(Set(a(t,v,f) for t=0:127,v=0:15,f=0:3))==128*16
        @test length(Set(b(t,v,f) for t=0:127,v=0:15,f=0:3))==128*16
        @test all(c->0<=c[1]<128 && 0<=c[2]<16,(a(t,v,f) for t=0:127,v=0:15,f=0:3))
        @test all(c->0<=c[1]<128 && 0<=c[2]<16,(b(t,v,f) for t=0:127,v=0:15,f=0:3))
    end
    @testset "bounded affine composition" begin
        # Expanded logical coordinate modes: row, wave, nested fragment,
        # phase, column. Bounds prove that low parts sum to at most63.
        raw=MB.Layout((16,2,(2,2),2,16),(64,1024,(32,2048),16,1))
        blocked=MB.compose_layout(MB.BlockPad(64,8),raw)
        simple=MB.simplify_layout(blocked)
        @test simple===MB.Layout((16,2,(2,2),2,16),(72,1152,(32,2304),16,1))
        @test isbitstype(typeof(simple))
        @test MB.layout_shape(simple)==MB.layout_shape(blocked)
        @test MB.layout_span(simple)==MB.layout_span(blocked)
        @test all(i->simple(i)==blocked(i),0:MB.layout_size(raw)-1)
        @test simple((Int32(3),Int32(1),Int32(2),Int32(1),Int32(7))) isa Int32
        @test simple((3,1,2,1,7))==72*3+1152+2304+16+7
        # Mixed residuals crossing a block cannot be folded independently.
        carry=MB.compose_layout(MB.BlockPad(8,2),MB.Layout((4,4),(2,3)))
        @test MB.simplify_layout(carry)===carry
        runtime=MB.compose_layout(MB.BlockPad(8,2),MB.Layout((4,4),(1,MB.RuntimeStride(1))))
        @test MB.simplify_layout(runtime)===runtime
        @test MB.simplify_layout(MB.compose_layout(MB.BlockPad(8,0),runtime.inner))===runtime.inner
        @test MB.simplify_layout(raw)===raw
        overflow=MB.compose_layout(MB.BlockPad(1,1),MB.Layout(2,typemax(Int)))
        @test MB.simplify_layout(overflow)===overflow
        domain=(16,16,2,(2,2),2)
        row=MB.Layout(domain,(2,0,32,(1,64),0))
        column=MB.Layout(domain,(0,1,0,(0,0),16))
        memory=MB.compose_layout(MB.BlockPad(64,8),MB.Layout((128,32),(32,1)))
        composed=MB.compose_coordinate_layout(memory,(row,column))
        @test composed===MB.Layout(domain,(72,1,1152,(32,2304),16))
        @test all(i->composed(i)==memory((row(i),column(i))),0:MB.layout_size(row)-1)
        @test composed((Int32(1),Int32(2),Int32(1),Int32(3),Int32(1))) isa Int32
        dynamicmemory=MB.Layout((128,32),(MB.RuntimeStride(1),1))
        dynamic=MB.compose_coordinate_layout(dynamicmemory,(row,column))
        @test dynamic isa MB.CoordinateLayout
        @test all(i->dynamic(i,(40,))==dynamicmemory((row(i),column(i)),(40,)),0:MB.layout_size(row)-1)
        @test MB.layout_span(dynamic,(40,))==maximum(dynamic(i,(40,)) for i in 0:MB.layout_size(row)-1)+1
        nestedmemory=MB.Layout(((2,64),32),((1,5),700))
        nested=MB.compose_coordinate_layout(nestedmemory,(row,column))
        @test nested isa MB.CoordinateLayout
        @test all(i->nested(i)==nestedmemory((row(i),column(i))),0:MB.layout_size(row)-1)
        @test_throws ArgumentError MB.compose_coordinate_layout(memory,())
        @test_throws ArgumentError MB.compose_coordinate_layout(memory,(row,))
        @test_throws ArgumentError MB.compose_coordinate_layout(memory,(row,MB.Layout((1,),(1,))))
        # Independent small-domain enumeration exercises multiple block sizes,
        # zero strides, exact-boundary remainders and nested coordinate modes.
        for block in (2,4,8),pad in (1,3),d1 in 0:8,d2 in 0:8
            original=MB.compose_layout(MB.BlockPad(block,pad),MB.Layout(((2,2),3),((d1,2d1),d2)))
            reduced=MB.simplify_layout(original)
            @test all(i->reduced(i)==original(i),0:11)
        end
    end
end
end
