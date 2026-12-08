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
        # By-mode products repeat each mode in its own complement (the tutorial's
        # "unintuitive" tiler: 2:5 fills its holes 1..4 with 3:1), as
        # ((M,TileM),(N,TileN)), zipped ((M,N),(TileM,TileN)), tiled, flat.
        block=L((2,5),(5,1)); tiler=(MB.Layout(3),MB.Layout(4))
        @test MB.logical_product(block,tiler)===L(((2,3),(5,4)),((5,1),(1,5)))
        @test MB.zipped_product(block,tiler)===L(((2,5),(3,4)),((5,1),(1,5)))
        @test MB.tiled_product(block,tiler)===L(((2,5),3,4),((5,1),1,5))
        @test MB.flat_product(block,tiler)===L((2,5,3,4),(5,1,1,5))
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
        plan = MB.CopyPlan(ownership,src,blocked,MB.GlobalLoad(8;alignment_bytes=16))
        @test isbitstype(typeof(Val(plan)))
        @test MB.validate_copy(plan;runtime_strides=(136,))
        @test MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=2)
        @test !MB.copy_vector_legal(plan,0,1,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,128,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test !MB.copy_vector_legal(plan,0,0,-1;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        @test MB.source_offset(plan,17,3,1,(136,))==11+9*136
        @test MB.destination_offset(plan,17,3,1)==pad(17*8+3+1024)
        scattered = MB.CopyPlan(ownership,src,MB.Layout((128,32),(32,1)),MB.GlobalLoad(8;alignment_bytes=16))
        @test MB.validate_copy(scattered;runtime_strides=(136,))
        @test MB.copy_vector_legal(scattered,0,0,0;runtime_strides=(136,),element_bytes=2,source_base_bytes=0)
        duplicate = MB.LogicalMap(MB.Layout((128,8,4),(0,1,1024)),(128,32))
        @test_throws ArgumentError MB.validate_copy(MB.CopyPlan(duplicate,flat,flat,MB.GlobalLoad(1)))
        @test_throws ArgumentError MB.validate_copy(plan;runtime_strides=(136,),destination_elements=4096)
        @test_throws ArgumentError MB.validate_copy(plan;runtime_strides=(-136,))
        @test_throws UndefKeywordError MB.copy_vector_legal(plan,0,0,0;runtime_strides=(136,))
        @test_throws ArgumentError MB.validate_copy(MB.CopyPlan(ownership,flat,MB.Layout((128,32),(0,1)),MB.GlobalLoad(1)))
    end
    @testset "tiled copies and MMAs derive the recipes' maps" begin
        # Each derivation reproduces the map 90cc4b1a spelled out by hand. The generated
        # address arithmetic follows a layout's nesting, so the test is ===, not equal
        # offsets: a regrouped thread mode changed gfx1151 code.
        @test MB.subgroup_shape(MB.Layout((16,8)),32)==((16,2),4)
        @test MB.subgroup_shape(MB.Layout((32,4)),32)==(32,4)
        @test MB.subgroup_shape(MB.Layout((32,4),(4,1)),32)==((4,8),4)
        @test MB.thread_order_shape(MB.Layout((32,4),(4,1)))==(4,32)
        @test_throws ArgumentError MB.subgroup_shape(MB.Layout((3,8)),32)
        for depth in (16,32)
            ref=MB.reference_plan(;depth,stagger=0); w=depth÷4
            @test ref.copy_a.map===(depth==16 ? MB.LogicalMap(L(((32,4),4,4),((4,512),1,128)),(128,16)) :
                MB.LogicalMap(L((((16,2),4),8,(2,2)),(((8,256),1024),1,(128,512))),(128,32)))
            @test ref.copy_b.map===MB.LogicalMap(L((((4,8),4),w,4),(((128w,1),32),128,8)),(128,depth))
            @test ref.copy_a.destination===L(((4,16,2),(2,depth÷2)),((32depth,2,32),(1,64)))
            # partition_D: (thread, value, repetition) -> the offset the copy stores at
            pd=MB.copy_partition(ref.copy_a.map,ref.copy_a.destination)
            @test all(pd((t,v,r))==MB.destination_offset(ref.copy_a,t,v,r) for t in 0:127,v in 0:w-1,r in 0:3)
            # partition_A/B over (row, column, subgroup, fragment, phase)
            rows,k=MB.partition_operand(ref.matrix,:A)
            @test all(rows((r,c,s,f,p))==64s+4c+f && k((r,c,s,f,p))==16p+r
                      for r in 0:15,c in 0:15,s in 0:1,f in 0:3,p in 0:depth÷16-1)
            rows,k=MB.partition_operand(ref.matrix,:B)
            @test all(rows((r,c,s,f,p))==32s+2r+f%2+64*(f÷2) && k((r,c,s,f,p))==16p+c
                      for r in 0:15,c in 0:15,s in 0:1,f in 0:3,p in 0:depth÷16-1)
            domain=((2,8),16,2,(2,2),depth÷16)
            @test MB.fragment_domain(ref.matrix,ref.copy_a.destination,ref.copy_b.destination)==domain
            @test MB.operand_memory_layout(ref,:A)===MB.CoordinateLayout(ref.copy_a.destination,
                (L(domain,((0,0),4,64,(1,2),0)),L(domain,((1,2),0,0,(0,0),16))))
            @test MB.operand_memory_layout(ref,:B)===(depth==16 ? L(domain,((32,72),1,576,(16,1152),16)) :
                L(domain,((72,144),1,1152,(32,2304),16)))
        end
        @test MB.common_refinement((2,8),(4,4))==(2,2,4) && MB.common_refinement(16,(2,8))==(2,8)
        @test_throws ArgumentError MB.common_refinement((3,4),(2,6))
        @test_throws ArgumentError MB.TiledMMA(MB.MatrixAtom(MB.Coop);subgroups=(2,2),atoms=(4,4,1),
            permutation=(MB.Layout((16,4,2),(4,2,64)),nothing))
        # Configuration copies: each thread walks the blocks along the copy order; one
        # pass covers WG blocks of that dimension or, where it has fewer, all of them.
        # Against 90cc4b1a's coverage equations: the same function. The walk's composition
        # coalesces it (CuTe), so the modes may differ; the lowering evaluates the copy's
        # partitions (`copy_partition_layouts`), which compose the modes apart again.
        function coverage(cfg,op,V,order)
            R=op===:A ? MB.bm(cfg) : MB.bn(cfg); K=MB.bk(cfg); WG=MB.wgsize(cfg)
            vd=MB.vecdim(cfg,Val(op)); nr,nk=vd===:r ? (R÷V,K) : (R,K÷V)
            rs,ks=vd===:r ? (V,R) : (1,R*V)
            fast,slow,fs,ss=order===:r ? (nr,nk,rs,ks) : (nk,nr,ks,rs)
            ts,td,reps,rd=WG<=fast ? (WG,fs,(fast÷WG,slow),(WG*fs,ss)) : ((fast,WG÷fast),(fs,ss),slow÷(WG÷fast),(WG÷fast)*ss)
            L((ts,V,reps),(td,vd===:r ? 1 : R,rd))
        end
        C=MB.Config; P=MB.Pipeline
        for cfg in (C{MB.Coop,4,4,2,2,2,(2,2),true,8,Int32,1},C{MB.Coop,2,4,2,2,1,(0,1),true,4,Int32,P{1,true,true}},
                    C{MB.Coop,3,4,4,2,4,(0,1),true,8,Int32,P{1,true,true}},C{MB.Cooperative{64,64,16},1,1,2,2,2,(1,1),true,8,Int32,1},
                    C{MB.FMA{2,2},2,2,2,2,4,(1,1),true,8,Int32,1},C{MB.OuterFMA{4,4},2,2,2,2,32,(1,1),true,8,Int32,1}),
            op in (:A,:B),V in (4,8),order in (:r,:k)
            MB.staginglegal(cfg,op,V) || continue
            R=op===:A ? MB.bm(cfg) : MB.bn(cfg); WG=MB.wgsize(cfg)
            blocks=MB.vecdim(cfg,Val(op))===:r ? (R÷V,MB.bk(cfg)) : (R,MB.bk(cfg)÷V)
            fast,slow=order===:r ? blocks : reverse(blocks)
            WG<=fast ? fast%WG==0 : WG%fast==0 && slow%(WG÷fast)==0 || continue
            old=coverage(cfg,op,V,order)
            derived=MB.config_copy_ownership(cfg,op,V;order).layout
            @test offsets(MB.flatten(derived))==offsets(MB.flatten(old))
            @test MB.layout_shape(MB.layout_mode(derived,2))==V
        end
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
    # A kernel evaluates layouts at the thread index; CUDA and ROCm compile it without forced
    # inlining. A mapped closure over nested modes stayed a call there (12 calls per padded
    # Coop tile on CUDA, 16 on gfx1151), its shape and strides read from memory, and LLVM lost
    # the destinations' 16-byte alignment: CUDA split every 16-byte shared store in two.
    @testset "layout evaluation inlines" begin
        calls(f,tt)=count(x->Meta.isexpr(x,:invoke),first(only(code_typed(f,tt))).code)
        T3=Tuple{Tuple{Int32,Int32,Int32}}
        @test calls(MB.Layout{((16,8),8,4),((8,136),1,1088)}(),T3)==0
        @test calls(MB.Layout{(((4,8),4),8,4),(((1024,1),32),128,8)}(),T3)==0
        @test calls(MB.compose_layout(MB.BlockPad(64,8),MB.Layout((128,32),(32,1))),Tuple{Tuple{Int32,Int32}})==0
        @test calls(MB.Layout((128,32),(MB.RuntimeStride(1),MB.RuntimeStride(2))),Tuple{Tuple{Int32,Int32},Tuple{Int64,Int64}})==0
        domain=(16,16,2,(2,2),2)
        maps=(MB.Layout(domain,(2,0,32,(1,64),0)),MB.Layout(domain,(0,1,0,(0,0),16)))
        nested=MB.compose_coordinate_layout(MB.Layout(((2,64),32),((1,5),700)),maps)
        @test nested isa MB.CoordinateLayout
        @test calls(nested,Tuple{NTuple{5,Int32}})==0
        @test MB.Layout{((16,8),8,4),((8,136),1,1088)}()((Int32(37),Int32(3),Int32(2)))===Int32(5*8+2*136+3+2*1088)
    end
end
end
