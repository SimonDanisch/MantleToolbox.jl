module MappedMatrixReferenceTests
using Test, LinearAlgebra
import Shaders
using Random, Mantle
import KernelInterface as KI
import MantleBLAS as MB
using ..TestSupport

# Independent equations from the pinned SourceSwap=1 reference. These tests
# exercise production logical maps, not native lane/component reconstruction.
expected_m(wm,i,physical_column)=64wm+4physical_column+i
expected_n(wn,j,physical_row)=32wn+2physical_row+(j%2)+64*(j÷2)

# Generated-code events in source order: assigned symbols and called names.
function events(ex,out=Symbol[])
    if ex isa Expr
        ex.head===:(=) && ex.args[1] isa Symbol && push!(out,ex.args[1])
        if ex.head===:call
            f=ex.args[1]
            f isa Symbol && push!(out,f)
            f isa Expr && f.head===:. && f.args[2] isa QuoteNode && push!(out,f.args[2].value)
        end
        foreach(a->events(a,out),ex.args)
    end
    out
end
loops(ex,out=Expr[])=(ex isa Expr && (ex.head===:while && push!(out,ex); foreach(a->loops(a,out),ex.args)); out)

"""The prefetch main loop of a generated body: every fragment read of the first K step
precedes the compiler boundary, the products follow it."""
function prefetch_loop(body,reads,update)
    loop=only(loops(body))
    seq=events(loop)
    boundary=findfirst(==(:compiler_phase_boundary),seq)
    loop,seq,boundary!==nothing && all(r->something(findfirst(==(r),seq),typemax(Int))<boundary,reads) &&
        something(findfirst(==(update),seq),0)>boundary
end

function cpu(B=MB)
    # 80099d69 multiplied a mapped plan's prefetch loop with Config's own a_i/b_j fragments.
    # One operand slot: every fragment of the first K step is read before the compiler
    # boundary, the products after it. Two slots: the second step's fragments, slot 1's
    # own variables, load before the first step's products, and no boundary separates them.
    @testset "Prefetch loop multiplies with the plan's fragments" begin
        one=knownplan(depth=32,stagger=0)
        body=macroexpand(B,B.gemm_body(one,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false))
        loop,seq,ordered=prefetch_loop(body,(:physical_a_4_slot0,:physical_b_4_slot0),:c_1_1)
        @test ordered
        @test count(==(:coopmat_load_mapped),seq)==2*(4+4)
        # The next block's copies follow the first phase's fragment reads.
        @test findfirst(==(:readonly16),seq)>findfirst(==(:physical_a_4_slot0),seq)
        @test !any(in(seq),(:a_1,:b_1,:a_1_slot0))
        two=knownplan(depth=32,stagger=0,slots=2)
        seq=events(only(loops(macroexpand(B,B.gemm_body(two,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false)))))
        @test findfirst(==(:physical_a_4_slot1),seq)<findfirst(==(:c_1_1),seq)
        @test count(==(:coopmat_load_mapped),seq)==2*(4+4)
        # An opaque matrix tile multiplies its own fragments, one slot loaded at its phase.
        caps=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
        opaque=testplan(testtile(B.Coop,2,4,2,2,1;facts=caps),(1,1,1))
        body=macroexpand(B,B.gemm_body(opaque,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false))
        seq=events(only(loops(body)))
        @test findfirst(==(:b_4_slot0),seq)<findfirst(==(:c_1_1),seq)
        @test count(==(:muladd),seq)==2*4 && !(:coopmat_load_mapped in seq)
        # Without prefetch the multiply interleaves each B fragment with its products:
        # reading every fragment first cost a 128x128 tile 24 VGPRs on gfx1151.
        plain=testplan(testtile(B.Coop,4,4,2,2,2;facts=caps),(0,1,2))
        seq=events(only(loops(macroexpand(B,B.gemm_body(plain,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false)))))
        @test findfirst(==(:c_1_1),seq)<findfirst(==(:b_2_slot0),seq)<findfirst(==(:c_1_2),seq)
    end

    # 56362f22 issued the four copies of the next K16 block after one compiler boundary and
    # left their place among the 16 updates to the backend: on gfx1151 it put them ahead of
    # the first update or after 8, 10 or 14, and the speed moved with it. The loop now pins
    # the one-buffer reference cadence of rocBLAS solution 55.
    @testset "prefetch loop issues the reference cadence" begin
        caps=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
        tile=testtile(B.Coop,4,4,2,2,1;facts=caps)
        for layouts in ((:r,:k),(:k,:r)), (ua,ub,ai) in ((true,true,Int64),(false,false,Int64))
            body=macroexpand(B,B.gemm_body(testplan(tile,(1,1,1);layouts),ua,ub,false,ai,Tuple{UInt32,UInt32,UInt32},layouts...,true,true,false,Float16,Float16,false))
            seq=filter(in((:readonly16,:muladd,:barrier,:compiler_phase_boundary)),events(only(loops(body))))
            bounded=[:compiler_phase_boundary,:readonly16,:compiler_phase_boundary]
            @test seq==[bounded...,:muladd,bounded...,:muladd,bounded...,:muladd,bounded...,fill(:muladd,11)...,
                :compiler_phase_boundary,:barrier,:compiler_phase_boundary,:muladd,
                :compiler_phase_boundary,:compiler_phase_boundary,:muladd,:compiler_phase_boundary,:barrier]
        end
        # Copies outnumbering a phase's updates share them evenly; a two-phase tile keeps
        # one operand slot and releases shared storage only after the last phase's reads.
        for (rows,columns,phases,copies) in ((1,1,2,8),(2,4,4,12),(3,4,4,10),(4,4,1,4)), slots in (1,phases)
            s=B.reference_pipeline_schedule(;phases,buffers=1,rows,columns,copies_a=copies÷2,copies_b=copies-copies÷2,operand_slots=slots)
            @test B.validate_pipeline_schedule(s)
            updates=findall(x->x isa B.MatrixUpdate{0},s.steady)
            reads=findall(x->x isa B.ReadGlobal,s.steady)
            @test length(reads)==copies && last(reads)<updates[min(cld(copies,cld(copies,rows*columns)),end)]
            @test findfirst(x->x isa B.ReleaseShared,s.steady)>findlast(x->x isa B.LoadOperand,s.steady)
        end
    end

    # The operand and output maps are derived from the recipes' tiled MMA; these
    # tests hold them to the independent equations above.
    mma(depth)=knownplan(;depth,stagger=0).matrix
    amap(layout,wave,fragment,phase,base)=B.MatrixMemoryMap(layout,(wave,fragment,phase),base)
    output(m,wave,i,j,offset,rs,cs)=B.output_map_type(m,Int64)(Int64(0),Int64(0),Int64(wave%2),Int64(wave÷2),
        Int64(i),Int64(j),Int64(offset),Int64(rs),Int64(cs))
    @testset "Mapped reference operand coordinates" begin
        for depth in (16,32)
            la=B.Layout((128,depth),(1,128))
            lb=B.compose_layout(B.BlockPad(64,8),B.Layout((128,depth),(depth,1)))
            ca=B.operand_memory_layout(mma(depth),:A,la,lb)
            cb=B.operand_memory_layout(mma(depth),:B,la,lb)
            @test ca isa B.Layout
            @test cb isa B.Layout
            # One coordinate domain for both: fragments in the column pairs of the B
            # permutation, rows where padded shared B's blocks split them (K16).
            @test B.layout_shape(ca)==B.layout_shape(cb)==B.fragment_domain(mma(depth),la,lb)==
                (depth==16 ? (2,8) : 16,16,2,(2,2),depth÷16)
            for wave in 0:3,fragment in 0:3,phase in 0:depth÷16-1
                ma=amap(ca,Int32(wave%2),Int32(fragment),Int32(phase),Int32(256))
                mb=amap(cb,Int32(wave÷2),Int32(fragment),Int32(phase),Int32(512))
                @test all(ma(r,c)==256+expected_m(wave%2,fragment,c)+128*(16phase+r)
                          for r in 0:15,c in 0:15)
                @test all(begin
                    dense=(16phase+c)+depth*expected_n(wave÷2,fragment,r)
                    mb(r,c)==512+dense+8*(dense÷64)
                end for r in 0:15,c in 0:15)
                @test ma(Int32(1),Int32(2)) isa Int32
                @test mb(Int32(1),Int32(2)) isa Int32
            end
            wide=amap(cb,Int64(1),Int64(3),Int64(depth÷16-1),Int64(1)<<32)
            @test all(begin
                dense=(16*(depth÷16-1)+c)+depth*expected_n(1,3,r)
                wide(r,c)==(Int64(1)<<32)+dense+8*(dense÷64)
            end for r in 0:15,c in 0:15)
            @test wide(Int32(1),Int32(2)) isa Int64
            # The recipes' paired shared A (K pairs together, one block per fragment)
            # composes through the generic coordinate layout.
            plan=knownplan(;depth)
            paired=plan.copy_a.destination
            cp=B.operand_memory_layout(plan,:A)
            @test cp isa B.CoordinateLayout && B.layout_shape(cp)==((2,8),16,2,(2,2),depth÷16)
            for wave in 0:1,fragment in 0:3,phase in 0:depth÷16-1
                generic=amap(cp,Int32(wave),Int32(fragment),Int32(phase),Int32(256))
                @test all(generic(r,c)==256+paired((expected_m(wave,fragment,c),16phase+r))
                          for r in 0:15,c in 0:15)
                @test generic(Int32(1),Int32(2)) isa Int32
            end
        end
    end
    @testset "Mapped output, bias, tails and large offsets" begin
        offsets=Int[]
        for wave in 0:3,i in 0:3,j in 0:3
            cm=output(mma(32),wave,i,j,5,1,137)
            bias=B.OutputBiasMap(cm, Val(1))
            mask=B.OutputBounds(cm,Int64(119),Int64(113))
            @test all(B.matrix_coordinates(cm,r,c)==(expected_m(wave%2,i,c),expected_n(wave÷2,j,r))
                      for r in 0:15,c in 0:15)
            @test all(bias(r,c)==expected_m(wave%2,i,c) for r in 0:15,c in 0:15)
            @test all(mask(r,c)==(expected_m(wave%2,i,c)<119 && expected_n(wave÷2,j,r)<113)
                      for r in 0:15,c in 0:15)
            append!(offsets,(cm(r,c) for r in 0:15,c in 0:15))
        end
        @test length(unique(offsets))==128*128
        @test Set(offsets)==Set(5+m+137n for m in 0:127,n in 0:127)
        wide=output(mma(32),0,0,0,Int64(1)<<30,1,137)
        @test wide(Int32(1),Int32(1))==(Int64(1)<<30)+4+274
        @test 2*wide(Int32(1),Int32(1))>typemax(Int32)
        @test wide(Int32(1),Int32(1)) isa Int64
        # Four fragments, not four components of one fragment, form the reference
        # fp16 store group. The adapter may exploit this without exposing lanes.
        maps=ntuple(i->output(mma(32),0,i-1,0,0,1,128),4)
        @test all(maps[i](r,c)==maps[1](r,c)+i-1 for i in 1:4,r in 0:15,c in 0:15)
        @test B.bundled_output_rows(mma(32))
        # Fragments one atom apart are no bundle.
        @test !B.bundled_output_rows(B.TiledMMA(B.MatrixAtom(B.Coop;transposed=true,contract=B.MappedOperands());subgroups=(2,2),atoms=(4,4,2)))
    end
    @testset "Transposed physical product preserves logical GEMM" begin
        depth=32
        # Integer fractions are exactly representable in half, with signed,
        # nonsymmetric inputs so swapping or transposing a logical axis fails.
        a=[Float32(mod(3m+5k,17)-8)/16 for m in 0:127,k in 0:depth-1]
        b=[Float32(mod(7k+11n,19)-9)/16 for k in 0:depth-1,n in 0:127]
        lb=B.compose_layout(B.BlockPad(64,8),B.Layout((128,depth),(depth,1)))
        # Row-contiguous shared A and the recipes' paired one.
        actual=zeros(Float32,128*128)
        for la in (B.Layout((128,depth),(1,128)),knownplan(;depth).copy_a.destination)
            sa=zeros(Float32,B.layout_span(la)); sb=zeros(Float32,B.layout_span(lb))
            for m in 0:127,k in 0:depth-1; sa[la((m,k))+1]=a[m+1,k+1]; end
            for n in 0:127,k in 0:depth-1; sb[lb((n,k))+1]=b[k+1,n+1]; end
            ca=B.operand_memory_layout(mma(depth),:A,la,lb)
            cb=B.operand_memory_layout(mma(depth),:B,la,lb)
            fill!(actual,0)
            for wave in 0:3,i in 0:3,j in 0:3
                physical=zeros(Float32,16,16)
                for phase in 0:1
                    ma=amap(ca,Int32(wave%2),Int32(i),Int32(phase),Int32(0))
                    mb=amap(cb,Int32(wave÷2),Int32(j),Int32(phase),Int32(0))
                    # Physical A = logical B transpose; physical B = logical A transpose.
                    for c in 0:15,r in 0:15,k in 0:15
                        physical[r+1,c+1]=muladd(sb[mb(r,k)+1],sa[ma(k,c)+1],physical[r+1,c+1])
                    end
                end
                cm=output(mma(depth),wave,i,j,0,1,128)
                for c in 0:15,r in 0:15; actual[cm(r,c)+1]=physical[r+1,c+1]; end
            end
            @test reshape(actual,128,128)==a*b
        end
        prior=[Float32(m-n)/1024 for m in 0:127,n in 0:127]
        bias=Float32.(0:127)./256
        # Logical-half conversion precedes the epilogue, matching the API.
        epi(x)=x*x
        expected=epi.(Float16.(0.75f0.*(a*b).+0.25f0.*prior.+bias))
        @test epi.(Float16.(0.75f0.*reshape(actual,128,128).+0.25f0.*prior.+bias))==expected
    end
end

function upload(d,x)
    uploaded=KI.allocate(d,eltype(x),size(x))
    copyto!(uploaded,x)
    uploaded
end

# `vector`: the epilogue's expected host proof (vector_output), checked when given.
function gpu_case(d,p,shape;output=Float32,ta=false,tb=false,β=.25f0,offset=true,splits=1,vector=nothing)
    m,n,k=shape; α=.75f0; epi=abs
    if !fits(p,Mantle.caps(d))
        @test_skip fits(p,Mantle.caps(d))
        return nothing
    end
    rng=MersenneTwister(3100+m+n+k)
    ah=Float16.(rand(rng,Float32,m,k).-0.5f0)
    bh=Float16.(rand(rng,Float32,k,n).-0.5f0)
    ch=output.(rand(rng,Float32,m,n).-0.5f0)
    bias_h=rand(rng,Float32,m).-0.5f0
    ar=upload(d,ta ? permutedims(ah) : ah); br=upload(d,tb ? permutedims(bh) : bh)
    a=ta ? transpose(ar) : ar; b=tb ? transpose(br) : br
    bias=upload(d,bias_h)
    storage=KI.allocate(d,output,(m*n+2,)); fill!(storage,output(-7))
    c=offset ? reshape(view(storage,2:m*n+1),m,n) : KI.allocate(d,output,(m,n))
    copyto!(c,ch)
    launches=if splits==1
        (MB.launch(p,c,a,b;α,β,bias,epi,static=false),)
    else
        partial=Mantle.splitscratch(c,m,n,splits)
        (MB.launch(p,c,a,b;splits,partials=partial,static=false),MB.reduce_launch(c,partial;α,β,bias,epi))
    end
    vector===nothing || @test typeof(first(launches).kern).parameters[4]===vector
    MB.launch!(d,launches)
    KI.synchronize(d)
    expected=epi.(output.(α.*(Float32.(ah)*Float32.(bh)).+β.*Float32.(ch).+bias_h))
    tolerance=output===Float16 ? .0015 : 3e-5
    @test isapprox(Float32.(Array(c)),Float32.(expected);rtol=tolerance,atol=2e-5)
    offset && (@test Array(storage)[[1,end]]==[output(-7),output(-7)])
    @test Array(ar)==(ta ? permutedims(ah) : ah)
    @test Array(br)==(tb ? permutedims(bh) : bh)
    nothing
end

function gpu(d)
    supported=Mantle.caps(d).mapped_matrix &&
        Mantle.supports(Mantle.caps(d),Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
    @testset "Mapped reference backend $(typeof(d))" begin
        if !supported
            @test_skip supported
            return nothing
        end
        exact=knownplan(depth=16,stagger=0)
        guarded=knownplan(depth=16,stagger=0,exact=false)
        @testset "K16 exact $output $ta $tb" for output in (Float16,Float32),ta in (false,true),tb in (false,true)
            gpu_case(d,exact,(128,128,64);output,ta,tb)
        end
        @testset "K16 ragged $output" for output in (Float16,Float32)
            gpu_case(d,guarded,(137,131,35);output,ta=true,tb=true)
        end
        @testset "K16 zero K" begin
            gpu_case(d,guarded,(17,13,0))
        end
        @testset "K16 split K" begin
            gpu_case(d,exact,(128,128,64);splits=3)
        end
        # Aligned dense outputs (and split partials) store bundles through the host's
        # vector proof; an output at an odd offset keeps the run-time checked store.
        @testset "K$depth proven vector output $output offset=$offset" for depth in (16,32),
                output in (Float16,Float32),offset in (false,true)
            # The one-slot schedule where the device keeps its phases apart, two slots elsewhere.
            plan=knownplan(;depth,stagger=0,slots=Mantle.caps(d).scheduling_barrier ? 1 : depth÷16)
            gpu_case(d,plan,(256,384,2depth);output,offset,vector=!offset)
            gpu_case(d,plan,(256,384,2depth);output,offset,β=0f0,splits=2,vector=true)
        end
        @testset "K32 layout only exact=$isexact" for isexact in (false,true)
            # This explicit two-slot control isolates the mapped layout from
            # the one-slot operand schedule.
            p=knownplan(depth=32,stagger=0,exact=isexact,slots=2)
            gpu_case(d,p,isexact ? (128,128,64) : (137,131,35);output=isexact ? Float16 : Float32)
        end
    end
    nothing
end
end
