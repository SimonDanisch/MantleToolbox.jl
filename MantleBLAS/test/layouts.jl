module LayoutTests
using Test
import MantleBLAS as MB

function cpu()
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
