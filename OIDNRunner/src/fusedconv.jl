const DK = DNNKernels

function fusedgraph(g)
    ops = [op.aten == "convolution.default" ? DK.Op(op.id, "oidn.convolution", op.ins, op.out, op.attrs) : op for op in g.ops]
    return DK.Graph(g.name, g.symbols, g.inputs, g.outputs, g.buffers, g.order, ops, g.fusion)
end
function DK.emitop!(ctx::DK.EmitCtx, op::DK.Op, ::Val{Symbol("oidn.convolution")})
    x = DK.operand(ctx, op.ins[1]); w = DK.operand(ctx, op.ins[2])
    bias = length(op.ins) >= 3 ? DK.operand(ctx, op.ins[3]) : nothing
    out = DK.dest(ctx)
    fallback() = DK.emitop!(ctx, op, Val(Symbol("convolution.default")))
    eltype(out) === Float16 && bias !== nothing && size(x, 4) == 1 || return fallback()
    stride = reverse(DK.ints(op.attrs["arg3"])); pad = reverse(DK.ints(op.attrs["arg4"]))
    dil = reverse(DK.ints(op.attrs["arg5"]))
    DK.atenarg(op, 6, "transposed", false) == false && DK.atenarg(op, 8, "groups", 1) == 1 || return fallback()
    act = Symbol(get(op.attrs, "act", :none))
    act in (:none, :relu) && size(out, 3) % 16 == 0 || return fallback()
    activation = DK.actfn(act)
    native = Mantle.native_conv2d_dispatch!(ctx.dev, ctx.g, out, x, w;
        bias, stride=Tuple(stride), pad=Tuple(pad), dilation=Tuple(dil),
        groups=1, epilogue=activation, name=op.id)
    native === nothing || return DK.convfollowup!(ctx, op, out, bias, activation, native)
    return DK.MantleBLAS.conv_dispatch!(ctx.g, out, x, w; name=op.id, bias,
                                       stride=Tuple(stride), pad=Tuple(pad),
                                       dilation=Tuple(dil), epi=activation)
end
