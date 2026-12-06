# MantleBLAS

MantleBLAS implements GEMM through KernelInterface and Mantle. `gemm!(C, A, B)`
selects a kernel for the device, operand types, layout and shape; it also accepts
`α`, `β`, row bias and an elementwise epilogue. Selection never benchmarks on the
first call. `tune` performs explicitly requested measurements and preserves the
contents of all three operands.

## Compiler plans

A `GemmPlan` separates logical copy ownership from global/shared memory layouts,
the matrix operation, its pipeline schedule and tile traversal. Layout coordinates
and offsets use zero-based scalar elements; alignment requirements are named in
bytes. The common generator emits staging and GEMM from these descriptors.
Native adapters implement KI matrix operations, including mapped loads and stores;
only the adapter interprets native fragment ownership. Opaque cooperative-matrix
backends keep their existing load/store contract.

Plans can be used through the public execution API. For example, with existing
Float32 Mantle-compatible GPU matrices `C`, `A` and `B`:

```julia
using MantleBLAS

function tune_copy_plan!(C, A, B)
    cfg = MantleBLAS.Config{MantleBLAS.FMA{2,2},2,2,2,2,4,
                           (1,1),false,8,Int32,1}
    # Preserve this configuration's existing copy ownership.
    order = (MantleBLAS.vecdim(cfg, Val(:A)),
             MantleBLAS.vecdim(cfg, Val(:B)))
    plan = MantleBLAS.GemmPlan(cfg; input_types=(Float32, Float32),
                              copy_order=order)
    choices = (ExecutionChoice(cfg, 1), ExecutionChoice(plan, 1))
    measured = tune(C, A, B; configs=choices, cache=true)
    gemm!(C, A, B) # Uses the installed winner for this exact operation.
    measured
end
```

`ExecutionChoice(recipe, splits; workgroup_bound=nothing)` retains the complete
configuration or plan, split count and optional compiler bound. An explicit
`ranking=measured.ranking` takes priority over installed choices. Compiler bounds
are capability-gated and must cover the actual workgroup; `nothing` keeps compiler
defaults. Split reduction has its own independent launch geometry.

Preparation validates storage, copy coverage/alignment, address range, device
capabilities and operation constraints. Exact signature hits reuse that proof.
Installed measurements apply to the default `α=1`, `β=0`, no-bias, identity-epilogue
operation, keyed by device ownership, shape, types, strides, offsets, alignment
and capabilities. Other operations retain normal selection. Call `clear_tuning!()`
(or `clear_tuning!(device)`) after changing compiler/kernel source or to discard
installed measurements and prepared ranking entries.

The plan constructors and layout algebra are experimental and currently qualified
through `MantleBLAS`. On devices with mapped matrices, compiler phase boundaries and
compiler workgroup bounds, the default for half-precision column-major inputs is the
K32 one-buffer reference plan where it applies; elsewhere default selection uses the
established configurations. `tune` measures the reference plans for half-precision
inputs alongside the configurations. Mapped matrix support
is queried through KI, and the bounded reference pipeline additionally requires
compiler phase-boundary support. Unsupported plans are filtered during selection;
direct plan launches report their unsupported constraints. Staggered traversal
and the two-shared-buffer reference plan (`reference_plan(buffers=2)`) currently
reject split-K. Native CUDA has offline compilation coverage; runtime
correctness and performance on CUDA hardware remain unvalidated.
