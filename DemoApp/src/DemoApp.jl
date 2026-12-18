"""Interactive MantleToolbox runner demos, discovered from the active Julia project."""
module DemoApp

using Bonito, Observables
using Bonito: DOM, Dropdown, Button, @js_str
using BonitoWidgets: Workspace, Panel, add_panel!
using Colors: RGB, Gray, red, green, blue
using Base64, PNGFiles, GeometryBasics, JSON3
import Mantle
import DNNKernels: RunnerAPI

export playground, serve, input_app, output_app

include("inputs.jl")
include("outputs.jl")
include("styles.jl")

const DeviceTarget = Union{Int,Session}

mutable struct RunnerPanel{W,O}
    title::String
    runner::Module
    widgets::W
    output::O
    gpu::Union{Nothing,Dropdown}
    result::Observable{Any}
    status::Observable{String}
    busy::Observable{Bool}
    queues::Dict{DeviceTarget,Channel}
    queue::Union{Nothing,Channel}
    @atomic closed::Bool
end

struct InferenceResult{O,A}
    output::O
    arguments::A
    duration::Float64
    gpu::String
end

struct Run
    panel::RunnerPanel
    updates::Channel{Union{String,API.PartialText,InferenceResult}}
end

struct Unload
    panel::RunnerPanel
end

const RunnerEvent = Union{Run,Unload}

function input_widgets(ports::NamedTuple)
    widgets = (; (name => input_app(port) for (name, port) in pairs(ports)
                  if !(port isa API.Points))...)
    return (; (name => widget_for(port, name, widgets) for (name, port) in pairs(ports))...)
end

widget_for(::API.Port, name, widgets) = widgets[name]

function widget_for(port::API.Points, name, widgets)
    image = only(filter(widget -> widget isa UploadInput{API.Image}, values(widgets)))
    return input_app(port, image)
end

function gpu_picker(::Nothing)
    return Dropdown([nothing; Mantle.devices()]; style=nothing,
                    option_to_string=gpu -> isnothing(gpu) ? "Automatic" : gpu.name)
end
gpu_picker(::Mantle.WebGPUAPI) = nothing

function RunnerPanel(title, runner, inputs, output, backend, queues)
    return RunnerPanel(title, runner, input_widgets(inputs), output, gpu_picker(backend), Observable{Any}(nothing),
                       Observable(""), Observable(false), queues, nothing, false)
end

function release_model!(panel::RunnerPanel)
    queue = panel.queue
    panel.queue = nothing
    queue === nothing || !isopen(queue) || put!(queue, Unload(panel))
    return nothing
end

function Base.close(panel::RunnerPanel)
    (@atomicswap panel.closed = true) || release_model!(panel)
    return nothing
end

function device_target(picker::Dropdown, ::Session, ::Module)
    gpu = picker.value[]
    return isnothing(gpu) ? Mantle.selectdevice(nothing, Mantle.DeviceInfo[picker.options[][2:end]...]) : gpu.index
end

device_target(::Nothing, session::Session, ::Module) = Bonito.root_session(session)

function request_run!(session::Session, panel::RunnerPanel)
    ((@atomic panel.closed) || panel.busy[]) && return
    target = try
        device_target(panel.gpu, session, panel.runner)
    catch err
        panel.status[] = sprint(showerror, err)
        return
    end
    queue = get!(panel.queues, target) do
        Channel{RunnerEvent}(q -> run_models(q, target), Inf; spawn=target isa Int)
    end
    panel.queue = queue
    updates = Channel{Union{String,API.PartialText,InferenceResult}}(Inf)
    panel.busy[] = true
    panel.status[] = "Queued…"
    put!(queue, Run(panel, updates))
    @async show_updates!(panel, updates)
    return nothing
end

function Bonito.jsrender(session::Session, panel::RunnerPanel)
    run = demo_button("Run"; class="mantle-demo-run", disabled=panel.busy)
    on(session, run.value) do _
        request_run!(session, panel)
    end
    gpu_field = if panel.gpu === nothing
        ()
    else
        on(session, panel.gpu.value) do _
            release_model!(panel)
        end
        (field("GPU", panel.gpu),)
    end
    on(session.on_close) do _
        close(panel)
    end
    inputs = DOM.fieldset(values(panel.widgets)..., gpu_field...;
                          disabled=panel.busy, class="mantle-demo-inputs")
    status = DOM.p(panel.status; role="status", hidden=map(isempty, session, panel.status))
    controls = DOM.div(inputs, DOM.div(run, status; class="mantle-demo-actions"); class="mantle-demo-controls")
    return Bonito.jsrender(session, DOM.section(
        DOM.h2(panel.title), DOM.div(controls, DOM.div(panel.result; class="mantle-demo-result");
                                    class="mantle-demo-layout");
        class="mantle-demo-panel"))
end

mutable struct Models{T<:DeviceTarget}
    models::IdDict{RunnerPanel,Any}
    target::T
    device::Union{Nothing,Mantle.Device}
end

open_device(index::Int) = Mantle.Device(index)
open_device(session::Session) = Mantle.webgpudevice(session)

close_device(::Int, device) = nothing
close_device(::Session, ::Nothing) = nothing
close_device(::Session, device::Mantle.Device) = Mantle.retire!(device)

# A page's device keeps the memory its heaps grew to; give it back once no model is loaded.
function release_idle_device!(resident::Models{<:Session})
    isempty(resident.models) || return nothing
    close_device(resident.target, resident.device)
    resident.device = nothing
    return nothing
end
release_idle_device!(::Models{Int}) = nothing

function unload!(resident::Models, panel::RunnerPanel)
    model = pop!(resident.models, panel, nothing)
    model === nothing || Base.invokelatest(close, model)
    return nothing
end

function load_model!(resident::Models, event::Run, device)
    panel = event.panel
    return get!(resident.models, panel) do
        put!(event.updates, "Loading model and weights…")
        Base.invokelatest() do
            panel.runner.model(; device)
        end
    end
end

function handle!(resident::Models, event::Run)
    (; panel, updates) = event
    try
        (@atomic panel.closed) && return
        arguments = map(input_value, values(panel.widgets))
        if resident.device === nothing
            resident.device = open_device(resident.target)
        end
        device = resident.device
        model = load_model!(resident, event, device)
        (@atomic panel.closed) && return
        started = time()
        put!(updates, "Running…")
        output = Base.invokelatest(model, arguments...; progress=message -> begin
            put!(updates, message isa API.PartialText ? message : String(message))
            yield()
        end)
        put!(updates, InferenceResult(output, arguments, time() - started, Mantle.devicename(device)))
    catch err
        if !(err isa ArgumentError)
            @error "Runner failed" runner=panel.title exception=(err, catch_backtrace())
        end
        put!(updates, err isa ArgumentError ? err.msg : sprint(showerror, err))
    finally
        close(updates)
    end
    return nothing
end

show_update!(panel, message::String) = (panel.status[] = message)
show_update!(panel, partial::API.PartialText) = (panel.result[] = output_app(panel.output, partial.text, ()))

function show_update!(panel, result::InferenceResult)
    panel.result[] = output_app(panel.output, result.output, result.arguments)
    for (widget, input) in zip(values(panel.widgets), result.arguments)
        record_output!(widget, result.output, input)
    end
    panel.status[] = "Finished in $(round(result.duration; digits=2)) s on $(result.gpu)"
    return nothing
end

function show_updates!(panel, updates)
    try
        for update in updates
            (@atomic panel.closed) || show_update!(panel, update)
        end
    catch err
        @error "Could not display runner output" runner=panel.title exception=(err, catch_backtrace())
        (@atomic panel.closed) || (panel.status[] = sprint(showerror, err))
    finally
        panel.busy[] = false
    end
    return nothing
end

function handle!(resident::Models, event::Unload)
    try
        unload!(resident, event.panel)
        release_idle_device!(resident)
    catch err
        @error "Runner cleanup failed" runner=event.panel.title exception=(err, catch_backtrace())
    end
    return nothing
end

function run_models(queue, target)
    # Keep device creation, inference, and teardown on the worker's thread.
    current_task().sticky = true
    resident = Models(IdDict{RunnerPanel,Any}(), target, nothing)
    try
        for event in queue
            handle!(resident, event)
        end
    finally
        for panel in collect(keys(resident.models))
            handle!(resident, Unload(panel))
        end
        close_device(target, resident.device)
    end
    return nothing
end

include("launcher.jl")

serve(; host="127.0.0.1", port=8080) = Bonito.Server(playground(), host, port; proxy_url=".")

end # module
