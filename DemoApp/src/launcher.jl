modality(::API.Text) = "Text"
modality(::API.Chat) = "Text"
modality(::API.Image) = "Image"
modality(::API.Audio) = "Audio"
modality(::API.Video) = "Video"
modality(::API.Points) = "Points"
modality(::API.Mask) = "Mask"
modality(::API.Mesh) = "3D"
modality(::API.Regions) = "Regions"
modality(::API.Embedding) = "Embedding"
modality(::API.Scalar) = nothing
modality(::API.Choice) = nothing
modality(::API.Toggle) = nothing
modality(port::Union{API.Many,API.Optional}) = modality(port.item)

modality_summary(port::API.Port) = modality(port)
modality_summary(port::API.Optional) = optional_modality(modality(port))
modality_summary(port::API.Many) =
    iszero(first(port.count)) ? optional_modality(modality(port)) : modality(port)
optional_modality(::Nothing) = nothing
optional_modality(label::String) = "$label (optional)"

struct RunnerCard{I,O}
    title::String
    runner::Module
    inputs::I
    output::O
    open::Button
end

function RunnerCard(runner::Module)
    title = replace(string(nameof(runner)), r"Runner$" => "")
    inputs = runner.inputs()
    output = runner.outputs()
    open = demo_button("Open"; class="mantle-demo-open", var"aria-label"="Open $title")
    return RunnerCard(title, runner, inputs, output, open)
end

function Bonito.jsrender(session::Session, card::RunnerCard)
    inputs = unique(filter(!isnothing, map(modality_summary, values(card.inputs))))
    output = modality_summary(card.output)
    return Bonito.jsrender(session, DOM.div(
        DOM.strong(card.title; class="mantle-demo-runner-name"),
        DOM.div(DOM.span(join(inputs, " + ")), DOM.span(" → "),
                DOM.span(output; class="mantle-demo-modality"); class="mantle-demo-flow"),
        card.open; class="mantle-demo-runner"))
end

function matches(card::RunnerCard, query, input, output)
    input === nothing || any(port -> modality(port) == input, values(card.inputs)) || return false
    output === nothing || modality(card.output) == output || return false
    words = lowercase(join((card.title, filter(!isnothing, map(modality, values(card.inputs)))...,
                            modality(card.output)), " "))
    return all(word -> occursin(word, words), split(lowercase(query)))
end

struct Launcher
    cards::Observable{Vector{RunnerCard}}
    query::Observable{String}
    input::Dropdown
    output::Dropdown
    status::Observable{String}
end

function Launcher()
    input = Dropdown(Union{Nothing,String}[nothing, "Text", "Image", "Audio", "Video", "Points"]; style=nothing,
                     option_to_string=x -> isnothing(x) ? "Any input" : x)
    output = Dropdown(Union{Nothing,String}[nothing, "Text", "Image", "Audio", "Video", "3D",
                                            "Mask", "Regions", "Embedding"]; style=nothing,
                      option_to_string=x -> isnothing(x) ? "Any output" : x)
    return Launcher(Observable(RunnerCard[]), Observable(""), input, output, Observable(""))
end

function Bonito.jsrender(session::Session, launcher::Launcher)
    query = launcher.query
    search = DOM.input(; type="search", value=query, placeholder="Find by name or modality",
        oninput=js"event => $(query).notify(event.currentTarget.value)")
    visible = map(session, launcher.cards, query, launcher.input.value, launcher.output.value) do cards, text, input, output
        filter(card -> matches(card, text, input, output), cards)
    end
    no_results = map(session, visible, launcher.status) do cards, status
        isempty(cards) && isempty(status) ? "No runners match these filters." : ""
    end
    status = map(session, launcher.status, no_results) do loading, empty_message
        isempty(loading) ? empty_message : loading
    end
    catalog = Bonito.KeyedList(visible; key=card -> Base.PkgId(card.runner).uuid)
    return Bonito.jsrender(session, DOM.div(
        DOM.div(field("Search runners", search), field("Input", launcher.input),
                field("Output", launcher.output); class="mantle-demo-filters"),
        DOM.div(DOM.p(status; role="status", hidden=map(isempty, session, status)), catalog;
                class="mantle-demo-catalog");
        class="mantle-demo-panel mantle-demo-launcher"))
end

mutable struct Playground{R,B}
    runners::R
    backend::B
    launcher::Launcher
    workspace::Workspace
    queues::Dict{DeviceTarget,Channel}
    closed::Bool
    panels::Dict{String,RunnerPanel}
    next_id::Int
end

function Playground(runners, backend)
    launcher = Launcher()
    layout = Workspace(Panel("launcher", launcher; label="Open a runner"))
    return Playground(runners, backend, launcher, layout, Dict{DeviceTarget,Channel}(), false,
                      Dict{String,RunnerPanel}(), 0)
end

function open_runner!(app::Playground, card::RunnerCard)
    app.closed && return
    panel = RunnerPanel(card.title, card.runner, card.inputs, card.output, app.backend, app.queues)
    app.next_id += 1
    id = "runner-$(app.next_id)"
    app.panels[id] = panel
    add_panel!(app.workspace, Panel(id, panel; label=card.title, closable=true))
    return nothing
end

function close_panel!(app::Playground, id)
    panel = pop!(app.panels, id, nothing)
    panel === nothing || close(panel)
    return nothing
end

function Base.close(app::Playground)
    app.closed = true
    for panel in values(app.panels)
        close(panel)
    end
    empty!(app.panels)
    foreach(close, values(app.queues))
    empty!(app.queues)
    return nothing
end

load_runner(runner::Module) = runner
load_runner(id::Base.PkgId) = Base.require(id)

function load_catalog!(session, app::Playground)
    failures = String[]
    for runner in app.runners
        app.closed && return
        app.launcher.status[] = "Reading $(length(app.launcher.cards[]) + length(failures) + 1) of $(length(app.runners)) runners…"
        try
            card = Base.invokelatest(RunnerCard, load_runner(runner))
            app.closed && return
            on(session, card.open.value) do _
                open_runner!(app, card)
            end
            app.launcher.cards[] = [app.launcher.cards[]; card]
        catch err
            push!(failures, string(runner))
            @error "Unable to read runner interface" runner exception=(err, catch_backtrace())
        end
        yield()
    end
    app.launcher.status[] = isempty(failures) ? "" : "Could not load: " * join(failures, ", ")
    return nothing
end

function Bonito.jsrender(session::Session, app::Playground)
    on(session, app.workspace.closed) do id
        close_panel!(app, id)
    end
    on(session.on_close) do _
        close(app)
    end
    @async load_catalog!(session, app)
    return Bonito.jsrender(session, DOM.main(
        DEMO_STYLES, DOM.h1("MantleToolbox"), app.workspace; class="mantle-demo"))
end

"""
    playground([runners]; backend=nothing)

Open the runner workspace. A Wasm session uses the browser's WebGPU adapter.
For a server session, pass `Mantle.WebGPUAPI()` to use the browser's adapter
or leave `backend` unset to choose among the server's devices.
"""
function playground(runners=nothing; backend::Union{Nothing,Mantle.WebGPUAPI}=nothing)
    return App(title="MantleToolbox") do session
        installed = isnothing(runners) ? API.discover() : runners
        isempty(installed) && return DOM.p("Install a MantleToolbox runner in this Julia project to get started.")
        use_webgpu = isdefined(Bonito, :WasmConnection) && Bonito.connection(session) isa Bonito.WasmConnection
        return Playground(installed, use_webgpu ? Mantle.WebGPUAPI() : backend)
    end
end
