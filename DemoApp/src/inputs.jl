const API = RunnerAPI
const Uploads = ES6Module(joinpath(@__DIR__, "javascript", "Uploads.js"))
const Microphone = ES6Module(joinpath(@__DIR__, "javascript", "Microphone.js"))

field(label, body...) = DOM.label(DOM.span(label), body...; class="mantle-demo-field")
record_output!(widget, output, input) = nothing

struct ValueInput{P,V}
    port::P
    value::V
end

input_app(port::API.Text) = ValueInput(port, Observable(""))
input_app(port::API.Optional{API.Text}) = ValueInput(port, Observable(""))
input_app(port::API.Scalar) = ValueInput(port, Observable(port.default))
function input_app(port::API.Choice)
    values = API.choicevalues(port)
    return ValueInput(port, Dropdown(values; style=nothing, index=findfirst(==(port.default), values)))
end
input_app(port::API.Toggle) = ValueInput(port, Observable(port.default))

input_value(widget::ValueInput) = widget.value[]
input_value(widget::ValueInput{<:API.Choice}) = widget.value.value[]

function input_value(widget::ValueInput{API.Optional{API.Text}})
    value = widget.value[]
    return isempty(strip(value)) ? nothing : value
end

function input_value(widget::ValueInput{<:API.Scalar})
    value = widget.value[]
    first(widget.port.values) <= value <= last(widget.port.values) ||
        throw(ArgumentError("$(widget.port.label) is out of range"))
    return value
end

function text_control(value)
    return DOM.textarea(value[]; rows=5, value,
                        oninput=js"event => $(value).notify(event.currentTarget.value)")
end

function Bonito.jsrender(session::Session, widget::ValueInput{API.Text})
    return Bonito.jsrender(session, field(widget.port.label, text_control(widget.value)))
end

function Bonito.jsrender(session::Session, widget::ValueInput{API.Optional{API.Text}})
    return Bonito.jsrender(session, field(widget.port.item.label, text_control(widget.value)))
end

function Bonito.jsrender(session::Session, widget::ValueInput{<:API.Scalar})
    (; port, value) = widget
    node = DOM.input(; type="number", min=first(port.values), max=last(port.values),
                     step=step(port.values), value,
                     onchange=js"event => { if (event.currentTarget.validity.valid && event.currentTarget.value) $(value).notify(event.currentTarget.valueAsNumber); }")
    return Bonito.jsrender(session, field(port.label, node))
end

function Bonito.jsrender(session::Session, widget::ValueInput{<:API.Choice})
    return Bonito.jsrender(session, field(widget.port.label, widget.value))
end

function Bonito.jsrender(session::Session, widget::ValueInput{API.Toggle})
    value = widget.value
    node = DOM.input(; type="checkbox", checked=value,
                     onchange=js"event => $(value).notify(event.currentTarget.checked)")
    return Bonito.jsrender(session, DOM.label(node, " ", widget.port.label))
end

struct ChatBubble
    index::Int
    message::API.Message
end

function Bonito.jsrender(session::Session, bubble::ChatBubble)
    message = bubble.message
    speaker = message.role == "user" ? "You" : "Assistant"
    node = DOM.div(DOM.strong(speaker), DOM.p(message.content; class="mantle-demo-message"))
    return Bonito.jsrender(session, node)
end

struct ChatInput
    port::API.Chat
    history::Observable{Vector{ChatBubble}}
    message::Observable{String}
end

input_app(port::API.Chat) = ChatInput(port, Observable(ChatBubble[]), Observable(""))

function Bonito.jsrender(session::Session, widget::ChatInput)
    history = Bonito.KeyedList(widget.history; key=bubble -> bubble.index)
    clear = demo_button("New chat")
    on(session, clear.value) do _
        empty_chat!(widget)
    end
    return Bonito.jsrender(session, DOM.div(
        DOM.div(history; class="mantle-demo-history", role="log"),
        field(widget.port.label, text_control(widget.message)), clear))
end

function empty_chat!(widget::ChatInput)
    widget.history[] = ChatBubble[]
    widget.message[] = ""
    return nothing
end

function input_value(widget::ChatInput)
    text = strip(widget.message[])
    isempty(text) && throw(ArgumentError("Write a message first"))
    return API.Message[getfield.(widget.history[], :message); (; role="user", content=String(text))]
end

function record_output!(widget::ChatInput, output::AbstractString, input)
    history = widget.history[]
    length(input) == length(history) + 1 || return
    all(i -> history[i].message == input[i], eachindex(history)) || return
    user = ChatBubble(length(input), last(input))
    assistant = ChatBubble(length(input) + 1, (; role="assistant", content=String(output)))
    widget.history[] = [history; user; assistant]
    strip(widget.message[]) == user.message.content && (widget.message[] = "")
    return nothing
end

struct UploadInput{P}
    port::P
    label::String
    accept::String
    count::UnitRange{Int}
    files::Observable{Vector{String}}
    status::Observable{String}
end

UploadInput(port, label, accept, count) =
    UploadInput(port, label, accept, count, Observable(String[]), Observable(""))

input_app(port::API.Image) = UploadInput(port, port.label, "image/*", 1:1)
input_app(port::API.Many{API.Image}) = UploadInput(port, port.item.label, "image/*", port.count)
input_app(port::API.Audio) = UploadInput(port, port.label, "audio/*,video/*", 1:1)
input_app(port::API.Video) = UploadInput(port, port.label, "video/*", 1:1)

function upload_control(session, widget::UploadInput)
    (; accept, count, files, status) = widget
    upload = DOM.input(; type="file", accept, multiple=last(count) > 1)
    behavior = js"""
        $(Uploads).then(module => {
            const upload = new module.UploadInput($(upload), $(files), $(status), $(last(count)));
            Bonito.Sessions.on_free($(session.id), () => upload.dispose());
        })
    """
    return DOM.div(upload, DOM.p(status; role="status", hidden=map(isempty, session, status)), behavior)
end

function first_source(session, widget::UploadInput)
    return map(session, widget.files) do files
        isempty(files) ? "" : first(files)
    end
end

function Bonito.jsrender(session::Session, widget::UploadInput{API.Image})
    return Bonito.jsrender(session, field(widget.label, upload_control(session, widget)))
end

function Bonito.jsrender(session::Session, widget::UploadInput{API.Many{API.Image}})
    previews = map(session, widget.files) do files
        DOM.div([DOM.img(; src, alt="Reference $i") for (i, src) in enumerate(files)]...;
                class="mantle-demo-previews")
    end
    return Bonito.jsrender(session, field(widget.label, upload_control(session, widget), previews))
end

function Bonito.jsrender(session::Session, widget::UploadInput{API.Audio})
    button_text = Observable("Record microphone")
    button = DOM.button(button_text; type="button", class="mantle-demo-button")
    source = first_source(session, widget)
    preview = DOM.audio(; src=source, controls=true, hidden=map(isempty, session, source))
    behavior = js"""
        $(Microphone).then(module => {
            const mic = new module.MicrophoneInput($(button), $(button_text), $(widget.files), $(widget.status));
            Bonito.Sessions.on_free($(session.id), () => mic.dispose());
        })
    """
    return Bonito.jsrender(session, DOM.div(
        field(widget.label, upload_control(session, widget)), button, preview, behavior;
        class="mantle-demo-inputs"))
end

function Bonito.jsrender(session::Session, widget::UploadInput{API.Video})
    return Bonito.jsrender(session, field(widget.label, upload_control(session, widget)))
end

function upload_values(widget::UploadInput)
    files = widget.files[]
    length(files) in widget.count ||
        throw(ArgumentError("Select $(widget.label) (allowed count $(widget.count))"))
    return files
end

file_bytes(data) = base64decode(last(split(data, ','; limit=2)))
png_data(data) = PNGFiles.load(IOBuffer(file_bytes(data)))

input_value(widget::UploadInput{API.Image}) = png_data(only(upload_values(widget)))
input_value(widget::UploadInput{API.Many{API.Image}}) = png_data.(upload_values(widget))
input_value(widget::UploadInput{API.Audio}) = file_bytes(only(upload_values(widget)))
input_value(widget::UploadInput{API.Video}) = read_clip(file_bytes(only(upload_values(widget))))

struct PointInput
    image::UploadInput{API.Image}
    points::Observable{Vector{API.PromptPoint}}
end

input_app(::API.Points, image::UploadInput{API.Image}) = PointInput(image, Observable(API.PromptPoint[]))
input_value(widget::PointInput) = widget.points[]

function add_point!(widget::PointInput, row, column, include)
    widget.points[] = [widget.points[]; (; row, column, include)]
    return nothing
end

function Bonito.jsrender(session::Session, widget::PointInput)
    source = first_source(session, widget.image)
    exclude = Observable(false)
    click = Observable(Float64[])
    undo = demo_button("Undo point")
    clear = demo_button("Clear points")
    on(session, click) do coordinates
        row, column, shift = coordinates
        add_point!(widget, row, column, !exclude[] && iszero(shift))
    end
    on(session, source) do _
        widget.points[] = API.PromptPoint[]
    end
    on(session, clear.value) do _
        widget.points[] = API.PromptPoint[]
    end
    on(session, undo.value) do _
        isempty(widget.points[]) || (widget.points[] = widget.points[][1:end-1])
    end
    markers = map(session, widget.points) do points
        DOM.div([DOM.span(; style=Styles("left" => "$(100p.column)%", "top" => "$(100p.row)%"),
                           class=p.include ? "mantle-demo-point" : "mantle-demo-point mantle-demo-excluded")
                 for p in points]...; class="mantle-demo-markers")
    end
    image = DOM.img(; src=source, hidden=map(isempty, session, source), alt="Image to segment",
                    class="mantle-demo-segmentation",
                    onclick=js"""event => {
                        const box = event.currentTarget.getBoundingClientRect();
                        $(click).notify([(event.clientY - box.top) / box.height,
                                         (event.clientX - box.left) / box.width, Number(event.shiftKey)]);
                    }""")
    box = DOM.input(; type="checkbox", checked=exclude,
                    onchange=js"event => $(exclude).notify(event.currentTarget.checked)")
    actions = DOM.div(DOM.label(box, " Exclude"), undo, clear; class="mantle-demo-actions")
    return Bonito.jsrender(session, DOM.div(
        DOM.div(image, markers; class="mantle-demo-stage"),
        DOM.p("Click the image to add points."), actions; class="mantle-demo-inputs"))
end
