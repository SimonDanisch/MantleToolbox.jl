# Check a built site in a hidden Electron window: every card runs its graph, and a text
# card replies to its sample question what Julia replied when the site was built.
#
#     julia --project=. DemoApp/web/test/page.jl SITE [DEMO...]
#
# Electron needs a display: on Linux without one, run it under `xvfb-run`.
module PageCheck

using ElectronCall, HTTP, JSON3, Mantle, Test
import Bonito  # loads Mantle's WebGPU extension, whose Electron arguments the window uses

"""Serve the files of `dir` to the page, from another origin than its own, with byte ranges."""
function servedir(dir)
    types = Dict(".js" => "text/javascript", ".mjs" => "text/javascript", ".wasm" => "application/wasm",
                 ".html" => "text/html", ".css" => "text/css", ".png" => "image/png", ".json" => "application/json")
    return HTTP.serve!("127.0.0.1", 0) do req
        path = joinpath(dir, lstrip(HTTP.URIs.unescapeuri(HTTP.URI(req.target).path), '/'))
        headers = ["Access-Control-Allow-Origin" => "*", "Access-Control-Allow-Headers" => "Range",
                   "Content-Type" => get(types, last(splitext(path)), "application/octet-stream")]
        req.method == "OPTIONS" && return HTTP.Response(204, headers, "")
        isfile(path) || return HTTP.Response(404, headers, "")
        bytes = read(path)
        range = match(r"^bytes=(\d+)-(\d+)$", HTTP.header(req, "Range"))
        range === nothing && return HTTP.Response(200, headers, bytes)
        from, to = parse.(Int, range.captures)
        push!(headers, "Content-Range" => "bytes $from-$to/$(length(bytes))")
        return HTTP.Response(206, headers, bytes[(from + 1):(to + 1)])
    end
end

"""
    checkpage(root; ids = nothing) -> Dict

Open the site served from `root` in a hidden Electron window, start the demo cards with
ids in `ids` (all by default) in turn, and return each one's status, the SHA-256 of its
painted canvas and its resources line. A segment card gets two clicks; an orbit card a
zoom and a drag after its first denoised frame, each with its view; a text card answers
its sample question, and its reply is returned.
"""
function checkpage(root; ids = nothing)
    server = servedir(root)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args = ext.electron_args(nothing))
    try
        win = ElectronCall.Window(app, "http://127.0.0.1:$(HTTP.port(server))/index.html"; width = 1000, height = 900, show = false)
        selected = JSON3.write(ids)
        return ElectronCall.@js win """
        (async () => {
            const selected = $selected;
            const wait = async (check, what, ms = 240000) => {
                const deadline = Date.now() + ms;
                while (!check()) {
                    if (Date.now() > deadline) throw new Error(what());
                    await new Promise(r => setTimeout(r, 20));
                }
            };
            const sha = async bytes => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), b => b.toString(16).padStart(2, "0")).join("");
            const shown = card => { const c = card.querySelector("canvas"); return c.getContext("2d").getImageData(0, 0, c.width, c.height).data; };
            const results = {};
            for (const card of document.querySelectorAll(".demo[data-graph]")) {
                if (selected && !selected.includes(card.id)) continue;
                const status = () => card.querySelector("[role=status]").textContent;
                const toggle = card.querySelector("[data-toggle]");
                await wait(() => !toggle.disabled || /^This browser/.test(status()), status);
                toggle.click();
                const result = { kind: card.dataset.kind, resources: card.querySelector(".resources").textContent };
                if (card.dataset.kind === "orbit") {
                    const surface = card.querySelector(".image");
                    const frames = [];
                    const settle = async () => {
                        await wait(() => /denoised|^Failed/.test(status()), status, 600000);
                        frames.push({ status: status(), digest: await sha(shown(card)), view: Array.from(card.camera.view()) });
                    };
                    await settle();
                    surface.dispatchEvent(new WheelEvent("wheel", { deltaY: -150, bubbles: true, cancelable: true }));
                    await wait(() => !/denoised/.test(status()), status);
                    await settle();
                    const rect = surface.getBoundingClientRect(), x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
                    const pointer = (type, dx) => surface.dispatchEvent(new PointerEvent(type, { pointerId: 1, pointerType: "mouse", button: 0, clientX: x + dx, clientY: y, bubbles: true }));
                    pointer("pointerdown", 0);
                    for (const dx of [20, 40, 60]) pointer("pointermove", dx);
                    pointer("pointerup", 60);
                    await wait(() => !/denoised/.test(status()), status, 10000);
                    await settle();
                    result.frames = frames;
                } else if (card.dataset.kind === "text") {
                    await wait(() => / tokens in |^Failed|^The question/.test(status()), status, 900000);
                    result.reply = card.querySelector("[data-text-output]").textContent;
                } else {
                    await wait(() => /^Ran in|^Encoded|^Failed|^This browser/.test(status()), status);
                    let bytes = null;
                    if (card.dataset.kind === "segment" && /^Encoded/.test(status())) {
                        // Two clicks, the second one excluding. Each waits for its decode to start, then to end.
                        const poster = card.querySelector("img");
                        for (const [u, v, shift] of [[0.53, 0.5, false], [0.3, 0.35, true]]) {
                            const rect = poster.getBoundingClientRect();
                            poster.dispatchEvent(new MouseEvent("click", { clientX: rect.left + u * rect.width, clientY: rect.top + v * rect.height, shiftKey: shift, bubbles: true }));
                            await wait(() => /^Decoding|^Failed/.test(status()), status);
                            await wait(() => /^Decoded|^Failed/.test(status()), status);
                        }
                        bytes = card.overlay;
                        result.points = card.points;
                    } else {
                        bytes = shown(card);
                    }
                    result.digest = await sha(bytes);
                }
                result.status = status();
                results[card.id] = result;
            }
            return results;
        })()
        """
    finally
        close(app)
        close(server)
    end
end

"""The status a card of `kind` ends with when its run went right."""
finished(kind) = finished(Val(Symbol(kind)))
finished(::Val{:image}) = r"^Ran in"
finished(::Val{:segment}) = r"^Decoded"
finished(::Val{:orbit}) = r"denoised"
finished(::Val{:text}) = r" tokens in "

"""
    check(root; ids = nothing)

Test the cards of the site at `root` (see [`checkpage`](@ref)): each ends in the status of
a finished run, an orbit card after each camera move too, and a text card's reply is the
sample reply its export holds.
"""
function check(root; ids = nothing)
    results = checkpage(root; ids)
    @testset "Demo page $root" begin
        ids === nothing || @test sort(collect(String.(keys(results)))) == sort(ids)
        for (id, r) in results
            @testset "$id" begin
                @test occursin(finished(r.kind), r.status)
                if r.kind == "orbit"
                    @test all(f -> occursin(finished(r.kind), f.status), r.frames)
                    # The zoom and the drag each moved the camera.
                    @test allunique(Tuple.(f.view for f in r.frames))
                elseif r.kind == "text"
                    @test r.reply == JSON3.read(read(joinpath(root, String(id), "sample.json"))).reply
                end
            end
        end
    end
    return results
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    PageCheck.check(ARGS[1]; ids = length(ARGS) > 1 ? ARGS[2:end] : nothing)
end
