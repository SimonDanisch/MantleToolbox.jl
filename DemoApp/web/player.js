// The page's demos: each card runs the graph exported to its folder with graph.js.
// A card's frame is its image drawn at the size the graph was exported for. Start
// loads the graph and Stop closes it; one demo holds the GPU at a time. How a
// card drives its graph depends on its kind (see `kinds`).

const { loadGraph } = await import(new URL("graph.js", document.baseURI));

let active = null;

function showStatus(card, message, busy = false) {
    card.querySelector("[role=status]").textContent = message;
    card.querySelector(".spinner").hidden = !busy;
}

function setRunning(card, running) {
    const toggle = card.querySelector("[data-toggle]");
    toggle.textContent = running ? "Stop" : "Start";
    toggle.dataset.running = String(running);
}

const frameSize = card => [Number(card.dataset.width), Number(card.dataset.height)];

// `image` contained in the card's frame, centred on black, as RGBA bytes: the
// layout of a canvas's ImageData, which is the graph's input layout too.
function drawFrame(card, image) {
    const [width, height] = frameSize(card);
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    const sw = image.naturalWidth ?? image.width, sh = image.naturalHeight ?? image.height;
    const scale = Math.min(width / sw, height / sh);
    const w = Math.round(sw * scale), h = Math.round(sh * scale);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(image, Math.floor((width - w) / 2), Math.floor((height - h) / 2), w, h);
    return canvas;
}

function frameBytes(canvas) {
    return new Uint8Array(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data.buffer);
}

function paint(canvas, bytes, width, height) {
    canvas.width = width;
    canvas.height = height;
    const pixels = new Uint8ClampedArray(bytes.buffer, bytes.byteOffset, width * height * 4);
    canvas.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
}

// The card's frame: the sample it shows, until the visitor picks an image.
async function frame(card) {
    if (!card.frame) {
        const poster = card.querySelector("img");
        await poster.decode();
        card.frame = frameBytes(drawFrame(card, poster));
    }
    return card.frame;
}

// An image card runs its graph on the frame and shows `pixels` in its place.
const image = {
    showOutput(card, output) {
        card.querySelector("canvas").hidden = !output;
        card.querySelector("img").hidden = output;
        const compare = card.querySelector("[data-compare]");
        compare.hidden = !card.ran;
        compare.textContent = output ? "Show input" : "Show output";
    },
    async run(card, graph) {
        const [width, height] = frameSize(card);
        const start = performance.now();
        graph.run({ image: await frame(card) });
        const pixels = await graph.fetch("pixels");
        const ms = performance.now() - start;
        card.ran = true;
        paint(card.querySelector("canvas"), pixels, width, height);
        this.showOutput(card, true);
        showStatus(card, `Ran in ${ms.toFixed(0)} ms on ${width} × ${height} pixels`);
    },
    reset(card) {
        card.ran = false;
        this.showOutput(card, false);
    },
    setup(card) {
        card.querySelector("[data-compare]").addEventListener("click", () =>
            this.showOutput(card, card.querySelector("canvas").hidden));
    },
};

// A segmentation card encodes the frame when it starts or gets a new image, and
// decodes the visitor's points on each click, showing the graph's `overlay`.
const segment = {
    maxPoints: 4,
    async run(card, graph) {
        card.points = [];
        const start = performance.now();
        graph.run({ image: await frame(card), encode: new Int32Array([1]), count: new Int32Array([0]) });
        await graph.finish();
        this.paint(card, null);
        showStatus(card, `Encoded in ${(performance.now() - start).toFixed(0)} ms. Click the image to select an object.`);
    },
    async decode(card, graph) {
        if (card.points.length === 0) {
            this.paint(card, null);
            showStatus(card, "Click the image to select an object.");
            return;
        }
        const points = new Float32Array(2 * this.maxPoints), labels = new Int32Array(this.maxPoints);
        card.points.forEach(({ x, y, label }, i) => {
            points[2 * i] = x;
            points[2 * i + 1] = y;
            labels[i] = label;
        });
        const proposal = Number(card.querySelector("[data-mask]").value);
        showStatus(card, "Decoding", true);
        const start = performance.now();
        graph.run({ points, labels, count: new Int32Array([card.points.length]), proposal: new Int32Array([proposal]),
                    encode: new Int32Array([0]) });
        const overlay = await graph.fetch("overlay");
        const scores = await graph.fetch("scores");
        card.overlay = overlay;
        this.paint(card, overlay);
        const shown = proposal === 0 ? scores.indexOf(Math.max(...scores)) : proposal - 1;
        showStatus(card, `Decoded in ${(performance.now() - start).toFixed(0)} ms · mask ${shown + 1} of 3, predicted IoU ${scores[shown].toFixed(2)}`);
    },
    paint(card, overlay) {
        const canvas = card.querySelector("canvas");
        const [width, height] = frameSize(card);
        if (overlay) paint(canvas, overlay, width, height);
        else {
            canvas.width = width;
            canvas.height = height;
        }
        const ctx = canvas.getContext("2d");
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#10271e";
        for (const { x, y, label } of card.points ?? []) {
            ctx.beginPath();
            ctx.arc(x * width, y * height, 5, 0, 2 * Math.PI);
            ctx.fillStyle = label ? "#fff" : "#ff9e96";
            ctx.fill();
            ctx.stroke();
        }
        canvas.hidden = false;
        card.querySelector("[data-undo-point]").disabled = card.querySelector("[data-clear-points]").disabled =
            !(card.points?.length);
    },
    reset(card) {
        card.points = [];
        card.querySelector("canvas").hidden = true;
    },
    setup(card) {
        const poster = card.querySelector("img");
        const decode = () => {
            if (active?.card !== card || !active.graph) return;
            const graph = active.graph;
            this.decode(card, graph).catch(error => showStatus(card, `Failed: ${error.message}`));
        };
        poster.addEventListener("click", event => {
            if (active?.card !== card || !active.graph) return;
            const rect = poster.getBoundingClientRect();
            const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
            if (card.points.length === this.maxPoints) {
                showStatus(card, `Up to ${this.maxPoints} points. Undo or clear a point to add another.`);
                return;
            }
            const exclude = card.querySelector("[data-negative-point]").checked || event.shiftKey;
            card.points.push({ x, y, label: exclude ? 0 : 1 });
            decode();
        });
        card.querySelector("[data-undo-point]").addEventListener("click", () => { card.points.pop(); decode(); });
        card.querySelector("[data-clear-points]").addEventListener("click", () => { card.points = []; decode(); });
        card.querySelector("[data-mask]").addEventListener("change", decode);
    },
};

// The camera of an orbit card: drag to orbit, right-drag or Shift-drag to pan,
// scroll or pinch to zoom, double-click to go back to the first view. Each move
// counts up `revision`; `view()` is the graph's `view` input, eye, target and up.
// Paths start in no medium, so the eye stays out of the box `outside` around the
// scene's media, and zoom stays within a range around the first view's distance.
function orbitCamera(card, { eye, target, up, fov, outside }) {
    const surface = card.querySelector(".image");
    const pointers = new Map();
    const dx = eye[0] - target[0], dy = eye[1] - target[1], dz = eye[2] - target[2];
    const initial = { target, distance: Math.hypot(dx, dy, dz), yaw: Math.atan2(dx, -dy), pitch: Math.atan2(dz, Math.hypot(dx, dy)) };
    const near = initial.distance / 20, far = initial.distance * 5;
    const halfFov = Math.tan(fov * Math.PI / 360);
    const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
    const basis = ({ yaw, pitch }) => {
        const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
        return [[cy, sy, 0], [-sy * sp, cy * sp, cp], [sy * cp, -cy * cp, sp]];
    };
    const camera = { pose: initial, revision: 0, changedAt: -Infinity };
    const setPose = pose => {
        camera.pose = pose;
        camera.revision++;
        camera.changedAt = performance.now();
    };
    function move(x, y, pan, zoom = 1) {
        const { pose } = camera, height = surface.clientHeight;
        const distance = clamp(pose.distance * zoom, near, far);
        const yaw = pose.yaw - (pan ? 0 : 2 * Math.PI * x / height);
        const pitch = clamp(pose.pitch + (pan ? 0 : Math.PI * y / height), -1.48, 1.48);
        let center = pose.target;
        if (pan && (x || y)) {
            const [right, upward] = basis(pose);
            const scale = 2 * pose.distance * halfFov / height;
            center = center.map((v, i) => v + scale * (y * upward[i] - x * right[i]));
        }
        if (center === pose.target && distance === pose.distance && yaw === pose.yaw && pitch === pose.pitch) return;
        const next = { target: center, yaw, pitch, distance };
        if (outside) {
            const back = basis(next)[2];
            const at = center.map((v, i) => v + distance * back[i]);
            if (at.every((v, i) => outside[0][i] <= v && v <= outside[1][i])) return;
        }
        setPose(next);
    }
    const resetPose = () => { if (camera.pose !== initial) setPose(initial); };
    camera.reset = resetPose;
    surface.addEventListener("dblclick", resetPose);
    surface.addEventListener("contextmenu", e => e.preventDefault());
    surface.addEventListener("wheel", e => {
        if (active?.card !== card) return;
        e.preventDefault();
        const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? surface.clientHeight : 1;
        move(0, 0, false, Math.exp(e.deltaY * scale * 0.0015));
    }, { passive: false });
    surface.addEventListener("pointerdown", e => {
        if (active?.card !== card || (e.button !== 0 && e.button !== 2)) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.button === 2 });
        surface.setPointerCapture(e.pointerId);
        surface.classList.add("camera-dragging");
    });
    surface.addEventListener("pointermove", e => {
        const before = pointers.get(e.pointerId);
        if (!before) return;
        const current = { ...before, x: e.clientX, y: e.clientY };
        pointers.set(e.pointerId, current);
        const x = current.x - before.x, y = current.y - before.y;
        if (pointers.size > 1 && e.pointerType === "touch") {
            const [, other] = [...pointers].find(([id]) => id !== e.pointerId);
            const separation = p => Math.max(1, Math.hypot(p.x - other.x, p.y - other.y));
            move(x / 2, y / 2, true, separation(before) / separation(current));
        } else {
            move(x, y, before.pan || e.shiftKey);
        }
    });
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
        surface.addEventListener(name, e => {
            pointers.delete(e.pointerId);
            if (!pointers.size) surface.classList.remove("camera-dragging");
        });
    }
    camera.view = () => {
        const { pose } = camera;
        const back = basis(pose)[2];
        return new Float32Array([...pose.target.map((v, i) => v + pose.distance * back[i]), ...pose.target, ...up]);
    };
    camera.settled = () => performance.now() - camera.changedAt >= 160;
    return camera;
}

// An orbit card renders a sample per run and shows the average so far. A camera
// move starts the average over, and the runs that follow show it denoised at
// 4, 16, 64 and 256 samples, after which the card waits for the next move.
const orbit = {
    denoiseAt: [4, 16, 64, 256],
    async run(card, graph) {
        const session = active, camera = card.camera;
        const canvas = card.querySelector("canvas"), [width, height] = frameSize(card);
        // `next` indexes the denoise to come: all are done when it reaches the end.
        let revision = null, samples = 0, next = 0;
        card.querySelector("[data-camera-reset]").disabled = false;
        card.querySelector(".image").classList.add("camera-active");
        while (active === session) {
            const moved = camera.revision !== revision;
            if (!moved && next === this.denoiseAt.length) {
                await new Promise(resolve => setTimeout(resolve, 50));
                continue;
            }
            if (moved) {
                revision = camera.revision;
                samples = next = 0;
            }
            const denoise = camera.settled() && samples + 1 >= this.denoiseAt[next];
            const inputs = { reset: new Int32Array([moved]), denoise: new Int32Array([denoise]) };
            if (moved) inputs.view = camera.view();
            const start = performance.now();
            graph.run(inputs);
            samples++;
            // Until the first denoise, every sample is shown.
            if (moved || denoise || next === 0) {
                const pixels = await graph.fetch("pixels");
                if (active !== session) return;
                paint(canvas, pixels, width, height);
                canvas.hidden = false;
                card.querySelector("img").hidden = true;
                showStatus(card, `${samples} sample${samples === 1 ? "" : "s"} per pixel${denoise ? ", denoised" : ""} · ${(performance.now() - start).toFixed(0)} ms`);
            } else {
                await graph.finish();
            }
            if (denoise) next++;
        }
    },
    reset(card) {},
    setup(card) {
        card.camera = orbitCamera(card, JSON.parse(card.dataset.options));
        card.querySelector("[data-camera-reset]").addEventListener("click", () => card.camera.reset());
    },
    stop(card) {
        card.querySelector("[data-camera-reset]").disabled = true;
        card.querySelector(".image").classList.remove("camera-active", "camera-dragging");
    },
};

// The bytes of a file of the site, inflated if it is gzipped (a server may have inflated it already).
async function fetchBytes(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
    const inflated = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(inflated).arrayBuffer());
}

// Julia's tokenizer (tokenizer.jl), compiled to WebAssembly with Whisk and loaded
// with the checkpoint's `tokenizer.json` at `tables`: a question to the token ids of
// its chat prompt, and token ids back to text.
async function loadTokenizer(tables) {
    const { instantiate } = await import(new URL("tokenizer/whisk.mjs", document.baseURI));
    const [wasm, json] = await Promise.all([fetchBytes(new URL("tokenizer/tokenizer.wasm.gz", document.baseURI)),
                                            fetchBytes(tables)]);
    const julia = await instantiate(wasm);
    const x = julia.exports;
    const call = (f, bytes) => {
        const at = x.malloc(BigInt(bytes.length));
        new Uint8Array(julia.memory.buffer, Number(at), bytes.length).set(bytes);
        try { return Number(f(at, BigInt(bytes.length))); } finally { x.free(at); }
    };
    call(x.tokenizer_load, json);
    return {
        prompt(question) {
            const n = call(x.tokenizer_prompt, new TextEncoder().encode(question));
            return new Int32Array(julia.memory.buffer, Number(x.tokenizer_ids()), n).slice();
        },
        decode(ids) {
            const at = x.malloc(BigInt(ids.byteLength));
            new Int32Array(julia.memory.buffer, Number(at), ids.length).set(ids);
            try {
                const n = Number(x.tokenizer_decode(at, BigInt(ids.length)));
                return new TextDecoder().decode(new Uint8Array(julia.memory.buffer, Number(x.tokenizer_text()), n));
            } finally { x.free(at); }
        },
    };
}

// A text card answers the question in its box. A run with `reset` reads the
// prompt and decodes the first tokens; each further run decodes more, and the
// card shows the reply as it grows, until the graph's `running` drops.
const text = {
    async run(card, graph) {
        card.tokenizer ??= await loadTokenizer(new URL("tokenizer.json.gz", new URL(card.dataset.graph, document.baseURI)));
        card.querySelector("[data-ask]").disabled = false;
        await this.ask(card, graph);
    },
    async ask(card, graph) {
        const session = active, button = card.querySelector("[data-ask]");
        const output = card.querySelector("[data-text-output]");
        const ids = card.tokenizer.prompt(card.querySelector("[data-question]").value);
        const capacity = graph.inputs.find(slot => slot.name === "tokens").dims[0];
        if (ids.length >= capacity) {
            showStatus(card, `The question takes ${ids.length} tokens; the context holds ${capacity}.`);
            return;
        }
        const tokens = new Int32Array(capacity);
        tokens.set(ids);
        button.disabled = true;
        delete output.dataset.sample;
        output.textContent = "";
        showStatus(card, "Reading the question", true);
        const start = performance.now();
        let first = null, running = true, count = 0;
        graph.run({ tokens, count: new Int32Array([ids.length]), reset: new Int32Array([1]) });
        while (running && active === session) {
            const [state, position, predictions] = await Promise.all(
                ["running", "position", "predictions"].map(name => graph.fetch(name)));
            if (active !== session) return;
            running = state[0] !== 0;
            if (running) graph.run({ reset: new Int32Array([0]) });
            first ??= performance.now();
            const reply = predictions.subarray(ids.length - 1, position[0]);
            count = reply.length;
            output.textContent = card.tokenizer.decode(reply);
            const rate = count > 1 ? ` · ${((count - 1) / ((performance.now() - first) / 1000)).toFixed(1)} tokens/s` : "";
            showStatus(card, `${count} tokens${rate}`, running);
        }
        button.disabled = false;
        showStatus(card, `${count} tokens in ${((performance.now() - start) / 1000).toFixed(1)} s, ${((first - start)).toFixed(0)} ms to the first`);
    },
    reset(card) {},
    setup(card) {
        card.querySelector("[data-ask]").addEventListener("click", () => {
            if (active?.card !== card || !active.graph) return;
            this.ask(card, active.graph).catch(error => showStatus(card, `Failed: ${error.message}`));
        });
    },
    stop(card) {
        card.querySelector("[data-ask]").disabled = true;
    },
};

const kinds = { image, segment, orbit, text };

async function start(card) {
    await stop();
    const session = active = { card, graph: null };
    const kind = kinds[card.dataset.kind];
    setRunning(card, true);
    showStatus(card, "Loading", true);
    try {
        const graph = await loadGraph(card.dataset.graph, {
            onProgress: ({ loaded, total }) => showStatus(card, `Loading weights ${loaded} / ${total}`, true),
            files: JSON.parse(card.dataset.options).files,
        });
        if (active !== session) return graph.close();
        session.graph = graph;
        showStatus(card, "Running", true);
        await kind.run(card, graph);
    } catch (error) {
        console.error(error);
        if (active === session) {
            await stop();
            showStatus(card, `Failed: ${error.message}`);
        }
    }
}

async function stop() {
    const session = active;
    if (session === null) return;
    active = null;
    session.graph?.close();
    kinds[session.card.dataset.kind].stop?.(session.card);
    setRunning(session.card, false);
    showStatus(session.card, "Stopped");
}

for (const card of document.querySelectorAll(".demo[data-graph]")) {
    const toggle = card.querySelector("[data-toggle]");
    if (!navigator.gpu) {
        showStatus(card, "This browser has no WebGPU.");
        continue;
    }
    const kind = kinds[card.dataset.kind];
    kind.setup(card);
    toggle.addEventListener("click", () => active?.card === card ? stop() : start(card));
    card.querySelector("input[type=file]")?.addEventListener("change", async event => {
        const file = event.target.files[0];
        if (!file) return;
        const canvas = drawFrame(card, await createImageBitmap(file));
        card.frame = frameBytes(canvas);
        const poster = card.querySelector("img");
        URL.revokeObjectURL(poster.dataset.objectUrl ?? "");
        poster.src = poster.dataset.objectUrl = URL.createObjectURL(await canvas.convertToBlob());
        kind.reset(card);
        if (active?.card === card && active.graph) {
            showStatus(card, "Running", true);
            kind.run(card, active.graph).catch(error => showStatus(card, `Failed: ${error.message}`));
        }
    });
    toggle.disabled = false;
}
