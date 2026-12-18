// deno-fmt-ignore-file
// deno-lint-ignore-file
// This code was bundled using `deno bundle` and it's not recommended to edit it manually

function readDataURL(file) {
    return new Promise((resolve, reject)=>{
        const reader = new FileReader();
        reader.onload = ()=>resolve(reader.result);
        reader.onerror = ()=>reject(reader.error);
        reader.readAsDataURL(file);
    });
}
class MicrophoneInput {
    constructor(button, label, files, status){
        this.label = label;
        this.files = files;
        this.status = status;
        this.listeners = new AbortController();
        button.addEventListener("click", ()=>this.toggle(), {
            signal: this.listeners.signal
        });
    }
    async toggle() {
        if (this.recorder?.state === "recording") {
            this.recorder.stop();
            this.label.notify("Record microphone");
            return;
        }
        if (this.pending) return;
        this.pending = true;
        this.status.notify("");
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: true
            });
            if (this.listeners.signal.aborted) {
                this.stopTracks();
                return;
            }
            const recorder = new MediaRecorder(this.stream);
            this.recorder = recorder;
            const chunks = [];
            recorder.addEventListener("dataavailable", (event)=>chunks.push(event.data));
            recorder.addEventListener("stop", async ()=>{
                if (this.recorder === recorder) this.stopTracks();
                if (this.listeners.signal.aborted) return;
                try {
                    const data = await readDataURL(new Blob(chunks, {
                        type: recorder.mimeType
                    }));
                    if (!this.listeners.signal.aborted && this.recorder === recorder) this.files.notify([
                        data
                    ]);
                } catch (error) {
                    if (!this.listeners.signal.aborted) this.status.notify("Could not read the recording: " + error.message);
                }
            });
            recorder.start();
            this.label.notify("Stop recording");
        } catch (error) {
            this.stopTracks();
            if (!this.listeners.signal.aborted) this.status.notify("Microphone access failed: " + error.message);
        } finally{
            this.pending = false;
        }
    }
    stopTracks() {
        this.stream?.getTracks().forEach((track)=>track.stop());
        this.stream = undefined;
    }
    dispose() {
        this.listeners.abort();
        if (this.recorder?.state === "recording") this.recorder.stop();
        this.stopTracks();
    }
}
export { MicrophoneInput as MicrophoneInput };

