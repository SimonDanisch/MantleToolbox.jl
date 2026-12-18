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
async function readImage(file) {
    const bitmap = await createImageBitmap(file);
    try {
        const canvas = document.createElement("canvas");
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        canvas.getContext("2d").drawImage(bitmap, 0, 0);
        return canvas.toDataURL("image/png");
    } finally{
        bitmap.close();
    }
}
class UploadInput {
    constructor(element, files, status, limit){
        this.element = element;
        this.files = files;
        this.status = status;
        this.limit = limit;
        this.read = element.accept === "image/*" ? readImage : readDataURL;
        this.revision = 0;
        this.listeners = new AbortController();
        element.addEventListener("change", ()=>this.update(), {
            signal: this.listeners.signal
        });
    }
    async update() {
        const revision = ++this.revision;
        const selected = Array.from(this.element.files);
        this.files.notify([]);
        this.status.notify("");
        if (selected.length > this.limit) {
            this.status.notify("Choose up to " + this.limit + " files.");
            this.element.value = "";
            return;
        }
        if (selected.length === 0) return;
        try {
            const data = await Promise.all(selected.map(this.read));
            if (revision === this.revision) {
                this.files.notify(data);
                this.status.notify(data.length + (data.length === 1 ? " file ready" : " files ready"));
            }
        } catch (error) {
            if (revision === this.revision) this.status.notify("Could not read the file: " + error.message);
        }
    }
    dispose() {
        ++this.revision;
        this.listeners.abort();
    }
}
export { readDataURL as readDataURL };
export { UploadInput as UploadInput };

