// Exercise the browser's restore flow without serializing tokens into the graph.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const listeners = new Map();
const requests = [];
const storage = new Map();
const context = vm.createContext({
    app: {rootGraph: {id: "demo"}, registerExtension() {}},
    api: {
        addEventListener(name, handler) { listeners.set(name, handler); },
        async fetchApi(url, options) {
            requests.push({url, options});
            return {ok: true, json: async () => null};
        },
    },
    localStorage: {
        getItem: key => storage.get(key),
        setItem: (key, value) => storage.set(key, value),
    },
    console, URLSearchParams,
});
const source = await readFile(new URL("../web/person_remover.js", import.meta.url), "utf8");
vm.runInContext(source.replace(/^import .*$/gm, "") + "\nglobalThis.attach = state => mounts.add(state);", context);
const id = "a".repeat(32);
const state = {node: {id: 5, properties: {h3_removal_preview_run: id}}, revision: 0};
context.attach(state);
await context.refresh(state);
assert.equal(requests.length, 0);
listeners.get("h3_relay.removal.preview")({detail: {run_id: id, access_token: "private-test"}});
await context.refresh(state);
assert.equal(requests.length, 1);
assert.equal(requests[0].options.headers["X-H3-Run-Token"], "private-test");
assert.ok(!requests[0].url.includes("private-test"));
assert.ok(!JSON.stringify(state).includes("private-test"));
storage.clear();
await context.refresh(state);
assert.equal(requests.length, 1);
