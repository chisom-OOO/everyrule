importScripts("engine.js");
onmessage = e => { for (const m of everyrule.work(e.data)) postMessage(m); };
