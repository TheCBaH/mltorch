/* The session worker, driven the way the page drives it: a session request
 * built by the real bridge, posted to the real built worker.
 *
 * ghostnetv3_050 is here because it is the deepest list the native pipeline
 * builds that node's stack cannot: its canonicalization once appended every
 * tensor reference of the graph into one list (9459 entries) through the
 * non-tail-recursive [@], which overflowed under js_of_ocaml while native
 * finished. A stack overflow reaches the page as a protocol failure. Its
 * stage graphs alone are 4.7 MB, so it is also the model that needs
 * `untrusted`'s 8 MiB session ceiling.
 *
 * Gated on `make webapp.build` (it reads the dune output). */

import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const require = createRequire(`${root}/`);
const mltorch = (() => {
  const loaded = require('./_build/default/js/webapp/webapp_bridge.bc.js');
  return loaded?.mltorch ?? globalThis.mltorch;
})();

/* The worker talks through the global `postMessage` and `onmessage`. */
const replies = [];
globalThis.postMessage = (message) => replies.push(message);
require('./_build/default/js/webapp/webapp_worker.bc.js');

const session = async (model) => {
  const bytes = readFileSync(resolve(root, 'modules/devcontainer.pytorch-image-models/models', model, 'models/model.json'));
  const id = '0f8fad5b-d9cb-469f-a165-70867728950e-0';
  const built = mltorch.request.buildSession({
    id, options: {}, limits: {},
    source: { name: 'model.json', bytes: String(bytes.length), kind: 'local' },
  });
  assert.equal(built.ok, true, built.error);
  const seen = replies.length;
  const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
  await globalThis.onmessage({ data: { request: built.request, bytes: copy } });
  const final = replies.slice(seen).map((r) => JSON.parse(r.meta)).find((m) => m.kind !== 'progress');
  assert.ok(final, 'the worker answered');
  return final;
};

test('a model with a long tensor-reference list gets its session', { timeout: 600_000 }, async () => {
  const meta = await session('ghostnetv3_050');
  assert.equal(meta.kind, 'session', JSON.stringify(meta));
  assert.equal(meta.id, '0f8fad5b-d9cb-469f-a165-70867728950e-0');
});
