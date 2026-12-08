import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { createContext, SourceTextModule } from "node:vm";

const ui = new URL("../castle_steward_engine/ui/", import.meta.url);

// Resolve the same root and relative imports the dashboard's static server serves.
async function loadUi(entry, globals = {}) {
  const context = createContext({ URL, URLSearchParams, ...globals });
  const modules = new Map();
  function load(url) {
    if (!modules.has(url.href)) {
      modules.set(url.href, new SourceTextModule(readFileSync(url, "utf8"), { context, identifier: url.href }));
    }
    return modules.get(url.href);
  }
  const module = load(new URL(entry, ui));
  await module.link((name, importer) => load(name.startsWith("/")
    ? new URL(name.slice(1), ui)
    : new URL(name, importer.identifier)));
  await module.evaluate();
  return module.namespace;
}

const { renderMarkdown } = await loadUi("markdown.js", {
  URL: function URLConstructor(value) { return new URL(value); },
});

test("formats wait prose, lists, quotes, and code", () => {
  const source = [
    ...Array.from({ length: 6 }, (_, i) => `${"#".repeat(i + 1)} Heading`),
    "", "First paragraph.", "", "**Use *care* with `a*b`**.", "",
    "- First", "* Second", "", "3. Third", "4. Fourth", "",
    "> Quoted **reply**", ">", "> Another paragraph", "",
    "```html", "<div>**literal**</div>", "```",
  ].join("\r\n");
  assert.equal(renderMarkdown(source), [
    ...Array.from({ length: 6 }, (_, i) => `<h${i + 1}>Heading</h${i + 1}>`),
    "<p>First paragraph.</p>", "<p><strong>Use <em>care</em> with <code>a*b</code></strong>.</p>",
    "<ul><li>First</li><li>Second</li></ul>", '<ol start="3"><li>Third</li><li>Fourth</li></ol>',
    "<blockquote><p>Quoted <strong>reply</strong></p><p>Another paragraph</p></blockquote>",
    "<pre><code>&lt;div&gt;**literal**&lt;/div&gt;</code></pre>",
  ].join(""));
});

test("matches inline backtick runs without parsing the code as Markdown", () => {
  assert.equal(
    renderMarkdown("Use ``a`b```c**`` and `` ` ``; keep an unmatched ``` marker."),
    "<p>Use <code>a`b```c**</code> and <code>`</code>; keep an unmatched ``` marker.</p>",
  );
});

test("preserves shorter fences as code and accepts longer closing fences", () => {
  const source = ["````md", "```txt", "**example**", "```", "````", "Still prose.",
    "```txt", "More code", "`````", "Also prose."].join("\n");
  assert.equal(renderMarkdown(source),
    "<pre><code>```txt\n**example**\n```</code></pre><p>Still prose.</p>"
    + "<pre><code>More code</code></pre><p>Also prose.</p>");
});

test("keeps nested list items inside their parent and restores the outer list on dedent", () => {
  assert.equal(
    renderMarkdown("- First\n\n  * Substep\n    5. Check\n  * Another substep\n- Second"),
    '<ul><li>First<ul><li>Substep<ol start="5"><li>Check</li></ol></li>'
    + "<li>Another substep</li></ul></li><li>Second</li></ul>",
  );
});

test("uses the parent item's content offset to group list siblings", () => {
  assert.equal(renderMarkdown("- a\n - b"), "<ul><li>a</li><li>b</li></ul>");
  assert.equal(renderMarkdown("- a\n    - b\n  - c"), "<ul><li>a<ul><li>b</li><li>c</li></ul></li></ul>");
  assert.equal(renderMarkdown("10.  Parent\n    11. Sibling"), '<ol start="10"><li>Parent</li><li>Sibling</li></ol>');
  assert.equal(renderMarkdown("10.  Parent\n     - Child"), '<ol start="10"><li>Parent<ul><li>Child</li></ul></li></ol>');
});

test("partially closes combined emphasis delimiters", () => {
  assert.equal(renderMarkdown("***a* b** and **a *b** c*"),
    "<p><strong><em>a</em> b</strong> and <em><em>a <em>b</em></em> c</em></p>");
});

test("keeps incompatible asterisks literal within emphasis", () => {
  assert.equal(renderMarkdown("foo**bar* baz**"), "<p>foo<strong>bar* baz</strong></p>");
  assert.equal(renderMarkdown("**ui/*.js**"), "<p><strong>ui/*.js</strong></p>");
  assert.equal(renderMarkdown("*foo**bar*"), "<p><em>foo**bar</em></p>");
  assert.equal(renderMarkdown("foo***bar***baz"), "<p>foo<em><strong>bar</strong></em>baz</p>");
  assert.equal(renderMarkdown('a**"b"**'), "<p>a**&quot;b&quot;**</p>");
});

test("escapes HTML and limits links to explicit HTTP(S) destinations", () => {
  const source = [
    '<img src="example"> &lt;b&gt;',
    '[**Link**](https://example.test/?a="x"&b=y)',
    '[HTTP](http://example.test/a(b))',
    "[Apostrophe](https://example.test/it's)", "[Invalid host](https://exa<mple.test)",
    '[Script](javascript:example)', '[Encoded](https&#58;//example.test)', '[Relative](//example.test)',
    '![Image](https://example.test/image.png)',
  ].join("\n\n");
  assert.equal(renderMarkdown(source), [
    "<p>&lt;img src=&quot;example&quot;&gt; &amp;lt;b&amp;gt;</p>",
    '<p><a class="ext-link" href="https://example.test/?a=&quot;x&quot;&amp;b=y" target="_blank" rel="noopener noreferrer"><strong>Link</strong></a></p>',
    '<p><a class="ext-link" href="http://example.test/a(b)" target="_blank" rel="noopener noreferrer">HTTP</a></p>',
    '<p><a class="ext-link" href="https://example.test/it&#39;s" target="_blank" rel="noopener noreferrer">Apostrophe</a></p>',
    "<p>[Invalid host](https://exa&lt;mple.test)</p>",
    "<p>[Script](javascript:example)</p>", "<p>[Encoded](https&amp;#58;//example.test)</p>",
    "<p>[Relative](//example.test)</p>", "<p>![Image](https://example.test/image.png)</p>",
  ].join(""));
});

function readMarkdownBlock(html) {
  const [, key] = html.match(/data-markdown-key="([^"]*)"/);
  const [, source] = html.match(/data-markdown-source="([^"]*)"/);
  const entities = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'" };
  const content = {};
  const copy = { hidden: html.includes("data-copy-markdown hidden"), isConnected: true };
  const toggle = {};
  const children = { ".markdown-content": content, "[data-copy-markdown]": copy };
  const block = {
    dataset: { markdownKey: key, markdownSource: source.replace(/&(amp|lt|gt|quot|#39);/g, (_, entity) => entities[entity]) },
    querySelector: (selector) => children[selector],
  };
  copy.closest = (selector) => ({ ".markdown-block": block, "[data-copy-markdown]": copy })[selector];
  toggle.closest = (selector) => ({ ".markdown-block": block, "[data-toggle-markdown]": toggle })[selector];
  return { content, copy, toggle };
}

test("dashboard Markdown toggles preserve raw state and the reply draft through live updates", async () => {
  const id = "12345678-0000-4000-8000-000000000001";
  const date = "2026-12-07T17:00:00Z";
  const source = '\r\n**Review "this" & <file>**\r\n  ';
  const wait = { type: "text", question: source };
  const pending = { job_id: id, wait_id: "one", wait, node: "review", opened_at: date };
  const job = { job_id: id, phase: "waiting", group: "demo", workflow: "demo", updated_at: date, pending_waits: [pending] };
  const event = { type: "wait_opened", seq: 1, ts: date, ...pending };
  const responses = {
    "/api/devices": { devices: [] }, "/api/jobs": { jobs: [job] }, "/api/waits": { waits: [pending] },
    "/api/workflows": { workflows: [] }, [`/api/jobs/${id}`]: job, [`/api/jobs/${id}/events`]: { events: [event] },
  };
  const elements = new Map();
  const element = (name) => {
    if (!elements.has(name)) {
      const listeners = {};
      elements.set(name, {
        dataset: {}, classList: { toggle() {}, add() {}, remove() {} },
        listeners, addEventListener: (type, fn) => { listeners[type] = fn; },
      });
    }
    return elements.get(name);
  };
  const dock = element("detailDock");
  const pane = element("detailPane");
  const thread = element("detailThread");
  let dockHtml = "";
  Object.defineProperty(dock, "innerHTML", {
    get: () => dockHtml,
    set(html) {
      dockHtml = html;
      const input = html.match(/id="waitTextInput"[^>]*\bvalue="([^"]*)"/);
      const form = html.match(/id="waitReplyForm"[^>]*\bdata-wait-id="([^"]*)"/);
      elements.set("waitTextInput", input && { id: "waitTextInput", value: input[1] });
      elements.set("waitReplyForm", form && { dataset: { waitId: form[1] } });
    },
  });
  const sse = {};
  const clipboard = [];
  const timers = new Map();
  let nextTimer = 0;
  await loadUi("app.js", {
    document: { getElementById: element, documentElement: element("html"), addEventListener() {} },
    window: {
      innerWidth: 1200,
      location: { hash: `#job=${id}` },
      setTimeout(fn) { timers.set(++nextTimer, fn); return nextTimer; },
      clearTimeout(timer) { timers.delete(timer); },
    },
    localStorage: { getItem: () => null, setItem() {} },
    navigator: { clipboard: { writeText: (text) => clipboard.push(text) } },
    EventSource: class { addEventListener(type, fn) { sse[type] = fn; } },
    async fetch(url) {
      const path = url.split("?")[0];
      assert.ok(path in responses, `Unexpected dashboard request ${url}`);
      return { ok: true, text: async () => JSON.stringify(responses[path]) };
    },
  });
  await setImmediate();

  const formatted = "<strong>Review &quot;this&quot; &amp; &lt;file&gt;</strong>";
  const raw = '<pre class="markdown-raw"><code>&#13;\n**Review &quot;this&quot; &amp; &lt;file&gt;**&#13;\n  </code></pre>';
  assert.ok(thread.innerHTML.includes(formatted));
  assert.ok(dock.innerHTML.includes(formatted));
  const input = element("waitTextInput");
  input.value = "Unsent reply";
  pane.listeners.input({ target: input });

  const click = (target) => pane.listeners.click({ target });
  const dockBlock = readMarkdownBlock(dock.innerHTML);
  assert.equal(dockBlock.copy.hidden, true);
  click(dockBlock.toggle);
  assert.equal(dockBlock.toggle.textContent, "Formatted");
  assert.equal(dockBlock.content.innerHTML, raw);
  assert.equal(dockBlock.copy.hidden, false);
  assert.equal(element("waitTextInput"), input, "Toggling must leave the composer input in place");
  click(dockBlock.copy);
  await setImmediate();
  assert.deepEqual(clipboard, [source]);
  assert.equal(dockBlock.copy.textContent, "Copied");
  click(dockBlock.copy);
  await setImmediate();
  assert.deepEqual(clipboard, [source, source]);
  assert.deepEqual([...timers.keys()], [2], "A repeat copy replaces the first reset timer");
  dockBlock.copy.isConnected = false;
  timers.get(2)();
  assert.equal(dockBlock.copy.textContent, "Copied", "The reset leaves detached buttons alone");

  click(readMarkdownBlock(thread.innerHTML).toggle);
  sse.job_waiting({ data: JSON.stringify({ type: "job_waiting", seq: 2, job_id: id, ts: date }) });
  assert.match(thread.innerHTML, /job waiting/);
  assert.ok(thread.innerHTML.includes(raw), "A timeline update must preserve the raw view");
  assert.equal(element("waitTextInput"), input);

  await sse.reset();
  assert.notEqual(element("waitTextInput"), input, "A stream reset must exercise a dock rebuild");
  assert.equal(element("waitTextInput").value, "Unsent reply");
  assert.ok(dock.innerHTML.includes(raw), "Rebuilding the dock must preserve the raw view");
  const rebuilt = readMarkdownBlock(dock.innerHTML);
  click(rebuilt.toggle);
  assert.equal(rebuilt.toggle.textContent, "Raw");
  assert.equal(rebuilt.content.innerHTML, `<p>${formatted}</p>`);
  assert.equal(rebuilt.copy.hidden, true);

  delete wait.question;
  await sse.reset();
  const empty = readMarkdownBlock(dock.innerHTML);
  click(empty.toggle);
  assert.equal(empty.content.innerHTML, '<pre class="markdown-raw"><code></code></pre>');
});
