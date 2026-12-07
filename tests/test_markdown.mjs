import assert from "node:assert/strict";
import test from "node:test";
import { renderMarkdown } from "../castle_steward_engine/ui/markdown.js";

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

test("escapes HTML and limits links to explicit HTTP(S) destinations", () => {
  const source = [
    '<img src="example"> &lt;b&gt;',
    '[**Link**](https://example.test/?a="x"&b=y)',
    '[HTTP](http://example.test/a(b))',
    '[Script](javascript:example)', '[Encoded](https&#58;//example.test)', '[Relative](//example.test)',
    '![Image](https://example.test/image.png)',
  ].join("\n\n");
  assert.equal(renderMarkdown(source), [
    "<p>&lt;img src=&quot;example&quot;&gt; &amp;lt;b&amp;gt;</p>",
    '<p><a href="https://example.test/?a=&quot;x&quot;&amp;b=y" target="_blank" rel="noopener noreferrer"><strong>Link</strong></a></p>',
    '<p><a href="http://example.test/a(b)" target="_blank" rel="noopener noreferrer">HTTP</a></p>',
    "<p>[Script](javascript:example)</p>", "<p>[Encoded](https&amp;#58;//example.test)</p>",
    "<p>[Relative](//example.test)</p>", "<p>![Image](https://example.test/image.png)</p>",
  ].join(""));
});
