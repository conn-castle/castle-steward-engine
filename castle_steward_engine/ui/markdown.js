import { escHtml } from "./dag.js";

// Match inline syntax in one pass so generated tags and attributes are never parsed as Markdown.
const INLINE = /\\([\\`*\[\]])|`+|(!?)\[([^\[\]\n]+)\]\(((?:[^\s()]|\([^\s()]*\))+)\)|\*+/g;
const HTML_ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'" };

export function safeHref(raw) {
  try {
    const url = new URL(String(raw));
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch { return null; }
}

function isMarkdownLink(href) {
  if (!/^https?:\/\//i.test(href)) return false;
  // Undo the renderer's escaping for URL validation only. The HTML attribute stays escaped.
  return safeHref(href.replace(/&(amp|lt|gt|quot|#39);/g, (_, entity) => HTML_ENTITIES[entity])) !== null;
}

function indexBackticks(text) {
  const runs = new Map();
  for (const { 0: ticks, index } of [...text.matchAll(/`+/g)].reverse()) {
    if (!runs.has(ticks.length)) runs.set(ticks.length, []);
    runs.get(ticks.length).push(index);
  }
  return runs;
}

function emphasisFlanks(text, start, end) {
  // Two code units include a neighboring Unicode symbol even if it is a surrogate pair.
  const before = text.slice(Math.max(0, start - 2), start);
  const after = text.slice(end, end + 2);
  const beforeSpace = !before || /\s$/.test(before);
  const afterSpace = !after || /^\s/.test(after);
  const beforePunctuation = /[\p{P}\p{S}]$/u.test(before);
  const afterPunctuation = /^[\p{P}\p{S}]/u.test(after);
  return {
    canOpen: !afterSpace && (!afterPunctuation || beforeSpace || beforePunctuation),
    canClose: !beforeSpace && (!beforePunctuation || afterSpace || afterPunctuation),
  };
}

function renderInline(text) {
  const html = [];
  const emphasis = [];
  const backticks = indexBackticks(text);
  const tokens = new RegExp(INLINE);
  let end = 0;
  for (let match; (match = tokens.exec(text));) {
    const [token, escaped, image, label, href] = match;
    html.push(text.slice(end, match.index));
    end = match.index + token.length;
    if (escaped) {
      html.push(escaped);
    } else if (token[0] === "`") {
      const runs = backticks.get(token.length);
      while (runs?.length && runs.at(-1) < end) runs.pop();
      const close = runs?.at(-1);
      if (close === undefined) {
        html.push(token);
      } else {
        let code = text.slice(end, close).replaceAll("\n", " ");
        if (code.startsWith(" ") && code.endsWith(" ") && /[^ ]/.test(code)) code = code.slice(1, -1);
        html.push(`<code>${code}</code>`);
        end = tokens.lastIndex = close + token.length;
      }
    } else if (href !== undefined) {
      html.push(!image && isMarkdownLink(href)
        ? `<a class="ext-link" href="${href}" target="_blank" rel="noopener noreferrer">${renderInline(label)}</a>`
        : token);
    } else if (token.length <= 3) {
      const { canOpen, canClose } = emphasisFlanks(text, match.index, end);
      const length = token.length;
      const closerType = `${length}:${canOpen}`;
      let marks = length;
      let i = emphasis.length - 1;
      while (canClose && marks > 0 && i >= 0) {
        const opener = emphasis[i];
        if (opener.failedClosers?.has(closerType)) break;
        // Use original run lengths even after a match consumes some of the marks.
        if ((opener.canClose || canOpen) && (opener.length + length) % 3 === 0
            && (opener.length % 3 !== 0 || length % 3 !== 0)) {
          i--;
          continue;
        }
        const used = Math.min(marks, opener.marks, 2);
        const tag = used === 2 ? "strong" : "em";
        marks -= used;
        opener.marks -= used;
        opener.tags = `<${tag}>${opener.tags}`;
        html[opener.index] = "*".repeat(opener.marks) + opener.tags;
        html.push(`</${tag}>`);
        if (!opener.marks) i--;
        emphasis.length = i + 1;
      }
      if (canClose && marks > 0 && emphasis.length) {
        // A failed search rules out this prefix for later closers of the same type.
        (emphasis.at(-1).failedClosers ??= new Set()).add(closerType);
      }
      if (marks > 0 && canOpen) {
        emphasis.push({ length, marks, canClose, index: html.length, tags: "" });
      }
      html.push("*".repeat(marks));
    } else {
      html.push(token);
    }
  }
  html.push(text.slice(end));
  return html.join("");
}

const FENCE_END = /^ {0,3}(`{3,})[ \t]*$/;

function advanceIndent(whitespace, column = 0) {
  for (const char of whitespace) column += char === "\t" ? 4 - column % 4 : 1;
  return column;
}

function listItem(line) {
  const match = /^([ \t]*)([-*]|\d{1,9}\.)([ \t]+)(.*)$/s.exec(line);
  if (!match) return null;
  const [, whitespace, marker, padding, content] = match;
  const indent = advanceIndent(whitespace);
  const ordered = marker.endsWith(".");
  return {
    tag: ordered ? "ol" : "ul", indent, content,
    contentIndent: advanceIndent(padding, indent + marker.length),
    start: ordered ? Number(marker.slice(0, -1)) : 1,
  };
}

function renderList(lines, i, first, html) {
  const lists = [];
  for (let item = first; item; item = listItem(lines[i] ?? "")) {
    const { tag, indent, content, contentIndent, start } = item;
    while (lists.length && indent < lists.at(-1).minIndent) {
      html.push(`</li></${lists.pop().tag}>`);
    }
    let list = lists.at(-1);
    const nested = list && indent >= list.contentIndent;
    if (list && !nested && list.tag === tag) {
      html.push("</li>");
    } else {
      const minIndent = nested ? list.contentIndent : (list?.minIndent ?? 0);
      if (list && !nested) html.push(`</li></${lists.pop().tag}>`);
      html.push(start === 1 ? `<${tag}>` : `<ol start="${start}">`);
      list = { tag, minIndent };
      lists.push(list);
    }
    list.contentIndent = contentIndent;
    html.push(`<li>${renderInline(content)}`);
    i++;
    while (i < lines.length && !lines[i].trim()) i++;
  }
  while (lists.length) html.push(`</li></${lists.pop().tag}>`);
  return i;
}

function classify(line) {
  if (!line.trim()) return ["", ""];
  const fence = /^ {0,3}(`{3,})[^`]*$/.exec(line);
  if (fence) return ["pre", fence[1].length];
  const heading = /^ {0,3}(#{1,6})[ \t]+(.*)$/s.exec(line);
  if (heading) return [`h${heading[1].length}`, heading[2].trimEnd().replace(/(^|\S)[ \t]+#+$/, "$1")];
  const quote = /^ {0,3}&gt;(?:[ \t]|$)(.*)$/s.exec(line);
  if (quote) return ["blockquote", quote[1]];
  const item = listItem(line);
  if (item && item.indent <= 3) return ["list", item];
  return ["p", line];
}

function paragraph(text) {
  return `<p>${renderInline(text)}</p>`;
}

export function renderMarkdown(source) {
  // Escape all user text before recognizing syntax. Only fixed tags and validated links are added.
  const lines = escHtml(source).split(/\r\n?|\n/);
  const html = [];
  for (let i = 0; i < lines.length;) {
    const [tag, content] = classify(lines[i++]);
    if (!tag) continue;
    if (tag === "pre") {
      const first = i;
      while (i < lines.length && (FENCE_END.exec(lines[i])?.[1].length ?? 0) < content) i++;
      html.push(`<pre><code>${lines.slice(first, i).join("\n")}</code></pre>`);
      i++;
    } else if (tag.startsWith("h")) {
      html.push(`<${tag}>${renderInline(content)}</${tag}>`);
    } else if (tag === "list") {
      i = renderList(lines, i - 1, content, html);
    } else {
      const group = [content];
      while (i < lines.length) {
        const [next, value] = classify(lines[i]);
        if (next !== tag) break;
        group.push(value);
        i++;
      }
      if (tag === "p") {
        html.push(paragraph(group.join("\n")));
      } else {
        const paragraphs = group.join("\n").split(/\n(?:[ \t]*\n)+/).filter((part) => part.trim());
        html.push(`<blockquote>${paragraphs.map(paragraph).join("")}</blockquote>`);
      }
    }
  }
  return html.join("");
}
