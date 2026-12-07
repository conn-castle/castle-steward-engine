import { escHtml } from "./dag.js";

// Match inline syntax in one pass so generated tags and attributes are never parsed as Markdown.
const INLINE = /\\([\\`*\[\]])|`([^`\n]+)`|(!?)\[([^\[\]\n]+)\]\(((?:[^\s()]|\([^\s()]*\))+)\)|\*+/g;

function renderInline(text) {
  const html = [];
  const emphasis = [];
  let end = 0;
  for (const match of text.matchAll(INLINE)) {
    const [token, escaped, code, image, label, href] = match;
    html.push(text.slice(end, match.index));
    end = match.index + token.length;
    if (escaped) {
      html.push(escaped);
    } else if (code !== undefined) {
      html.push(`<code>${code}</code>`);
    } else if (href !== undefined) {
      html.push(!image && /^https?:\/\//i.test(href) && URL.canParse(href)
        ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${renderInline(label)}</a>`
        : token);
    } else if (token.length <= 3) {
      let marks = token.length;
      if (/\S/.test(text[match.index - 1] || "")) {
        while (emphasis.length && emphasis.at(-1).marks <= marks) {
          const opener = emphasis.pop();
          html[opener.index] = opener.open;
          html.push(opener.close);
          marks -= opener.marks;
        }
      }
      if (marks > 0 && /\S/.test(text[end] || "")) {
        const [open, close] = marks === 1 ? ["<em>", "</em>"]
          : marks === 2 ? ["<strong>", "</strong>"] : ["<em><strong>", "</strong></em>"];
        emphasis.push({ marks, index: html.length, open, close });
      }
      html.push("*".repeat(marks));
    } else {
      html.push(token);
    }
  }
  html.push(text.slice(end));
  return html.join("");
}

const FENCE_END = /^ {0,3}```[ \t]*$/;

function classify(line) {
  if (!line.trim()) return ["", ""];
  if (/^ {0,3}```[^`]*$/.test(line)) return ["pre", ""];
  const heading = /^ {0,3}(#{1,6})[ \t]+(.*)$/s.exec(line);
  if (heading) return [`h${heading[1].length}`, heading[2].trimEnd().replace(/(^|\S)[ \t]+#+$/, "$1")];
  const quote = /^ {0,3}&gt;(?:[ \t]|$)(.*)$/s.exec(line);
  if (quote) return ["blockquote", quote[1]];
  const bullet = /^ {0,3}[-*][ \t]+(.*)$/s.exec(line);
  if (bullet) return ["ul", bullet[1]];
  const ordered = /^ {0,3}(\d{1,9})\.[ \t]+(.*)$/s.exec(line);
  if (ordered) return ["ol", ordered[2], Number(ordered[1])];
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
    const [tag, content, start] = classify(lines[i++]);
    if (!tag) continue;
    if (tag === "pre") {
      const first = i;
      while (i < lines.length && !FENCE_END.test(lines[i])) i++;
      html.push(`<pre><code>${lines.slice(first, i).join("\n")}</code></pre>`);
      i++;
    } else if (tag.startsWith("h")) {
      html.push(`<${tag}>${renderInline(content)}</${tag}>`);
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
      } else if (tag === "blockquote") {
        const paragraphs = group.join("\n").split(/\n(?:[ \t]*\n)+/).filter((part) => part.trim());
        html.push(`<blockquote>${paragraphs.map(paragraph).join("")}</blockquote>`);
      } else {
        const attrs = tag === "ol" && start !== 1 ? ` start="${start}"` : "";
        html.push(`<${tag}${attrs}>${group.map((item) => `<li>${renderInline(item)}</li>`).join("")}</${tag}>`);
      }
    }
  }
  return html.join("");
}
