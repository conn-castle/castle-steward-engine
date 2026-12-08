import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { safeHref } from "../api";

const REMARK_PLUGINS = [remarkGfm];

export function Markdown({ text, className = "" }: { text: string; className?: string }) {
  return (
    <div className={`md-content ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        components={{
          a({ href, title, children }) {
            const safe = safeHref(href);
            if (!safe) return <>{children}</>;
            return (
              <a href={safe} title={title} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            );
          },
          img({ alt }) {
            return <>{alt || ""}</>;
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
