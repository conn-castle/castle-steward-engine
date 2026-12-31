import { Fragment, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { safeHref } from "../api";

const REMARK_PLUGINS = [remarkGfm];
const INLINE_ELEMENTS = ["code", "del", "em", "strong"];

export function BreakableText({ text }: { text: string }) {
  const tokens = text.split(/(\s+)/);
  return (
    <>
      {tokens.map((tok, i) => {
        if (tok.length < 20 || /^\s+$/.test(tok) || !/[/._-]/.test(tok)) {
          return <Fragment key={i}>{tok}</Fragment>;
        }
        const parts = tok.split(/([/._-])/);
        return (
          <Fragment key={i}>
            {parts.map((part, j) =>
              j % 2 === 1 ? (
                <Fragment key={j}>
                  {part}
                  <wbr />
                </Fragment>
              ) : (
                <Fragment key={j}>{part}</Fragment>
              ),
            )}
          </Fragment>
        );
      })}
    </>
  );
}

function wrapBreakableChildren(children: ReactNode): ReactNode {
  if (typeof children === "string") return <BreakableText text={children} />;
  if (Array.isArray(children)) {
    return children.map((child, idx) =>
      typeof child === "string" ? <BreakableText key={idx} text={child} /> : child,
    );
  }
  return children;
}

/** `inline` keeps only text formatting, without links or blocks, for use inside controls. */
export function Markdown({
  text,
  className = "",
  inline = false,
}: {
  text: string;
  className?: string;
  inline?: boolean;
}) {
  const Wrapper = inline ? "span" : "div";
  return (
    <Wrapper className={`md-content ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        allowedElements={inline ? INLINE_ELEMENTS : undefined}
        unwrapDisallowed={inline}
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
          code({ className: codeClass, children }) {
            const isBlock =
              Boolean(codeClass?.includes("language-")) ||
              (typeof children === "string" && children.includes("\n"));
            return (
              <code className={codeClass}>
                {isBlock ? children : wrapBreakableChildren(children)}
              </code>
            );
          },
          img({ alt }) {
            return <>{alt || ""}</>;
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </Wrapper>
  );
}
