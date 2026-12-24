import { render } from "@testing-library/react";
import { expect, it } from "vitest";
import { Markdown } from "../components/Markdown";

it("renders Markdown safely, preserves angle-bracket prose, and opens links in new tabs", () => {
  const { container } = render(
    <Markdown text="**Bold** `code` git checkout <branch> [ok](https://example.com) [bad](javascript:alert(1)) <script>evil()</script> ![alt text](https://example.com/x.png)" />,
  );
  expect(container.querySelector("strong")?.textContent).toBe("Bold");
  const inlineCode = container.querySelector("code")!;
  expect(inlineCode.textContent).toBe("code");
  expect(inlineCode.hasAttribute("node")).toBe(false);
  expect(container.textContent).toContain("git checkout <branch>");
  expect(container.textContent).toContain("alt text");
  const link = container.querySelector("a");
  expect(link?.getAttribute("href")).toBe("https://example.com/");
  expect(link?.getAttribute("target")).toBe("_blank");
  expect(link?.getAttribute("rel")).toBe("noopener noreferrer");
  expect(container.querySelectorAll("a")).toHaveLength(1);
  expect(container.querySelector("script")).toBeNull();
  expect(container.querySelector("img")).toBeNull();

  const longTok = "castle_steward_coding.github.collect_required_check_reasons";
  const { container: c2 } = render(<Markdown text={`Check \`${longTok}\``} />);
  const longCode = c2.querySelector("code")!;
  expect(longCode.textContent).toBe(longTok);
  expect(longCode.hasAttribute("node")).toBe(false);
  expect(longCode.querySelectorAll("wbr").length).toBeGreaterThan(0);
});
