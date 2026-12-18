import { describe, expect, it } from "vitest";

import { ChatCompletionMessage } from "../../types.js";
import { _chatCompletionMessagesToString } from "../utils.js";

function trajectory(
  callIds: string[],
  resultIds: string[]
): ChatCompletionMessage[] {
  const cities = ["Paris", "Tokyo"];
  const results: Record<string, string> = { a: "18", b: "23" };
  return [
    {
      role: "assistant",
      content: "",
      tool_calls: callIds.map((id, index) => ({
        id,
        type: "function",
        function: {
          name: "weather",
          arguments: JSON.stringify({ city: cities[index] }),
        },
      })),
    },
    ...resultIds.map((id) => ({
      role: "tool" as const,
      tool_call_id: id,
      content: results[id],
    })),
  ];
}

describe("_chatCompletionMessagesToString", () => {
  it("keeps parallel tool calls linked to their results", () => {
    const formattedAB = _chatCompletionMessagesToString(
      trajectory(["a", "b"], ["b", "a"])
    );
    const formattedBA = _chatCompletionMessagesToString(
      trajectory(["b", "a"], ["b", "a"])
    );

    // Same arguments and results, different call ids: the judge must be able
    // to tell which result belongs to which call.
    expect(formattedAB).not.toEqual(formattedBA);
    expect(formattedAB).toContain(
      "<tool_call>\n<id>a</id>\n<name>weather</name>"
    );
    expect(formattedAB).toContain(
      "<tool_call>\n<id>b</id>\n<name>weather</name>"
    );
    expect(formattedAB).toContain(
      "<tool_result>\n<id>a</id>\n<content>18</content>"
    );
  });

  it("keeps the previous format for tool calls without an id", () => {
    const formatted = _chatCompletionMessagesToString([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            function: {
              name: "weather",
              arguments: JSON.stringify({ city: "Paris" }),
            },
          },
        ],
      },
      { role: "tool", tool_call_id: "a", content: "18" },
    ]);

    expect(formatted).toContain(
      '<tool_call>\n<name>weather</name>\n<arguments>{"city":"Paris"}</arguments>\n</tool_call>'
    );
    expect(formatted).toContain(
      "<tool_result>\n<id>a</id>\n<content>18</content>\n</tool_result>"
    );
  });
});
