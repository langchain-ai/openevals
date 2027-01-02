import { describe, expect, it } from "vitest";

import { createTrajectoryMatchEvaluator } from "../match.js";

const turn = (names: string[], quoteId = "Q-42") => ({
  role: "assistant",
  content: "",
  tool_calls: names.map((name) => ({
    type: "function",
    id: name,
    function: { name, arguments: JSON.stringify({ quote_id: quoteId }) },
  })),
});

const approval = turn(["check_quote_approval"]);
const send = turn(["send_quote"]);
const lookup = turn(["lookup_account"]);

describe("ordered superset trajectory match", () => {
  const evaluator = createTrajectoryMatchEvaluator({
    trajectoryMatchMode: "ordered_superset",
  });

  it.each([
    [[approval, lookup, send], [approval, send], true],
    [[send, lookup, approval], [approval, send], false],
    [[turn(["check_quote_approval", "send_quote"])], [approval, send], false],
    [[turn(["check_quote_approval"], "Q-99"), send], [approval, send], false],
    [[approval], [approval, approval], false],
    [[], [approval], false],
    [
      [turn(["lookup_account", "check_quote_approval"]), send],
      [turn(["check_quote_approval", "lookup_account"]), send],
      true,
    ],
  ] as [ReturnType<typeof turn>[], ReturnType<typeof turn>[], boolean][])(
    "matches reference tool-call turns in order (%#)",
    async (outputs, referenceOutputs, expected) => {
      const result = await evaluator({ outputs, referenceOutputs });
      expect(result.key).toBe("trajectory_ordered_superset_match");
      expect(result.score).toBe(expected);
    }
  );

  it("rejects a reference without tool calls", async () => {
    await expect(
      evaluator({
        outputs: [approval],
        referenceOutputs: [{ role: "assistant", content: "Approved" }],
      })
    ).rejects.toThrow("requires a reference with tool calls");
  });

  it("supports async tool argument overrides", async () => {
    const evaluatorWithOverride = createTrajectoryMatchEvaluator({
      trajectoryMatchMode: "ordered_superset",
      toolArgsMatchOverrides: {
        check_quote_approval: async (outputArgs, referenceArgs) =>
          outputArgs.quote_id === "Q-99" && referenceArgs.quote_id === "Q-42",
      },
    });
    const result = await evaluatorWithOverride({
      outputs: [turn(["check_quote_approval"], "Q-99"), lookup, send],
      referenceOutputs: [approval, send],
    });
    expect(result.score).toBe(true);
  });
});
