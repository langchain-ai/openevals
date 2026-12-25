import { expect, test } from "vitest";
import { createPairwiseLLMAsJudge } from "../index.js";
import type { ModelClient } from "../types.js";

const inputs =
  "The signed order calls for monthly billing starting at go-live.";
const outputs = "Monthly billing starts at go-live.";
const referenceOutputs = "Annual billing starts on signature.";
const rubric = "Prefer the answer that matches the signed billing terms.";

function scriptedJudge(winners: string[], prompts: string[]): ModelClient {
  return {
    chat: {
      completions: {
        async create({ messages }) {
          prompts.push(messages[0].content);
          return {
            choices: [
              {
                message: {
                  role: "assistant",
                  content: JSON.stringify({
                    winner: winners[prompts.length - 1],
                    reasoning: "Checked signed terms.",
                  }),
                },
              },
            ],
          };
        },
      },
    },
  };
}

test.each([
  ["A", "B", 1],
  ["B", "A", 0],
  ["tie", "tie", 0.5],
  ["A", "A", undefined],
  ["B", "B", undefined],
  ["A", "tie", undefined],
  ["B", "tie", undefined],
  ["tie", "A", undefined],
  ["tie", "B", undefined],
])(
  "reports preference only on agreement for %s then %s",
  async (first, second, preference) => {
    const prompts: string[] = [];
    const evaluate = createPairwiseLLMAsJudge({
      model: "fixture",
      judge: scriptedJudge([first, second], prompts),
      rubric,
    });

    const feedback = await evaluate({ inputs, outputs, referenceOutputs });

    expect(prompts).toHaveLength(2);
    for (const prompt of prompts) {
      expect(prompt).toContain(inputs);
      expect(prompt).toContain(rubric);
    }
    expect(
      prompts[0].endsWith(
        `Answer A:\n${outputs}\n\nAnswer B:\n${referenceOutputs}`
      )
    ).toBe(true);
    expect(
      prompts[1].endsWith(
        `Answer A:\n${referenceOutputs}\n\nAnswer B:\n${outputs}`
      )
    ).toBe(true);
    expect(feedback[0]).toMatchObject({
      key: "pairwise_order_agreement",
      score: preference !== undefined,
    });
    if (preference === undefined) {
      expect(feedback).toHaveLength(1);
    } else {
      expect(feedback[1]).toMatchObject({
        key: "pairwise_preference",
        score: preference,
      });
    }
  }
);

test("rejects an unknown judgment", async () => {
  const evaluate = createPairwiseLLMAsJudge({
    model: "fixture",
    judge: scriptedJudge(["C"], []),
  });
  await expect(evaluate({ inputs, outputs, referenceOutputs })).rejects.toThrow(
    "winner A, B, or tie"
  );
});
