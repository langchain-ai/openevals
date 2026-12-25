import { describe, expect, test } from "vitest";
import {
  AIMessage,
  HumanMessage,
  isBaseMessage,
} from "@langchain/core/messages";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { RunnableLambda } from "@langchain/core/runnables";

import { createLLMAsJudge } from "../llm.js";

class CapturingJudgeChatModel extends FakeListChatModel {
  capturedPrompts: unknown[] = [];

  constructor() {
    super({ responses: [] });
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  withStructuredOutput(_schema: any): any {
    return RunnableLambda.from(async (input: unknown) => {
      this.capturedPrompts.push(input);
      return { score: true, reasoning: "ok" };
    });
  }
}

describe("createLLMAsJudge prompt param immutability", () => {
  test("does not mutate caller message dicts in inputs, outputs, or referenceOutputs", async () => {
    const humanMsg = new HumanMessage("hi");
    const outputMsg = new AIMessage("hello");
    const refMsg = new AIMessage("hello");
    const inputs = { messages: [humanMsg], meta: "keep" };
    const outputs = { messages: [outputMsg] };
    const referenceOutputs = { messages: [refMsg] };

    const judge = new CapturingJudgeChatModel();
    const evaluator = createLLMAsJudge({
      prompt: "{inputs} {outputs} {reference_outputs}",
      judge,
    });

    const result = await evaluator({ inputs, outputs, referenceOutputs });
    expect(result.score).toBe(true);
    expect(inputs.messages[0]).toBe(humanMsg);
    expect(outputs.messages[0]).toBe(outputMsg);
    expect(referenceOutputs.messages[0]).toBe(refMsg);
    expect(isBaseMessage(inputs.messages[0])).toBe(true);
    expect(isBaseMessage(outputs.messages[0])).toBe(true);
    expect(isBaseMessage(referenceOutputs.messages[0])).toBe(true);

    const rendered = String(
      (judge.capturedPrompts[0] as Array<{ content: string }>)[0].content
    );
    expect(rendered).toContain('"role":"user"');
    expect(rendered).toContain('"role":"assistant"');
    expect(rendered).toContain('"meta":"keep"');
  });
});
