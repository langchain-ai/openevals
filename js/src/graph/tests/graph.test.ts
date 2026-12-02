import { describe, expect, test } from "vitest";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { z } from "zod";

import {
  createGraphEvaluator,
  llmNode,
  node,
  ref,
  runGraph,
} from "../index.js";

const run = {
  inputs: { question: "What is 2 + 2?" },
  outputs: { answer: "4", steps: ["add"] },
};
const example = { inputs: run.inputs, outputs: { answer: "4" } };

/** A stand-in chat model that records its prompts and returns `result`. */
function fakeModel(result: Record<string, unknown>) {
  const calls: { schema: unknown; messages: unknown }[] = [];
  const model = {
    withStructuredOutput(schema: unknown) {
      return {
        async invoke(messages: unknown) {
          calls.push({ schema, messages });
          return result;
        },
      };
    },
  };
  return { model: model as unknown as BaseChatModel, calls };
}

describe("runGraph", () => {
  test("runs nodes in dependency order with context and node inputs", async () => {
    const answer = node(
      { name: "answer", inputs: { answer: ref.run.outputs.answer } },
      ({ answer }) => ({ text: String(answer).trim() })
    );
    const matches = node(
      {
        name: "matches",
        inputs: { answer, reference: ref.example.outputs.answer },
      },
      ({ answer, reference }) => ({ score: answer.text === reference })
    );
    const results = await runGraph([matches, answer], { run, example });
    expect(results.get(answer)).toEqual({ text: "4" });
    expect(results.get(matches)).toEqual({ score: true });
  });

  test("reads nested paths, array items and the whole context", async () => {
    const facts = node({ name: "facts" }, () => ({ list: ["a", "b"] }));
    const first = node(
      {
        name: "first",
        inputs: {
          fact: facts.outputs.list[0],
          step: ref.run.outputs.steps[0],
          ctx: ref,
        },
      },
      async ({ fact, step, ctx }) => ({
        comment: `${fact}/${step}/${ctx.thread.length}`,
      })
    );
    const results = await runGraph([facts, first], { run, thread: [1, 2] });
    expect(results.get(first)).toEqual({ comment: "a/add/2" });
  });

  test("rejects a node that reads a node not in the graph", async () => {
    const hidden = node({ name: "hidden" }, () => ({ x: 1 }));
    const reader = node(
      { name: "reader", inputs: { x: hidden.outputs.x } },
      ({ x }) => x
    );
    await expect(runGraph([reader], {})).rejects.toThrow(/not in `nodes`/);
  });

  test("rejects duplicate and missing names", async () => {
    const a = node({ name: "same" }, () => 1);
    const b = node({ name: "same" }, () => 2);
    await expect(runGraph([a, b], {})).rejects.toThrow(
      /Two nodes are named "same"/
    );
    expect(() => node({ name: "" }, () => 1)).toThrow(/non-empty `name`/);
  });

  test("rejects reading an output an llmNode does not return", async () => {
    const { model } = fakeModel({ score: 1 });
    const judge = llmNode({ name: "judge", model, prompt: "hi" });
    const reader = node(
      // @ts-expect-error `reasoning` is not in the default output schema
      { name: "reader", inputs: { x: judge.outputs.reasoning } },
      ({ x }) => x
    );
    await expect(runGraph([judge, reader], {})).rejects.toThrow(
      /has no output "reasoning"/
    );
  });

  test("detects cycles", async () => {
    const a = node({ name: "a" }, () => 1);
    const b = node({ name: "b", inputs: { a } }, () => 2);
    (a.inputs as Record<string, unknown>).b = b;
    await expect(runGraph([a, b], {})).rejects.toThrow(/cycle/);
  });

  test("names the path through a missing value and the failing node", async () => {
    const reader = node(
      { name: "reader", inputs: { x: ref.example.outputs.answer } },
      ({ x }) => x
    );
    await expect(runGraph([reader], { run })).rejects.toThrow(
      /Cannot read "outputs" of ref.example, which is undefined/
    );
    const broken = node({ name: "broken" }, () => {
      throw new Error("boom");
    });
    await expect(runGraph([broken], {})).rejects.toThrow(
      /Node "broken" failed: boom/
    );
  });

  test("explains a ref used as a value", () => {
    expect(() => `${ref.run.outputs.answer}`).toThrow(
      /ref.run.outputs.answer is a reference, not a value/
    );
  });
});

describe("llmNode", () => {
  test("fills the prompt from its inputs and defaults to a score schema", async () => {
    const { model, calls } = fakeModel({ score: 0.9 });
    const correct = llmNode({
      name: "correct",
      model,
      prompt: [
        ["system", "You grade answers."],
        ["user", "Q: {{question}} A: {{answer}} Unknown: {{missing}}"],
      ],
      inputs: { question: ref.run.inputs.question, answer: ref.run.outputs },
    });
    const results = await runGraph([correct], { run });
    const score: number = results.get(correct).score;
    expect(score).toBe(0.9);
    expect(calls[0].messages).toEqual([
      { role: "system", content: "You grade answers." },
      {
        role: "user",
        content:
          'Q: What is 2 + 2? A: {"answer":"4","steps":["add"]} Unknown: {{missing}}',
      },
    ]);
    expect(calls[0].schema).toEqual({
      title: "result",
      type: "object",
      properties: { score: { type: "number" } },
      required: ["score"],
    });
  });

  test("infers outputs from a Zod schema", async () => {
    const { model } = fakeModel({ grade: 2, why: "ok" });
    const graded = llmNode({
      name: "graded",
      model,
      prompt: "hi",
      outputSchema: z.object({ grade: z.number(), why: z.string() }),
    });
    const half = node(
      { name: "half", inputs: { grade: graded.outputs.grade } },
      ({ grade }) => ({ score: grade / 2 })
    );
    const results = await runGraph([graded, half], {});
    expect(results.get(half)).toEqual({ score: 1 });
  });
});

describe("createGraphEvaluator", () => {
  const { model } = fakeModel({ score: 0.5, comment: "close" });
  const judge = llmNode({
    name: "judge",
    model,
    prompt: "{{answer}}",
    inputs: { answer: ref.run.outputs.answer },
    outputSchema: z.object({ score: z.number(), comment: z.string() }),
  });
  const passed = node(
    { name: "passed", inputs: { score: judge.outputs.score } },
    ({ score }) => ({ passed: score > 0.4 })
  );
  const many = node({ name: "many" }, () => ({ a: 1, b: 2 }));
  const nodes = [judge, passed, many];

  test("reports the entry's score and comment for a ctx", async () => {
    const evaluator = createGraphEvaluator({ nodes, entry: judge });
    expect(evaluator.name).toBe("judge");
    expect(await evaluator({ run, example })).toEqual({
      score: 0.5,
      comment: "close",
    });
  });

  test("uses the only output as the score and adds a key", async () => {
    const evaluator = createGraphEvaluator({
      nodes,
      entry: passed,
      key: "passed",
    });
    // LangSmith's evaluate() passes `{ ...run, run, example, ... }`.
    expect(await evaluator({ ...run, run, example })).toEqual({
      score: true,
      key: "passed",
    });
  });

  test("rejects outputs without a score and an entry outside the graph", async () => {
    await expect(
      createGraphEvaluator({ nodes, entry: many })({ run })
    ).rejects.toThrow(/return `\{ score/);
    const outside = node({ name: "outside" }, () => 1);
    expect(() => createGraphEvaluator({ nodes, entry: outside })).toThrow(
      /must be one of `nodes`/
    );
  });
});
