import { describe, expect, test } from "vitest";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { z } from "zod";

import { Example, Graph, LLM, Run, node } from "../index.js";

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

describe("Graph", () => {
  test("runs code nodes in dependency order with context and node inputs", async () => {
    const answer = node(
      { name: "answer", inputs: { answer: Run.outputs.answer } },
      ({ answer }) => ({ text: String(answer).trim() })
    );
    const matches = node(
      {
        name: "matches",
        inputs: { answer, reference: Example.outputs.answer },
      },
      ({ answer, reference }) => ({ score: answer.text === reference })
    );
    const graph = new Graph([matches, answer]);
    expect(graph.order.map((n) => n.name)).toEqual(["answer", "matches"]);

    const results = await graph.run({ run, example });
    expect(results.get(answer)).toEqual({ text: "4" });
    expect(results.get(matches)).toEqual({ score: true });
  });

  test("reads nested paths into node outputs and array items", async () => {
    const facts = node({ name: "facts" }, () => ({ list: ["a", "b"] }));
    const first = node(
      {
        name: "first",
        inputs: { fact: facts.outputs.list[0], step: Run.outputs.steps[0] },
      },
      async ({ fact, step }) => ({ score: 1, comment: `${fact}/${step}` })
    );
    const results = await new Graph([facts, first]).run({ run });
    expect(results.get(first)).toEqual({ score: 1, comment: "a/add" });
  });

  test("passes the whole context object when asked", async () => {
    const seen = node({ name: "seen", inputs: { run: Run } }, ({ run }) => ({
      score: run.outputs.answer === "4",
    }));
    const results = await new Graph([seen]).run({ run });
    expect(results.get(seen)).toEqual({ score: true });
  });

  test("rejects a node that reads an unlisted node", () => {
    const hidden = node({ name: "hidden" }, () => ({ x: 1 }));
    const reader = node(
      { name: "reader", inputs: { x: hidden.outputs.x } },
      ({ x }) => x
    );
    expect(() => new Graph([reader])).toThrow(/not listed in the graph/);
  });

  test("rejects inputs that are not paths or nodes", () => {
    const bad = node(
      { name: "bad", inputs: { x: 3 as unknown as typeof Run } },
      () => 1
    );
    expect(() => new Graph([bad])).toThrow(/must be a context path/);
  });

  test("rejects duplicate names and missing names", () => {
    const a = node({ name: "same" }, () => 1);
    const b = node({ name: "same" }, () => 2);
    expect(() => new Graph([a, b])).toThrow(/Two nodes are named "same"/);
    expect(() => node({ name: "" }, () => 1)).toThrow(/non-empty `name`/);
  });

  test("rejects reading an output an LLM node does not return", () => {
    const { model } = fakeModel({ score: 1 });
    const judge = new LLM({ name: "judge", model, prompt: "hi" });
    const reader = node(
      { name: "reader", inputs: { x: judge.outputs.reasoning } },
      ({ x }) => x
    );
    expect(() => new Graph([judge, reader])).toThrow(
      /has no output "reasoning"/
    );
  });

  test("detects cycles built by mutating inputs", () => {
    const a = node({ name: "a" }, () => 1);
    const b = node({ name: "b", inputs: { a } }, () => 2);
    (a.inputs as Record<string, unknown>).b = b;
    expect(() => new Graph([a, b])).toThrow(/cycle/);
  });

  test("explains a path through a missing value", async () => {
    const reader = node(
      { name: "reader", inputs: { x: Example.outputs.answer } },
      ({ x }) => x
    );
    await expect(new Graph([reader]).run({ run })).rejects.toThrow(
      /Cannot read "outputs" of example, which is undefined/
    );
  });
});

describe("LLM", () => {
  test("fills the prompt from its inputs and defaults to a score schema", async () => {
    const { model, calls } = fakeModel({ score: 0.9 });
    const correct = new LLM({
      name: "correct",
      model,
      prompt: [
        ["system", "You grade answers."],
        ["user", "Q: {{question}} A: {{answer}} Unknown: {{missing}}"],
      ],
      inputs: { question: Run.inputs.question, answer: Run.outputs },
    });
    const results = await new Graph([correct]).run({ run });
    expect(results.get(correct)).toEqual({ score: 0.9 });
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

  test("uses output schema keys as its outputs", () => {
    const { model } = fakeModel({});
    const json = new LLM({
      name: "json",
      model,
      prompt: "hi",
      outputSchema: {
        type: "object",
        properties: { verdict: { type: "boolean" }, why: { type: "string" } },
      },
    });
    const zod = new LLM({
      name: "zod",
      model,
      prompt: "hi",
      outputSchema: z.object({ grade: z.number() }),
    });
    const custom = new LLM({
      name: "custom",
      model,
      prompt: "hi",
      feedbackKey: "helpful",
    });
    expect(json.outputKeys).toEqual(["verdict", "why"]);
    expect(zod.outputKeys).toEqual(["grade"]);
    expect(custom.outputKeys).toEqual(["helpful"]);
  });
});

describe("asEvaluator", () => {
  const { model } = fakeModel({ score: 0.5, comment: "close", extra: true });
  const judge = new LLM({
    name: "judge",
    model,
    prompt: "{{answer}}",
    inputs: { answer: Run.outputs.answer },
    outputSchema: {
      type: "object",
      properties: {
        score: { type: "number" },
        comment: { type: "string" },
        extra: { type: "boolean" },
      },
    },
  });
  const passed = node(
    { name: "passed", inputs: { score: judge.outputs.score } },
    ({ score }) => ({ passed: score > 0.4 })
  );
  const bare = node({ name: "bare" }, () => 0.25);
  const many = node({ name: "many" }, () => ({ a: 1, b: 2 }));
  const graph = new Graph([judge, passed, bare, many]);

  test("reports score and comment for (run, example)", async () => {
    const evaluator = graph.asEvaluator(judge);
    expect(evaluator.name).toBe("judge");
    expect(await evaluator(run, example)).toEqual({
      score: 0.5,
      comment: "close",
    });
  });

  test("accepts LangSmith evaluate()'s single-object argument and a key", async () => {
    const evaluator = graph.asEvaluator(passed, { key: "passed" });
    expect(await evaluator({ ...run, run, example })).toEqual({
      score: true,
      key: "passed",
    });
  });

  test("uses a bare number or the only output as the score", async () => {
    expect(await graph.asEvaluator(bare)(run)).toEqual({ score: 0.25 });
  });

  test("rejects ambiguous outputs and nodes outside the graph", async () => {
    await expect(graph.asEvaluator(many)(run)).rejects.toThrow(
      /return a `score`/
    );
    const outside = node({ name: "outside" }, () => 1);
    expect(() => graph.asEvaluator(outside)).toThrow(/node in this graph/);
  });
});
