import * as ls from "langsmith/vitest";
import { expect, expectTypeOf } from "vitest";
import { OpenAI } from "openai";
import { ChatOpenAI } from "@langchain/openai";

import { createLLMAsJudge } from "../llm.js";
import * as hub from "langchain/hub";
import { HumanMessage } from "@langchain/core/messages";

import { z } from "zod";
import {
  ChatPromptTemplate,
  HumanMessagePromptTemplate,
  StructuredPrompt,
} from "@langchain/core/prompts";
import { Client } from "langsmith";

async function pullTestPrompt<T extends ChatPromptTemplate>(
  name: string,
  prompt: T
) {
  if (process.env.GITHUB_EVENT_NAME === "pull_request") {
    // Exercise Hub deserialization without writing to a shared workspace.
    const client = new Client({
      fetchImplementation: async () =>
        Response.json({ commit_hash: "fixture", manifest: prompt }),
    });
    return hub.pull<T>(name, { client, skipCache: true });
  }

  const client = new Client();
  try {
    await client.pushPrompt(name, { object: prompt });
  } catch (error) {
    if (
      !(error instanceof Error) ||
      error.name !== "LangSmithConflictError" ||
      !error.message.includes("prompt has not changed")
    ) {
      throw error;
    }
  }
  return hub.pull<T>(name, { client, skipCache: true });
}

ls.describe("llm as judge", () => {
  const equality1MessagePrompt = ChatPromptTemplate.fromMessages([
    ["human", "Are these two equal? {inputs} {outputs}"],
  ]);

  const structuredEqualityPrompt = new StructuredPrompt({
    inputVariables: ["inputs", "outputs"],
    promptMessages: [
      HumanMessagePromptTemplate.fromTemplate(
        `Are these equal?

<item1>
{inputs}
</item1>

<item2>
{outputs}
</item2>`
      ),
    ],
    schema: {
      title: "score",
      description: "Get a score",
      type: "object",
      properties: {
        equality: {
          type: "boolean",
          description: "Whether the two items are equal",
        },
        justification: {
          type: "string",
          description: "Justification for your decision above",
        },
      },
      required: ["equality", "justification"],
      strict: true,
      additionalProperties: false,
    },
  });

  ls.test(
    "prompt hub prompt",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const client = new OpenAI();
      const evaluator = createLLMAsJudge({
        prompt: await pullTestPrompt(
          "equality-1-message",
          equality1MessagePrompt
        ),
        judge: client,
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      // assert TS type is not unknown
      expectTypeOf(result.score).toEqualTypeOf<number | boolean>();
      expect(result.score).toBeDefined();
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "prompt hub structured prompt",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: await pullTestPrompt(
          "simple-equality-structured",
          structuredEqualityPrompt
        ),
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.equality).toBe(true);
      expect(result.justification).toBeDefined();
    }
  );

  ls.test(
    "llm as judge OpenAI",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const client = new OpenAI();
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: client,
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBeDefined();
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge OpenAI no reasoning",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const client = new OpenAI();
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: client,
        model: "openai:gpt-6-luna",
        useReasoning: false,
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBeDefined();
      expect(result.comment).toBeUndefined();
    }
  );

  ls.test(
    "llm as judge OpenAI not equal",
    {
      inputs: { a: 1, b: 3 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const client = new OpenAI();
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: client,
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBe(false);
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge OpenAI not equal continuous",
    {
      inputs: { a: 1, b: 3 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const client = new OpenAI();
      const evaluator = createLLMAsJudge({
        prompt:
          "How equal are these two? If there are two props and one is equal and the other is not, return 0.5. {inputs} {outputs}",
        judge: client,
        model: "openai:gpt-6-luna",
        continuous: true,
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBeGreaterThan(0);
      expect(result.score).toBeLessThan(1);
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge LangChain",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: new ChatOpenAI({ model: "gpt-6-luna" }),
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBe(true);
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge LangChain messages array",
    {
      inputs: { messages: [new HumanMessage(JSON.stringify({ a: 1, b: 2 }))] },
    },
    async ({ inputs }) => {
      const outputs = {
        messages: [new HumanMessage(JSON.stringify({ a: 1, b: 3 }))],
      };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: new ChatOpenAI({ model: "gpt-6-luna" }),
      });
      const result = await evaluator({
        inputs: inputs.messages,
        outputs: outputs.messages,
      });
      expect(result).toBeDefined();
      expect(result.score).toBe(false);
    }
  );

  ls.test(
    "llm as judge LangChain messages object",
    {
      inputs: { messages: [new HumanMessage(JSON.stringify({ a: 1, b: 2 }))] },
    },
    async ({ inputs }) => {
      const outputs = {
        messages: [new HumanMessage(JSON.stringify({ a: 1, b: 3 }))],
      };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        judge: new ChatOpenAI({ model: "gpt-6-luna" }),
      });
      const result = await evaluator({
        inputs,
        outputs,
      });
      expect(result).toBeDefined();
      expect(result.score).toBe(false);
    }
  );

  ls.test(
    "llm as judge init_chat_model",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBe(true);
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge few shot examples",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two foo? {inputs} {outputs}",
        fewShotExamples: [
          {
            inputs: { a: 1, b: 2 },
            outputs: { a: 1, b: 2 },
            score: 0.0,
          },
          { inputs: { a: 1, b: 3 }, outputs: { a: 1, b: 2 }, score: 1.0 },
        ],
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBe(false);
      expect(result.comment).toBeDefined();
    }
  );

  ls.test(
    "llm as judge with custom JSON schema output schema",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        outputSchema: z.toJSONSchema(
          z
            .object({
              equality: z.boolean(),
              justification: z.string(),
            })
            .strict()
        ),
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.equality).toBe(true);
      expect(result.justification).toBeDefined();
    }
  );

  ls.test(
    "llm as judge with OpenAI client and custom JSON schema output schema",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        outputSchema: z.toJSONSchema(
          z
            .object({
              equality: z.boolean(),
              justification: z.string(),
            })
            .strict()
        ),
        judge: new OpenAI(),
        model: "gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.equality).toBe(true);
      expect(result.justification).toBeDefined();
    }
  );

  ls.test(
    "llm as judge with custom Zod output schema",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const evaluator = createLLMAsJudge({
        prompt: "Are these two equal? {inputs} {outputs}",
        outputSchema: z.object({
          equality: z.boolean(),
          justification: z.string(),
        }),
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.equality).toBe(true);
      expect(result.justification).toBeDefined();
    }
  );

  ls.test(
    "llm as judge with mustache prompt",
    {
      inputs: { a: 1, b: 2 },
    },
    async ({ inputs }) => {
      const outputs = { a: 1, b: 2 };
      const prompt = ChatPromptTemplate.fromMessages(
        [
          [
            "system",
            "You are an expert at determining if two objects are equal.",
          ],
          ["user", "Are these two equal? {{inputs}} {{outputs}}"],
        ],
        { templateFormat: "mustache" }
      );
      const evaluator = createLLMAsJudge({
        prompt,
        model: "openai:gpt-6-luna",
      });
      const result = await evaluator({ inputs, outputs });
      expect(result).toBeDefined();
      expect(result.score).toBe(true);
    }
  );
});
