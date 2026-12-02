/* eslint-disable @typescript-eslint/no-explicit-any */
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { initChatModel } from "langchain/chat_models/universal";
import type { z } from "zod";

import {
  NODE_BRAND,
  type ContextName,
  type NodeBrand,
  type Ref,
  type RefData,
  isNode,
  isRef,
  makeRef,
  refData,
} from "./ref.js";

/** What a node reads: a path (`Run.outputs.answer`) or another node's whole outputs. */
export type Input = Ref<any> | GraphNode<any>;

/** The value a node's function receives for each of its inputs. */
export type InputValues<I extends Record<string, Input>> = {
  [K in keyof I]: I[K] extends GraphNode<infer O>
    ? O
    : I[K] extends Ref<infer T>
      ? T
      : never;
};

export type Context = Partial<Record<ContextName, unknown>>;

export type NodeRunType = "chain" | "llm";

/** A step in a graph evaluator. Make one with `node(...)` or `new LLM(...)`. */
export abstract class GraphNode<O = any> implements NodeBrand {
  readonly [NODE_BRAND] = true as const;

  readonly name: string;

  readonly inputs: Record<string, Input>;

  /** The run type this node is traced as in LangSmith. */
  readonly runType: NodeRunType = "chain";

  /** The keys this node is known to return, when it declares them. */
  readonly outputKeys?: string[];

  /** A path into this node's outputs, like `facts.outputs.list`, for other nodes' inputs. */
  readonly outputs: Ref<O>;

  constructor(name: string, inputs: Record<string, Input> | undefined) {
    if (typeof name !== "string" || name.length === 0) {
      throw new Error("Every graph node needs a non-empty `name`");
    }
    this.name = name;
    this.inputs = inputs ?? {};
    this.outputs = makeRef<O>(this);
  }

  /** Where each input reads from, as `[inputName, ref]`. */
  sources(): [string, RefData][] {
    return Object.entries(this.inputs).map(([key, input]) => {
      if (isNode(input)) return [key, { root: input, path: [] }];
      if (isRef(input)) return [key, refData(input)];
      throw new Error(
        `Input ${JSON.stringify(key)} of node ${JSON.stringify(this.name)} must be ` +
          "a context path like `Run.outputs.answer` or another node"
      );
    });
  }

  /** @internal Called by `Graph.run` with this node's resolved inputs. */
  abstract invoke(values: Record<string, unknown>): Promise<O>;
}

export type NodeFn<I extends Record<string, Input>, O> = (
  values: InputValues<I>
) => O | Promise<O>;

class CodeNode<I extends Record<string, Input>, O> extends GraphNode<O> {
  constructor(
    name: string,
    inputs: I | undefined,
    private readonly fn: NodeFn<I, O>
  ) {
    super(name, inputs);
  }

  async invoke(values: Record<string, unknown>): Promise<O> {
    return this.fn(values as InputValues<I>);
  }
}

export type NodeOptions<I extends Record<string, Input>> = {
  /** Shown in LangSmith traces and in the graph view. Must be unique in a graph. */
  name: string;
  /** What the function receives: each key is a context path or another node. */
  inputs?: I;
};

/**
 * A code node: runs `fn` with the values its `inputs` point at.
 *
 * @example
 * const hasAnswer = node(
 *   { name: "has_answer", inputs: { answer: Run.outputs.answer } },
 *   ({ answer }) => ({ score: Boolean(answer) })
 * );
 */
export function node<O, I extends Record<string, Input> = Record<never, never>>(
  options: NodeOptions<I>,
  fn: NodeFn<I, O>
): GraphNode<Awaited<O>> {
  if (typeof fn !== "function") {
    throw new Error(
      `node(${JSON.stringify(options?.name)}) needs a function as its second argument`
    );
  }
  return new CodeNode(options.name, options.inputs, fn as any) as GraphNode<
    Awaited<O>
  >;
}

type JsonSchemaObject = {
  type?: "object";
  title?: string;
  properties: Record<string, unknown>;
  required?: string[];
  [key: string]: unknown;
};

export type PromptMessages = string | [role: string, text: string][];

export type LLMOptions<I extends Record<string, Input>> = {
  /** Shown in LangSmith traces and in the graph view. Must be unique in a graph. */
  name: string;
  /** A model name like `"openai:gpt-4.1-mini"`, or a LangChain chat model. */
  model: string | BaseChatModel;
  /** A user message, or `[role, text]` pairs. `{{key}}` is replaced with input `key`. */
  prompt: PromptMessages;
  inputs?: I;
  /** A JSON schema or Zod object for the result. Defaults to `{ [feedbackKey]: number }`. */
  outputSchema?: JsonSchemaObject | z.ZodObject<any>;
  /** The output key when there is no `outputSchema`. Defaults to `"score"`. */
  feedbackKey?: string;
};

function isZodObject(schema: unknown): schema is z.ZodObject<any> {
  return typeof (schema as any)?.parse === "function";
}

function fillTemplate(text: string, values: Record<string, unknown>): string {
  return text.replace(/\{\{(\w+)\}\}/g, (match, key: string) => {
    if (!(key in values)) return match;
    const value = values[key];
    return typeof value === "string" ? value : JSON.stringify(value);
  });
}

/**
 * A model node: asks a chat model for structured output, prompting it with
 * its inputs.
 *
 * @example
 * const correct = new LLM({
 *   name: "correct",
 *   model: "openai:gpt-4.1-mini",
 *   prompt: "Is {{answer}} a correct answer to {{question}}? Score 0 to 1.",
 *   inputs: { question: Run.inputs.question, answer: Run.outputs.answer },
 * });
 */
export class LLM<
  O = Record<string, any>,
  I extends Record<string, Input> = Record<string, Input>,
> extends GraphNode<O> {
  override readonly runType: NodeRunType = "llm";

  override readonly outputKeys: string[];

  private readonly model: string | BaseChatModel;

  private readonly prompt: PromptMessages;

  private readonly outputSchema?: JsonSchemaObject | z.ZodObject<any>;

  private readonly feedbackKey: string;

  constructor(options: LLMOptions<I>) {
    super(options.name, options.inputs);
    this.model = options.model;
    this.prompt = options.prompt;
    this.outputSchema = options.outputSchema;
    this.feedbackKey = options.feedbackKey ?? "score";
    if (this.outputSchema === undefined) {
      this.outputKeys = [this.feedbackKey];
    } else if (isZodObject(this.outputSchema)) {
      this.outputKeys = Object.keys(this.outputSchema.shape);
    } else {
      this.outputKeys = Object.keys(this.outputSchema.properties);
    }
  }

  /** The chat messages sent for these input values. */
  messages(
    values: Record<string, unknown>
  ): { role: string; content: string }[] {
    const prompt: [string, string][] =
      typeof this.prompt === "string" ? [["user", this.prompt]] : this.prompt;
    return prompt.map(([role, text]) => ({
      role,
      content: fillTemplate(text, values),
    }));
  }

  async invoke(values: Record<string, unknown>): Promise<O> {
    const chat =
      typeof this.model === "string"
        ? await initChatModel(this.model)
        : this.model;
    let schema: JsonSchemaObject | z.ZodObject<any> = this.outputSchema ?? {
      type: "object",
      properties: { [this.feedbackKey]: { type: "number" } },
      required: [this.feedbackKey],
    };
    if (!isZodObject(schema)) {
      schema = { title: "result", ...schema };
    }
    const result = await chat
      .withStructuredOutput(schema as Record<string, any>)
      .invoke(this.messages(values) as any);
    return result as O;
  }
}
