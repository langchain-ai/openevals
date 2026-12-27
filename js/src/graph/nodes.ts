/* eslint-disable @typescript-eslint/no-explicit-any */
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { initChatModel } from "langchain/chat_models/universal";
import type { z } from "zod";

import { isZodSchema } from "../llm.js";
import {
  NODE_BRAND,
  type NodeBrand,
  type Ref,
  type RefData,
  isNode,
  isRef,
  makeRef,
  refData,
} from "./ref.js";

/** What a node reads: a path (`ref.run.outputs.answer`) or another node's whole outputs. */
export type Input = Ref<any> | EvaluatorNode<any>;

/** The value a node's function receives for each of its inputs. */
export type InputValues<I extends Record<string, Input>> = {
  [K in keyof I]: I[K] extends EvaluatorNode<infer O>
    ? O
    : I[K] extends Ref<infer T>
      ? T
      : never;
};

/** A step in a graph evaluator. Make one with `node(...)` or `llmNode(...)`. */
export abstract class EvaluatorNode<O = any> implements NodeBrand {
  readonly [NODE_BRAND] = true as const;

  readonly name: string;

  readonly description?: string;

  readonly inputs: Readonly<Record<string, Input>>;

  /** A path into this node's outputs, like `facts.outputs.list`, for other nodes' inputs. */
  readonly outputs: Ref<O>;

  /** @internal */
  abstract readonly kind: "code" | "llm";

  /** @internal The keys this node is known to return, when it declares them. */
  readonly outputKeys?: readonly string[];

  constructor(options: NodeOptions<Record<string, Input>>) {
    if (!options.name) {
      throw new Error("Every graph node needs a non-empty `name`");
    }
    this.name = options.name;
    this.description = options.description;
    this.inputs = options.inputs ?? {};
    this.outputs = makeRef<O>(this);
  }

  /** @internal Called with this node's resolved inputs. */
  abstract invoke(values: Record<string, unknown>): Promise<O>;
}

/** @internal Where each input of `step` reads from, as `[inputName, ref]`. */
export function sourcesOf(step: EvaluatorNode): [string, RefData][] {
  return Object.entries(step.inputs).map(([key, input]) => {
    if (isNode(input)) return [key, { root: input, path: [] }];
    if (isRef(input)) return [key, refData(input)];
    throw new Error(
      `Input ${JSON.stringify(key)} of ${JSON.stringify(step.name)} must be ` +
        "a path like `ref.run.outputs.answer` or another node"
    );
  });
}

export type NodeOptions<I extends Record<string, Input>> = {
  /** Identifies the node in traces and the graph view. Must be unique in a graph. */
  name: string;
  /** What the node checks, shown in the graph view. */
  description?: string;
  /** What the node reads: each key is a path or another node. */
  inputs?: I;
};

class CodeNode<O> extends EvaluatorNode<O> {
  readonly kind = "code";

  constructor(
    options: NodeOptions<Record<string, Input>>,
    private readonly fn: (values: any) => O | Promise<O>
  ) {
    super(options);
  }

  async invoke(values: Record<string, unknown>): Promise<O> {
    return this.fn(values);
  }
}

/**
 * A code node: runs `fn` with the values its `inputs` point at.
 *
 * @example
 * const hasAnswer = node(
 *   { name: "has_answer", inputs: { answer: ref.run.outputs.answer } },
 *   ({ answer }) => ({ score: Boolean(answer) })
 * );
 */
export function node<
  I extends Record<string, Input> = Record<never, never>,
  O = unknown,
>(
  options: NodeOptions<I>,
  fn: (values: InputValues<I>) => O | Promise<O>
): EvaluatorNode<Awaited<O>> {
  return new CodeNode(options, fn) as EvaluatorNode<Awaited<O>>;
}

type JsonSchemaObject = {
  properties: Record<string, unknown>;
  [key: string]: unknown;
};

type OutputSchema = JsonSchemaObject | z.ZodObject<any>;

/** What an `llmNode` returns for its `outputSchema`. */
export type LLMNodeOutput<S> =
  S extends z.ZodObject<any>
    ? z.infer<S>
    : S extends JsonSchemaObject
      ? Record<string, any>
      : { score: number };

export type LLMNodeOptions<
  I extends Record<string, Input>,
  S extends OutputSchema | undefined,
> = NodeOptions<I> & {
  /** A model name like `"openai:gpt-4.1-mini"`, or a LangChain chat model. */
  model: string | BaseChatModel;
  /** A user message, or `[role, text]` pairs. `{{key}}` is replaced with input `key`. */
  prompt: string | [role: string, text: string][];
  /** A Zod object or JSON schema for the result. Defaults to `{ score: number }`. */
  outputSchema?: S;
};

function fillTemplate(text: string, values: Record<string, unknown>): string {
  return text.replace(/\{\{(\w+)\}\}/g, (match, key: string) => {
    if (!(key in values)) return match;
    const value = values[key];
    return typeof value === "string" ? value : JSON.stringify(value);
  });
}

const DEFAULT_SCHEMA = {
  type: "object",
  properties: { score: { type: "number" } },
  required: ["score"],
};

class LLMNode<O> extends EvaluatorNode<O> {
  readonly kind = "llm";

  override readonly outputKeys: readonly string[];

  private chat?: Promise<BaseChatModel>;

  constructor(private readonly options: LLMNodeOptions<any, any>) {
    super(options);
    const schema = options.outputSchema;
    if (schema === undefined) this.outputKeys = ["score"];
    else if (isZodSchema(schema)) this.outputKeys = Object.keys(schema.shape);
    else this.outputKeys = Object.keys(schema.properties);
  }

  async invoke(values: Record<string, unknown>): Promise<O> {
    const { model, prompt, outputSchema } = this.options;
    this.chat ??=
      typeof model === "string"
        ? (initChatModel(model) as Promise<BaseChatModel>)
        : Promise.resolve(model);
    const schema = outputSchema ?? DEFAULT_SCHEMA;
    const messages = (
      typeof prompt === "string" ? [["user", prompt]] : prompt
    ).map(([role, text]) => ({ role, content: fillTemplate(text, values) }));
    return (await this.chat)
      .withStructuredOutput(
        isZodSchema(schema) ? schema : { title: "result", ...schema }
      )
      .invoke(messages as any) as Promise<O>;
  }
}

/**
 * A model node: asks a chat model for structured output, prompting it with
 * its inputs.
 *
 * @example
 * const correct = llmNode({
 *   name: "correct",
 *   model: "openai:gpt-4.1-mini",
 *   prompt: "Is {{answer}} a correct answer to {{question}}? Score 0 to 1.",
 *   inputs: { question: ref.run.inputs.question, answer: ref.run.outputs.answer },
 * });
 */
export function llmNode<
  I extends Record<string, Input> = Record<never, never>,
  S extends OutputSchema | undefined = undefined,
>(options: LLMNodeOptions<I, S>): EvaluatorNode<LLMNodeOutput<S>> {
  return new LLMNode(options);
}
