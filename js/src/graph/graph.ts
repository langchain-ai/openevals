/* eslint-disable @typescript-eslint/no-explicit-any */
import { traceable } from "langsmith/traceable";

import type { EvaluatorResult } from "../types.js";
import { type EvaluatorNode, sourcesOf } from "./nodes.js";
import { type RefData, describeRef } from "./ref.js";

/**
 * What a graph evaluator reads: the `ctx` LangSmith passes to
 * `evaluate(ctx)`, or `{ run, example }`.
 */
export type EvaluatorContext = {
  run?: any;
  example?: any;
  thread?: any;
  trajectory?: any;
  [key: string]: any;
};

export type GraphEvaluatorResult = Pick<
  EvaluatorResult,
  "score" | "comment"
> & {
  key?: string;
};

/** Each node's outputs from one run of a graph. */
export type GraphResults = {
  get<O>(node: EvaluatorNode<O>): O;
};

type Plan = {
  nodes: readonly EvaluatorNode[];
  sources: Map<EvaluatorNode, [string, RefData][]>;
  traced: Map<
    EvaluatorNode,
    (values: Record<string, unknown>) => Promise<unknown>
  >;
};

/** Checks the nodes and puts each one after the nodes it reads. */
function plan(nodes: readonly EvaluatorNode[]): Plan {
  // Checked up front so a mistake fails before any model is called.
  const sources = new Map(
    nodes.map((step) => [step, sourcesOf(step)] as const)
  );
  const names = new Set<string>();
  for (const step of nodes) {
    if (names.has(step.name)) {
      throw new Error(`Two nodes are named ${JSON.stringify(step.name)}`);
    }
    names.add(step.name);
  }
  for (const [step, refs] of sources) {
    for (const [key, { root, path }] of refs) {
      if (root === null) continue;
      const parent = root as EvaluatorNode;
      if (!sources.has(parent)) {
        throw new Error(
          `Input ${JSON.stringify(key)} of ${JSON.stringify(step.name)} reads ` +
            `${JSON.stringify(parent.name)}, which is not in \`nodes\``
        );
      }
      if (
        parent.outputKeys &&
        path.length &&
        !parent.outputKeys.includes(path[0])
      ) {
        throw new Error(
          `${JSON.stringify(parent.name)} has no output ${JSON.stringify(path[0])}; ` +
            `it returns ${JSON.stringify([...parent.outputKeys].sort())}`
        );
      }
    }
  }

  const order: EvaluatorNode[] = [];
  const place = (step: EvaluatorNode, path: EvaluatorNode[]) => {
    if (path.includes(step)) throw new Error("The graph has a cycle");
    if (order.includes(step)) return;
    for (const [, { root }] of sources.get(step)!) {
      if (root !== null) place(root as EvaluatorNode, [...path, step]);
    }
    order.push(step);
  };
  for (const step of nodes) place(step, []);

  const traced = new Map(
    order.map((step) => [
      step,
      traceable((values: Record<string, unknown>) => step.invoke(values), {
        name: step.name,
        run_type: step.kind === "llm" ? "llm" : "chain",
      }),
    ])
  );
  return { nodes: order, sources, traced };
}

function resolve(
  data: RefData,
  context: EvaluatorContext,
  results: Map<EvaluatorNode, unknown>
): unknown {
  let value: any =
    data.root === null ? context : results.get(data.root as EvaluatorNode);
  data.path.forEach((key, i) => {
    if (value === null || value === undefined) {
      const at = describeRef({ root: data.root, path: data.path.slice(0, i) });
      throw new Error(
        `Cannot read ${JSON.stringify(key)} of ${at}, which is ${value}`
      );
    }
    value = value[key];
  });
  return value;
}

async function execute(
  { nodes, sources, traced }: Plan,
  context: EvaluatorContext
): Promise<GraphResults> {
  const results = new Map<EvaluatorNode, unknown>();
  for (const step of nodes) {
    // Resolve inputs first so the trace shows only what this node reads,
    // not the whole context and every earlier node's outputs.
    const values: Record<string, unknown> = {};
    for (const [key, data] of sources.get(step)!) {
      values[key] = resolve(data, context, results);
    }
    try {
      results.set(step, await traced.get(step)!(values));
    } catch (error) {
      const message = (error as Error)?.message ?? String(error);
      throw Object.assign(
        new Error(`Node ${JSON.stringify(step.name)} failed: ${message}`),
        { cause: error }
      );
    }
  }
  return { get: (step) => results.get(step) as any };
}

/**
 * Runs every node once, each after the nodes it reads, and returns each
 * node's outputs. Useful for debugging a graph.
 */
export async function runGraph(
  nodes: readonly EvaluatorNode[],
  context: EvaluatorContext
): Promise<GraphResults> {
  return execute(plan(nodes), context);
}

/**
 * An evaluator made of nodes. It runs every node, each after the nodes it
 * reads, and reports `entry`'s `score` (and `comment`, if any).
 *
 * @example
 * const evaluator = createGraphEvaluator({ nodes: [answer, correct, entry], entry });
 *
 * export async function evaluate(ctx) {
 *   return evaluator(ctx);
 * }
 */
export function createGraphEvaluator({
  nodes,
  entry,
  key,
}: {
  /** Every node in the graph. */
  nodes: readonly EvaluatorNode[];
  /** The node whose outputs are the evaluator's result. */
  entry: EvaluatorNode;
  /** The feedback key. Without it, LangSmith names the feedback. */
  key?: string;
}): (context: EvaluatorContext) => Promise<GraphEvaluatorResult> {
  const graph = plan(nodes);
  if (!graph.nodes.includes(entry)) {
    throw new Error("`entry` must be one of `nodes`");
  }
  const evaluator = async (
    context: EvaluatorContext
  ): Promise<GraphEvaluatorResult> => {
    const outputs: any = (await execute(graph, context)).get(entry);
    const keys = Object.keys(outputs ?? {});
    const score = keys.includes("score")
      ? outputs.score
      : keys.length === 1
        ? outputs[keys[0]]
        : undefined;
    if (typeof score !== "number" && typeof score !== "boolean") {
      throw new Error(
        `${JSON.stringify(entry.name)} returned ${JSON.stringify(outputs)}; ` +
          "return `{ score: number | boolean, comment?: string }`"
      );
    }
    const result: GraphEvaluatorResult = { score };
    if (keys.includes("comment")) result.comment = outputs.comment;
    if (key !== undefined) result.key = key;
    return result;
  };
  // Local `evaluate()` names feedback after the evaluator function.
  Object.defineProperty(evaluator, "name", { value: entry.name });
  return evaluator;
}
