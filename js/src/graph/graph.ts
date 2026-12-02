/* eslint-disable @typescript-eslint/no-explicit-any */
import { traceable } from "langsmith/traceable";

import { type Context, GraphNode } from "./nodes.js";
import { type RefData, isNode } from "./ref.js";

export type GraphEvaluatorResult = {
  score: number | boolean;
  comment?: string;
  key?: string;
};

export type GraphEvaluator = (
  run: any,
  example?: any
) => Promise<GraphEvaluatorResult>;

function resolve(
  { root, path }: RefData,
  context: Context,
  results: Map<GraphNode, unknown>
): unknown {
  let value: any = isNode(root)
    ? results.get(root as GraphNode)
    : context[root];
  const walked: string[] = [isNode(root) ? `${root.name}.outputs` : root];
  for (const key of path) {
    if (value === null || value === undefined) {
      throw new Error(
        `Cannot read ${JSON.stringify(key)} of ${walked.join(".")}, which is ${value}`
      );
    }
    value = value[key];
    walked.push(key);
  }
  return value;
}

/**
 * An evaluator made of nodes. Each node runs after the nodes it reads.
 *
 * @example
 * const graph = new Graph([hasAnswer, correct, entry]);
 * export const evaluator = graph.asEvaluator(entry);
 */
export class Graph {
  /** The nodes in the order they run. */
  readonly order: GraphNode[] = [];

  constructor(nodes: GraphNode[]) {
    // Checked here so a mistake fails before any model is called.
    const names = new Set<string>();
    for (const step of nodes) {
      if (!isNode(step)) {
        throw new Error(
          "new Graph([...]) takes nodes made with node() or new LLM()"
        );
      }
      if (names.has(step.name)) {
        throw new Error(`Two nodes are named ${JSON.stringify(step.name)}`);
      }
      names.add(step.name);
    }
    for (const step of nodes) {
      for (const [key, { root, path }] of step.sources()) {
        if (!isNode(root)) continue;
        if (!nodes.includes(root as GraphNode)) {
          throw new Error(
            `Input ${JSON.stringify(key)} of ${JSON.stringify(step.name)} reads ` +
              `${JSON.stringify(root.name)}, which is not listed in the graph`
          );
        }
        const keys = (root as GraphNode).outputKeys;
        if (keys !== undefined && path.length > 0 && !keys.includes(path[0])) {
          throw new Error(
            `${JSON.stringify(root.name)} has no output ${JSON.stringify(path[0])}; ` +
              `it returns ${JSON.stringify([...keys].sort())}`
          );
        }
      }
    }

    const place = (step: GraphNode, path: GraphNode[]) => {
      if (path.includes(step)) throw new Error("new Graph([...]) has a cycle");
      if (this.order.includes(step)) return;
      for (const [, { root }] of step.sources()) {
        if (isNode(root)) place(root as GraphNode, [...path, step]);
      }
      this.order.push(step);
    };
    for (const step of nodes) place(step, []);
  }

  /**
   * Runs each node after the nodes it reads; returns each node's outputs.
   *
   * @example
   * const results = await graph.run({ run, example });
   * results.get(entry);
   */
  async run(context: Context = {}): Promise<Map<GraphNode, unknown>> {
    const results = new Map<GraphNode, unknown>();
    for (const step of this.order) {
      // Resolve inputs first so the trace shows only what this node reads,
      // not the whole context and every earlier node's outputs.
      const values: Record<string, unknown> = {};
      for (const [key, ref] of step.sources()) {
        values[key] = resolve(ref, context, results);
      }
      const traced = traceable(
        (inputs: Record<string, unknown>) => step.invoke(inputs),
        { name: step.name, run_type: step.runType }
      );
      results.set(step, await traced(values));
    }
    return results;
  }

  /**
   * A LangSmith evaluator that runs the graph and reports `node`'s outputs.
   *
   * The feedback is `node`'s `score` (and `comment`, if any), its only output,
   * or the number or boolean it returns. Without `key`, LangSmith names the
   * feedback.
   */
  asEvaluator(node: GraphNode, options: { key?: string } = {}): GraphEvaluator {
    if (!this.order.includes(node)) {
      throw new Error("asEvaluator needs a node in this graph");
    }
    const evaluator = async (
      run: any,
      example?: any
    ): Promise<GraphEvaluatorResult> => {
      // LangSmith's evaluate() passes `{ ...run, run, example, ... }`;
      // hosted code evaluators pass `(run, example)`.
      const actualRun = run?.run ?? run;
      const actualExample = example ?? run?.example;
      const outputs: any = (
        await this.run({ run: actualRun, example: actualExample })
      ).get(node);
      let score: unknown;
      if (typeof outputs === "number" || typeof outputs === "boolean") {
        score = outputs;
      } else if (outputs !== null && typeof outputs === "object") {
        const keys = Object.keys(outputs);
        if ("score" in outputs) score = outputs.score;
        else if (keys.length === 1) score = outputs[keys[0]];
        else {
          throw new Error(
            `${JSON.stringify(node.name)} returns ${JSON.stringify(keys.sort())}; ` +
              "return a `score` to use it as the evaluator's result"
          );
        }
      } else {
        throw new Error(
          `${JSON.stringify(node.name)} returned ${String(outputs)}; ` +
            "return `{ score, comment? }` to use it as the evaluator's result"
        );
      }
      const result: GraphEvaluatorResult = { score: score as number | boolean };
      if (
        outputs !== null &&
        typeof outputs === "object" &&
        "comment" in outputs
      ) {
        result.comment = outputs.comment;
      }
      if (options.key !== undefined) result.key = options.key;
      return result;
    };
    Object.defineProperty(evaluator, "name", { value: node.name });
    return evaluator;
  }
}
