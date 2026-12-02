/* eslint-disable @typescript-eslint/no-explicit-any */

const REF = Symbol.for("openevals.graph.ref");
const NODE: unique symbol = Symbol.for("openevals.graph.node");

/** The names of the things a graph evaluates, as passed to `graph.run(...)`. */
export type ContextName = "run" | "example" | "thread" | "trajectory";

/** Marks a node so it can be told apart without `instanceof`. */
export interface NodeBrand {
  readonly [NODE]: true;
  readonly name: string;
}

export type RefData = {
  /** A context name like `"run"`, or the node whose outputs this reads. */
  root: ContextName | NodeBrand;
  path: string[];
};

declare const VALUE: unique symbol;

type IsAny<T> = 0 extends 1 & T ? true : false;

type RefFields<T> =
  IsAny<T> extends true
    ? { readonly [key: string]: Ref<any> }
    : T extends readonly (infer Item)[]
      ? { readonly [index: number]: Ref<Item> }
      : T extends object
        ? { readonly [K in keyof T]-?: Ref<NonNullable<T[K]>> }
        : unknown;

/**
 * A path into the evaluated context (`Run.outputs.answer`) or into a node's
 * outputs (`facts.outputs.list`). Read a field to extend the path.
 */
export type Ref<T = any> = { readonly [VALUE]?: T } & RefFields<T>;

export function isRef(value: unknown): value is Ref {
  return (
    (typeof value === "object" || typeof value === "function") &&
    value !== null &&
    (value as any)[REF] !== undefined
  );
}

export function isNode(value: unknown): value is NodeBrand {
  return (
    typeof value === "object" && value !== null && (value as any)[NODE] === true
  );
}

export function refData(ref: Ref): RefData {
  return (ref as any)[REF];
}

export function makeRef<T = any>(
  root: RefData["root"],
  path: string[] = []
): Ref<T> {
  const data: RefData = { root, path };
  return new Proxy(Object.create(null), {
    get(_target, prop) {
      if (prop === REF) return data;
      // Symbols and `then` are read by runtimes (await, inspection), not by users.
      if (typeof prop === "symbol" || prop === "then") return undefined;
      return makeRef(root, [...path, prop]);
    },
  });
}

export { NODE as NODE_BRAND };

/** The run being evaluated: its `inputs`, `outputs`, and other fields. */
export const Run: Ref<any> = /* #__PURE__ */ makeRef("run");
/** The dataset example, if any: its `inputs`, `outputs` (reference outputs) and `metadata`. */
export const Example: Ref<any> = /* #__PURE__ */ makeRef("example");
/** The thread being evaluated, for multi-turn evaluators. */
export const Thread: Ref<any> = /* #__PURE__ */ makeRef("thread");
/** The agent trajectory being evaluated. */
export const Trajectory: Ref<any> = /* #__PURE__ */ makeRef("trajectory");

export function describeRef(ref: Ref): string {
  const { root, path } = refData(ref);
  const head = isNode(root) ? `${root.name}.outputs` : root;
  return [head, ...path].join(".");
}
