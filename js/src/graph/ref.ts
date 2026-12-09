/* eslint-disable @typescript-eslint/no-explicit-any */

const REF = Symbol.for("openevals.graph.ref");
const NODE: unique symbol = Symbol.for("openevals.graph.node");

/** Marks a node so it can be told apart without `instanceof`. */
export interface NodeBrand {
  readonly [NODE]: true;
  readonly name: string;
}

export type RefData = {
  /** The node whose outputs this reads, or `null` for the evaluator context. */
  root: NodeBrand | null;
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
        ? { readonly [K in keyof T]-?: Ref<T[K]> }
        : unknown;

/**
 * A path into the evaluator context (`ref.run.outputs.answer`) or into a
 * node's outputs (`facts.outputs.list`). Read a field to extend the path.
 * A node receives the value at the path when it runs.
 */
export type Ref<T = any> = { readonly [VALUE]: T } & RefFields<NonNullable<T>>;

export function isRef(value: unknown): value is Ref {
  return typeof value === "object" && value !== null && REF in value;
}

export function isNode(value: unknown): value is NodeBrand {
  return typeof value === "object" && value !== null && NODE in value;
}

export function refData(ref: Ref): RefData {
  return (ref as any)[REF];
}

export function describeRef({ root, path }: RefData): string {
  return [root ? `${root.name}.outputs` : "ref", ...path].join(".");
}

export function makeRef<T = any>(
  root: NodeBrand | null,
  path: string[] = []
): Ref<T> {
  const data: RefData = { root, path };
  return new Proxy(Object.create(null), {
    has: (_target, prop) => prop === REF,
    get(_target, prop) {
      if (prop === REF) return data;
      if (prop === Symbol.toPrimitive || prop === "toJSON") {
        // Catches `${ref.run.outputs.answer}` in a prompt or template literal.
        return () => {
          throw new Error(
            `${describeRef(data)} is a reference, not a value. List it in a node's ` +
              "`inputs` and read it from the node function's argument, or as " +
              "{{key}} in an llmNode prompt."
          );
        };
      }
      if (typeof prop === "symbol") return undefined;
      return makeRef(root, [...path, prop]);
    },
  });
}

export { NODE as NODE_BRAND };

/**
 * The evaluator context: what LangSmith passes to `evaluate(ctx)`.
 * `ref.run.outputs.answer`, `ref.example.outputs`, `ref.thread`,
 * `ref.trajectory`, or `ref` itself for the whole context.
 */
export const ref: Ref<any> = /* #__PURE__ */ makeRef(null);
