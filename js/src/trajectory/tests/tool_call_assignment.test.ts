import { describe, expect, it } from "vitest";

import { createTrajectoryMatchEvaluator } from "../match.js";

const toolCall = (args: Record<string, unknown>) => ({
  function: { name: "search", arguments: JSON.stringify(args) },
});

const trajectory = (...toolCalls: ReturnType<typeof toolCall>[]) => [
  { role: "user", content: "Find the flights." },
  { role: "assistant", content: "", tool_calls: toolCalls },
];

const narrow = toolCall({ origin: "SFO" });
const broad = toolCall({ origin: "SFO", destination: "JFK" });

describe.each(["strict", "unordered", "subset", "superset"] as const)(
  "tool call assignment in %s mode",
  (trajectoryMatchMode) => {
    it("does not let call order decide a superset args match", async () => {
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode,
        toolArgsMatchMode: "superset",
      });
      const result = await evaluator({
        outputs: trajectory(broad, narrow),
        referenceOutputs: trajectory(narrow, broad),
      });
      expect(result.score).toBe(true);
    });

    it("does not let call order decide a subset args match", async () => {
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode,
        toolArgsMatchMode: "subset",
      });
      const result = await evaluator({
        outputs: trajectory(narrow, broad),
        referenceOutputs: trajectory(broad, narrow),
      });
      expect(result.score).toBe(true);
    });
  }
);

describe.each(["strict", "unordered", "superset"] as const)(
  "reusing a tool call in %s mode",
  (trajectoryMatchMode) => {
    it("does not let one output call satisfy two reference calls", async () => {
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode,
        toolArgsMatchMode: "superset",
      });
      const result = await evaluator({
        outputs: trajectory(broad, toolCall({ origin: "LAX" })),
        referenceOutputs: trajectory(narrow, narrow),
      });
      expect(result.score).toBe(false);
    });
  }
);

describe("matcher overrides", () => {
  it("use the same assignment", async () => {
    const evaluator = createTrajectoryMatchEvaluator({
      trajectoryMatchMode: "unordered",
      toolArgsMatchOverrides: {
        search: (output, reference) =>
          Object.entries(reference).every(
            ([key, value]) => output[key] === value
          ),
      },
    });
    const result = await evaluator({
      outputs: trajectory(broad, narrow),
      referenceOutputs: trajectory(narrow, broad),
    });
    expect(result.score).toBe(true);
  });
});

const countingMatcher = (
  match: (
    output: Record<string, unknown>,
    reference: Record<string, unknown>
  ) => boolean
) => {
  const calls: [Record<string, unknown>, Record<string, unknown>][] = [];
  const matcher = (
    output: Record<string, unknown>,
    reference: Record<string, unknown>
  ) => {
    calls.push([output, reference]);
    return match(output, reference);
  };
  return { matcher, calls };
};

const sameArgs = (
  output: Record<string, unknown>,
  reference: Record<string, unknown>
) => JSON.stringify(output) === JSON.stringify(reference);

describe("matcher call count", () => {
  it.each([32, 256])(
    "compares each of %i repeated calls once",
    async (count) => {
      const { matcher, calls } = countingMatcher(sameArgs);
      const repeated = trajectory(
        ...Array.from({ length: count }, () => toolCall({ origin: "SFO" }))
      );
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode: "superset",
        toolArgsMatchOverrides: { search: matcher },
      });
      const result = await evaluator({
        outputs: repeated,
        referenceOutputs: repeated,
      });
      expect(result.score).toBe(true);
      expect(calls).toHaveLength(count);
    }
  );

  it("compares each pair at most once when moving an assignment", async () => {
    const { matcher, calls } = countingMatcher((output, reference) =>
      Object.entries(reference).every(([key, value]) => output[key] === value)
    );
    const evaluator = createTrajectoryMatchEvaluator({
      trajectoryMatchMode: "superset",
      toolArgsMatchOverrides: { search: matcher },
    });
    const result = await evaluator({
      outputs: trajectory(broad, narrow),
      referenceOutputs: trajectory(narrow, broad),
    });
    expect(result.score).toBe(true);
    expect(calls.length).toBeLessThanOrEqual(4);
    expect(new Set(calls.map((c) => JSON.stringify(c))).size).toBe(
      calls.length
    );
  });

  it("stops at a reference call with no match", async () => {
    const { matcher, calls } = countingMatcher(sameArgs);
    const evaluator = createTrajectoryMatchEvaluator({
      trajectoryMatchMode: "superset",
      toolArgsMatchOverrides: { search: matcher },
    });
    const result = await evaluator({
      outputs: trajectory(
        ...Array.from({ length: 16 }, () => toolCall({ origin: "SFO" }))
      ),
      referenceOutputs: trajectory(
        toolCall({ origin: "LAX" }),
        ...Array.from({ length: 15 }, () => toolCall({ origin: "SFO" }))
      ),
    });
    expect(result.score).toBe(false);
    // Only the unmatched reference call is compared, once per output call
    expect(calls).toHaveLength(16);
  });
});
