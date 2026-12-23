import * as ls from "langsmith/vitest";
import { expect, it } from "vitest";

import { levenshteinDistance } from "../levenshtein.js";

it.each([
  ["", "", 1],
  ["", "text", 0],
  ["kitten", "sitting", 1 - 3 / 7],
  ["a".repeat(20000), "aaa", 1 - 19997 / 20000],
  ["🙂", "🙃", 0.5],
] as const)(
  "preserves normalized distance in both directions (%#)",
  async (a, b, score) => {
    for (const [outputs, referenceOutputs] of [
      [a, b],
      [b, a],
    ]) {
      const result = await levenshteinDistance({ outputs, referenceOutputs });
      expect(result.score).toBe(score);
    }
  }
);

ls.describe("Levenshtein Distance Tests", () => {
  ls.test("levenshtein with identical values", { inputs: {} }, async () => {
    const outputs = { a: 1, b: 2 };
    const referenceOutputs = { a: 1, b: 2 };
    const res = await levenshteinDistance({ outputs, referenceOutputs });

    expect(res.key).toBe("levenshtein_distance");
    expect(res.score).toBe(1.0);
  });

  ls.test("levenshtein with different values", { inputs: {} }, async () => {
    const outputs = { a: 1, b: 2 };
    const referenceOutputs = { a: 1, b: 3 };
    const res = await levenshteinDistance({ outputs, referenceOutputs });

    expect(res.key).toBe("levenshtein_distance");
    expect(res.score).toBeLessThan(1.0);
  });
});
