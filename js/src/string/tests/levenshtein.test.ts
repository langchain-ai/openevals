import * as ls from "langsmith/vitest";
import { expect } from "vitest";

import { levenshteinDistance } from "../levenshtein.js";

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

  ls.test("levenshtein ignores object key order", { inputs: {} }, async () => {
    const outputs = {
      city: "Paris",
      unit: "C",
      details: { lat: 48.85, lon: 2.35 },
    };
    const referenceOutputs = {
      unit: "C",
      details: { lon: 2.35, lat: 48.85 },
      city: "Paris",
    };
    const res = await levenshteinDistance({ outputs, referenceOutputs });

    expect(res.key).toBe("levenshtein_distance");
    expect(res.score).toBe(1.0);
  });

  ls.test(
    "levenshtein ignores the order of keys that collate as equal",
    { inputs: {} },
    async () => {
      // Different strings that localeCompare treats as the same key
      const decomposed = "Cafe\u0301";
      const composed = "Caf\u00e9";
      const outputs = { [decomposed]: "A", [composed]: "B" };
      const referenceOutputs = { [composed]: "B", [decomposed]: "A" };
      const res = await levenshteinDistance({ outputs, referenceOutputs });

      expect(res.key).toBe("levenshtein_distance");
      expect(res.score).toBe(1.0);
    }
  );
});
