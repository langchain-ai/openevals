import { Embeddings } from "@langchain/core/embeddings";
import { describe, expect, test } from "vitest";
import { createEmbeddingSimilarityEvaluator } from "../embedding_similarity.js";

class FakeEmbeddings extends Embeddings {
  constructor(
    private readonly received: number[],
    private readonly expected: number[]
  ) {
    super({});
  }

  async embedQuery(text: string): Promise<number[]> {
    return text === "actual" ? this.received : this.expected;
  }

  async embedDocuments(texts: string[]): Promise<number[][]> {
    return Promise.all(texts.map((text) => this.embedQuery(text)));
  }
}

describe.each(["cosine", "dot_product"] as const)(
  "%s embedding similarity",
  (algorithm) => {
    test.each([
      [
        [1, 2],
        [1, 2, 3],
      ],
      [
        [1, 2, 3],
        [1, 2],
      ],
    ])(
      "rejects mismatched dimensions for %j and %j",
      async (received, expected) => {
        const evaluator = createEmbeddingSimilarityEvaluator({
          embeddings: new FakeEmbeddings(received, expected),
          algorithm,
        });

        await expect(
          evaluator({ outputs: "actual", referenceOutputs: "reference" })
        ).rejects.toThrow(`got ${received.length} and ${expected.length}`);
      }
    );

    test("preserves the score for matching dimensions", async () => {
      const evaluator = createEmbeddingSimilarityEvaluator({
        embeddings: new FakeEmbeddings([1, 2], [1, 2]),
        algorithm,
      });

      const result = await evaluator({
        outputs: "actual",
        referenceOutputs: "reference",
      });
      expect(result.score).toBe(algorithm === "cosine" ? 1 : 5);
    });
  }
);
