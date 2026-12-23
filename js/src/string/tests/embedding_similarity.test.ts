import * as ls from "langsmith/vitest";
import { expect, it } from "vitest";
import { FakeEmbeddings } from "@langchain/core/utils/testing";
import { OpenAIEmbeddings } from "@langchain/openai";

import { createEmbeddingSimilarityEvaluator } from "../embedding_similarity.js";

it.each(["cosine", "dot_product"] as const)(
  "rejects mismatched dimensions in both orders for %s",
  async (algorithm) => {
    const embeddings = new FakeEmbeddings();
    embeddings.embedQuery = async (text) => (text === "short" ? [1] : [1, 2]);
    const evaluate = createEmbeddingSimilarityEvaluator({
      embeddings,
      algorithm,
    });

    for (const [outputs, referenceOutputs] of [
      ["short", "long"],
      ["long", "short"],
    ]) {
      await expect(evaluate({ outputs, referenceOutputs })).rejects.toThrow(
        /same dimension/
      );
    }
  }
);

ls.describe("Embedding Similarity Tests", () => {
  ls.test(
    "embedding similarity with identical values",
    { inputs: {} },
    async () => {
      const outputs = { a: 1, b: 2 };
      const referenceOutputs = { a: 1, b: 2 };
      const embeddingSimilarity = createEmbeddingSimilarityEvaluator({
        embeddings: new OpenAIEmbeddings({ model: "text-embedding-3-small" }),
      });
      const res = await embeddingSimilarity({ outputs, referenceOutputs });

      expect(res.key).toBe("embedding_similarity");
      expect(res.score).toBe(1.0);
    }
  );

  ls.test(
    "embedding similarity with different values",
    { inputs: {} },
    async () => {
      const outputs = { a: 1, b: 2 };
      const referenceOutputs = { a: 1, b: 3 };
      const embeddingSimilarity = createEmbeddingSimilarityEvaluator({
        embeddings: new OpenAIEmbeddings({ model: "text-embedding-3-small" }),
      });
      const res = await embeddingSimilarity({ outputs, referenceOutputs });

      expect(res.key).toBe("embedding_similarity");
      expect(res.score).toBeLessThan(1.0);
    }
  );
});
