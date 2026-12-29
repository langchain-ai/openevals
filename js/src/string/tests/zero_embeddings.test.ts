import { Embeddings } from "@langchain/core/embeddings";
import { expect, test } from "vitest";

import { createEmbeddingSimilarityEvaluator } from "../embedding_similarity.js";

class TestEmbeddings extends Embeddings {
  async embedQuery(text: string) {
    return [Number(text === "x"), Number(text === "y")];
  }

  async embedDocuments(texts: string[]) {
    return Promise.all(texts.map((text) => this.embedQuery(text)));
  }
}

const embeddings = new TestEmbeddings({});
const cosine = createEmbeddingSimilarityEvaluator({ embeddings });

test.each([
  ["zero", "x"],
  ["x", "zero"],
  ["zero", "zero"],
])(
  "cosine rejects zero embeddings for %s and %s",
  async (outputs, referenceOutputs) => {
    await expect(cosine({ outputs, referenceOutputs })).rejects.toThrow(
      "non-zero embeddings"
    );
  }
);

test("zero similarity is valid", async () => {
  const dot = createEmbeddingSimilarityEvaluator({
    embeddings,
    algorithm: "dot_product",
  });
  expect((await cosine({ outputs: "x", referenceOutputs: "y" })).score).toBe(0);
  expect((await dot({ outputs: "zero", referenceOutputs: "x" })).score).toBe(0);
});
