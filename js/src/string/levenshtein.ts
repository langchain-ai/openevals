import { EvaluatorResult } from "../types.js";
import { _runEvaluator } from "../utils.js";

function scorer(outputs: unknown, referenceOutputs: unknown): number {
  if (outputs === null || referenceOutputs === null) {
    throw new Error(
      "Levenshtein distance requires both outputs and reference_outputs"
    );
  }

  // Convert to strings if needed
  const outputStr =
    typeof outputs === "string" ? outputs : JSON.stringify(outputs);
  const referenceStr =
    typeof referenceOutputs === "string"
      ? referenceOutputs
      : JSON.stringify(referenceOutputs);

  // Keep the shorter string on the stored row. Index by UTF-16 code
  // units as before, so the distance and its denominator use the same unit.
  const [longer, shorter] =
    outputStr.length >= referenceStr.length
      ? [outputStr, referenceStr]
      : [referenceStr, outputStr];
  if (longer === shorter) return 1;
  if (!shorter.length) return 0;

  const row = Array.from({ length: shorter.length + 1 }, (_, j) => j);
  for (let i = 1; i <= longer.length; i++) {
    let diagonal = row[0];
    row[0] = i;
    for (let j = 1; j <= shorter.length; j++) {
      const above = row[j];
      row[j] =
        longer[i - 1] === shorter[j - 1]
          ? diagonal
          : 1 + Math.min(above, row[j - 1], diagonal);
      diagonal = above;
    }
  }
  return 1 - row[shorter.length] / longer.length;
}

/**
 * Evaluates the actual output and reference output for similarity by Levenshtein distance.
 * @param options - The options object containing outputs and reference outputs
 * @returns EvaluatorResult containing match result with score between 0.0 and 1.0,
 * where 1.0 indicates an exact match and lower values indicate greater differences
 */
export async function levenshteinDistance(params: {
  outputs: unknown;
  referenceOutputs?: unknown;
}): Promise<EvaluatorResult> {
  const { outputs, referenceOutputs } = params;

  const getScore = () => scorer(outputs, referenceOutputs);

  return _runEvaluator(
    "levenshtein_distance",
    getScore,
    "levenshtein_distance"
  );
}
