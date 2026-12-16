import type {
  ChatCompletionMessage,
  ToolArgsMatchMode,
  ToolArgsMatchOverrides,
} from "../types.js";
import { _scorer as strictScorer } from "./strict.js";

export async function _scorer({
  outputs,
  referenceOutputs,
  toolArgsMatchMode,
  toolArgsMatchOverrides,
}: {
  outputs: ChatCompletionMessage[];
  referenceOutputs: ChatCompletionMessage[];
  toolArgsMatchMode: ToolArgsMatchMode;
  toolArgsMatchOverrides?: ToolArgsMatchOverrides;
}): Promise<boolean> {
  const referenceTurns = referenceOutputs.filter(
    (message) => message.role === "assistant" && message.tool_calls?.length
  );
  if (!referenceTurns.length) {
    throw new Error(
      "Ordered superset trajectory match requires a reference with tool calls"
    );
  }

  let nextReference = 0;
  for (const message of outputs) {
    if (message.role !== "assistant" || !message.tool_calls?.length) continue;
    if (
      await strictScorer({
        outputs: [message],
        referenceOutputs: [referenceTurns[nextReference]],
        toolArgsMatchMode,
        toolArgsMatchOverrides,
      })
    ) {
      nextReference += 1;
      if (nextReference === referenceTurns.length) return true;
    }
  }
  return false;
}
