import {
  ChatCompletionMessage,
  ToolArgsMatchMode,
  ToolArgsMatchOverrides,
  ToolArgsMatcher,
} from "../types.js";
import { _deepEqual } from "../utils.js";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function _normalizeToolCall(toolCall: Record<string, any>): {
  name: string;
  args: Record<string, unknown>;
} {
  if (
    "function" in toolCall &&
    toolCall.function != null &&
    typeof toolCall.function === "object" &&
    typeof toolCall.function.arguments === "string"
  ) {
    return {
      name: toolCall.function.name,
      args: JSON.parse(toolCall.function.arguments),
    };
  }
  return toolCall as { name: string; args: Record<string, unknown> };
}

function _extractToolCalls(
  messages: ChatCompletionMessage[]
): { name: string; args: Record<string, unknown> }[] {
  const toolCalls: { name: string; args: Record<string, unknown> }[] = [];
  for (const message of messages) {
    if (message.tool_calls) {
      toolCalls.push(...message.tool_calls.map(_normalizeToolCall));
    }
  }
  return toolCalls;
}

async function _canAssignAll(
  refCount: number,
  outCount: number,
  matches: (refIdx: number, outIdx: number) => Promise<boolean>
): Promise<boolean> {
  // Each reference tool call needs its own output tool call. With a partial
  // args match, the first output call taken may be the only one that fits a
  // later reference call, so move earlier assignments when that frees a match.
  // A free output call is tried first, so the usual case compares each
  // reference call with one output call. Each pair is compared at most once.
  if (refCount > outCount) {
    return false;
  }
  const cache = new Map<number, boolean>();
  const cachedMatches = async (refIdx: number, outIdx: number) => {
    const key = refIdx * outCount + outIdx;
    let isMatch = cache.get(key);
    if (isMatch === undefined) {
      isMatch = await matches(refIdx, outIdx);
      cache.set(key, isMatch);
    }
    return isMatch;
  };

  const free = new Set<number>(Array.from({ length: outCount }, (_, i) => i));
  const assigned = new Map<number, number>();
  for (let start = 0; start < refCount; start++) {
    const queue = [start];
    // For each reference call reached, the assignment it was reached through
    const parent = new Map<number, [number, number] | null>([[start, null]]);
    let found = false;
    while (queue.length > 0 && !found) {
      let refIdx = queue.shift() as number;
      let outIdx: number | undefined;
      for (const candidate of free) {
        if (await cachedMatches(refIdx, candidate)) {
          outIdx = candidate;
          break;
        }
      }
      if (outIdx !== undefined) {
        // Shift each assignment along the path back to the start
        free.delete(outIdx);
        for (;;) {
          assigned.set(outIdx, refIdx);
          const step = parent.get(refIdx);
          if (!step) {
            break;
          }
          [refIdx, outIdx] = step;
        }
        found = true;
        break;
      }
      for (const [assignedOut, owner] of assigned) {
        if (!parent.has(owner) && (await cachedMatches(refIdx, assignedOut))) {
          parent.set(owner, [refIdx, assignedOut]);
          queue.push(owner);
        }
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

export async function _isTrajectorySuperset(
  outputs: ChatCompletionMessage[],
  referenceOutputs: ChatCompletionMessage[],
  toolArgsMatchMode: ToolArgsMatchMode,
  toolArgsMatchOverrides?: ToolArgsMatchOverrides,
  // Set when the caller passes the reference trajectory as `outputs` and the
  // model trajectory as `referenceOutputs`, so tool args matchers still receive
  // the model's args first and the reference's args second.
  swapped = false
): Promise<boolean> {
  const outputToolCalls = _extractToolCalls(outputs);
  const referenceToolCalls = _extractToolCalls(referenceOutputs);

  const matches = async (refIdx: number, outIdx: number): Promise<boolean> => {
    const refCall = referenceToolCalls[refIdx];
    const outCall = outputToolCalls[outIdx];
    // Names must match
    if (refCall.name !== outCall.name) {
      return false;
    }
    // Check tool args according to match mode
    const matcher = _getMatcherForToolName(
      refCall.name,
      toolArgsMatchMode,
      toolArgsMatchOverrides
    );
    return Boolean(
      swapped
        ? await matcher(refCall.args, outCall.args)
        : await matcher(outCall.args, refCall.args)
    );
  };

  return _canAssignAll(
    referenceToolCalls.length,
    outputToolCalls.length,
    matches
  );
}

function _exactMatch(
  toolCall: Record<string, unknown>,
  referenceToolCall: Record<string, unknown>
): boolean {
  return _deepEqual(toolCall, referenceToolCall);
}

function _ignoreMatch(
  _toolCall: Record<string, unknown>,
  _referenceToolCall: Record<string, unknown>
): boolean {
  return true;
}

function _subsetMatch(
  toolCall: Record<string, unknown>,
  referenceToolCall: Record<string, unknown>
): boolean {
  // Every key-value pair in toolCall must exist in referenceToolCall with the same value
  return Object.entries(toolCall).every(
    ([key, value]) =>
      key in referenceToolCall && _deepEqual(referenceToolCall[key], value)
  );
}

function _supersetMatch(
  toolCall: Record<string, unknown>,
  referenceToolCall: Record<string, unknown>
): boolean {
  // Every key-value pair in referenceToolCall must exist in toolCall with the same value
  return Object.entries(referenceToolCall).every(
    ([key, value]) => key in toolCall && _deepEqual(toolCall[key], value)
  );
}

function _getMatcherForComparisonMode(
  mode: ToolArgsMatchMode
): ToolArgsMatcher {
  if (mode === "exact") {
    return _exactMatch;
  } else if (mode === "subset") {
    return _subsetMatch;
  } else if (mode === "superset") {
    return _supersetMatch;
  } else {
    return _ignoreMatch;
  }
}

function _getPartialMatcherOnKeys(keys: string[]): ToolArgsMatcher {
  const missing = Symbol("missing");

  const getNestedValue = (
    d: Record<string, unknown>,
    keyPath: string
  ): unknown | typeof missing => {
    let current: unknown = d;
    for (const part of keyPath.split(".")) {
      if (current && typeof current === "object" && part in current) {
        current = current[part as keyof typeof current];
      } else {
        return missing;
      }
    }
    return current;
  };

  return (
    outputCall: Record<string, unknown>,
    referenceCall: Record<string, unknown>
  ): boolean => {
    return keys.every((key) => {
      const nestedOutputValue = getNestedValue(outputCall, key);
      const nestedReferenceValue = getNestedValue(referenceCall, key);
      return (
        nestedOutputValue !== missing &&
        nestedReferenceValue !== missing &&
        _deepEqual(nestedOutputValue, nestedReferenceValue)
      );
    });
  };
}

export function _getMatcherForToolName(
  toolCallName: string,
  toolArgsMatchMode: ToolArgsMatchMode,
  toolArgsMatchOverrides?: ToolArgsMatchOverrides
): ToolArgsMatcher {
  let matcher = _getMatcherForComparisonMode(toolArgsMatchMode);

  if (toolArgsMatchOverrides && toolCallName in toolArgsMatchOverrides) {
    const override = toolArgsMatchOverrides[toolCallName];

    if (typeof override === "string") {
      matcher = _getMatcherForComparisonMode(override);
    } else if (typeof override === "function") {
      matcher = override;
    } else if (Array.isArray(override)) {
      matcher = _getPartialMatcherOnKeys(override);
    }
  }

  return matcher;
}

export function _chatCompletionMessagesToString(
  messages: ChatCompletionMessage[]
): string {
  function formatMessage(message: ChatCompletionMessage): string {
    let content = message.content ?? "";

    // Handle tool/function calls
    if (message.tool_calls) {
      const toolCallsStr = message.tool_calls
        .map((call: { function: { name: string; arguments: string } }) => {
          const func = call.function ?? {};
          return `<tool_call>\n<name>${func.name ?? ""}</name>\n<arguments>${func.arguments ?? ""}</arguments>\n</tool_call>`;
        })
        .join("\n");

      content = content ? `${content}\n${toolCallsStr}` : toolCallsStr;
    }

    // Handle tool call results
    if (message.tool_call_id) {
      content = `<tool_result>\n<id>${message.tool_call_id}</id>\n<content>${content}</content>\n</tool_result>`;
    }

    return `<${message.role ?? ""}>\n${content}\n</${message.role ?? ""}>`;
  }

  return messages.map(formatMessage).join("\n\n");
}
