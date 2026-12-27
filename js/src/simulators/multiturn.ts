import { v4 as uuidv4 } from "uuid";
import { traceable } from "langsmith/traceable";
import type { BaseMessage } from "@langchain/core/messages";

import {
  ChatCompletionMessage,
  EvaluatorResult,
  SimpleEvaluator,
  Messages,
  MultiturnSimulationResult,
} from "../types.js";
import {
  _convertToOpenAIMessage,
  _normalizeToOpenAIMessagesList,
} from "../utils.js";

export { MultiturnSimulationResult };

type MultiturnAppResponse = Messages | Messages[] | { messages: Messages[] };

export type MultiturnSimulationParams = {
  app: (params: {
    inputs: ChatCompletionMessage;
    threadId: string;
  }) => MultiturnAppResponse | Promise<MultiturnAppResponse>;
  user:
    | ((params: {
        trajectory: ChatCompletionMessage[];
        turnCounter: number;
      }) =>
        | ChatCompletionMessage
        | BaseMessage
        | Promise<ChatCompletionMessage | BaseMessage>)
    | (string | Messages)[];
  maxTurns?: number;
  trajectoryEvaluators?: SimpleEvaluator[];
  stoppingCondition?: (params: {
    trajectory: ChatCompletionMessage[];
    turnCounter: number;
    threadId: string;
  }) => boolean | Promise<boolean>;
  referenceOutputs?: unknown;
  threadId?: string;
};

type MultiturnSimulatorTrajectory = Record<string, unknown> & {
  trajectory: ChatCompletionMessage[];
};

function _wrap<T extends Record<string, unknown>, Result>(
  app: (params: T) => Result,
  runName: string,
  threadId: string
) {
  const wrapper = (params: T) => {
    return app({ ...params, threadId });
  };
  return traceable(wrapper, { name: runName });
}

// Content block types accepted by the Chat Completions API.
const CHAT_COMPLETIONS_BLOCK_TYPES = new Set([
  "text",
  "image_url",
  "input_audio",
  "refusal",
  "audio",
  "file",
]);

// Responses API models can return content blocks such as "reasoning" and
// "function_call" that Chat Completions rejects. Tool calls are kept in
// "tool_calls", so drop these blocks to keep the trajectory valid model input.
function _stripUnsupportedBlocks(
  message: ChatCompletionMessage
): ChatCompletionMessage {
  const content = (message as { content?: unknown }).content;
  if (!Array.isArray(content)) {
    return message;
  }
  const filtered = content.filter(
    (block) =>
      typeof block !== "object" ||
      block === null ||
      CHAT_COMPLETIONS_BLOCK_TYPES.has(
        String((block as { type?: unknown }).type)
      )
  );
  if (filtered.length === content.length) {
    return message;
  }
  return {
    ...message,
    content: filtered.length > 0 ? filtered : "",
  } as ChatCompletionMessage;
}

function _coerceAndAssignIdToMessage(
  message: ChatCompletionMessage | BaseMessage
): ChatCompletionMessage {
  const convertedMessage = _stripUnsupportedBlocks(
    _convertToOpenAIMessage(message)
  );
  if (convertedMessage.id === undefined) {
    return {
      ...convertedMessage,
      id: uuidv4(),
    };
  }
  return convertedMessage;
}

function _isAnswered(
  trajectory: ChatCompletionMessage[],
  toolCallId: unknown
): boolean {
  // Newest first: a provider may use the same call ID again in a later turn.
  for (let i = trajectory.length - 1; i >= 0; i -= 1) {
    const message = trajectory[i];
    if (message.role === "tool" && message.tool_call_id === toolCallId) {
      return true;
    }
    const { tool_calls: toolCalls } = message as {
      tool_calls?: { id?: string }[];
    };
    if (toolCalls?.some(({ id }) => id === toolCallId)) {
      return false;
    }
  }
  return false;
}

function _trajectoryReducer(
  currentTrajectory: MultiturnSimulatorTrajectory | null,
  newUpdate: MultiturnAppResponse,
  updateSource: "app" | "user",
  turnCounter: number
): MultiturnSimulatorTrajectory {
  function _combineMessages(
    left: Messages[] | Messages,
    right: Messages[] | Messages
  ): ChatCompletionMessage[] {
    // Coerce to list
    if (!Array.isArray(left)) {
      // eslint-disable-next-line no-param-reassign
      left = [left];
    }
    if (!Array.isArray(right)) {
      // eslint-disable-next-line no-param-reassign
      right = [right];
    }

    // Coerce to message
    const coercedLeft: ChatCompletionMessage[] = left.map((msg) =>
      _coerceAndAssignIdToMessage(msg)
    );

    // Merge
    const merged = [...coercedLeft];
    const mergedById: Record<string, number> = {};
    merged.forEach((m, i) => {
      if (m.id) {
        mergedById[m.id] = i;
      }
    });

    for (const msg of right) {
      const converted = _convertToOpenAIMessage(msg);
      // A tool result without an ID is a replay if its call has a result
      const isReplay =
        converted.role === "tool" &&
        converted.id === undefined &&
        _isAnswered(merged, converted.tool_call_id);
      const m = _coerceAndAssignIdToMessage(converted);
      if (!isReplay && m.id && mergedById[m.id] === undefined) {
        mergedById[m.id] = merged.length;
        merged.push(m);
      }
    }

    return merged;
  }

  if (currentTrajectory == null) {
    // eslint-disable-next-line no-param-reassign
    currentTrajectory = { trajectory: [] };
  }

  let coercedNewUpdate;
  try {
    coercedNewUpdate = _normalizeToOpenAIMessagesList(
      Array.isArray(newUpdate) || "messages" in newUpdate
        ? newUpdate
        : _convertToOpenAIMessage(newUpdate)
    );
  } catch {
    throw new Error(
      `Received unexpected trajectory update from '${updateSource}': ${JSON.stringify(newUpdate)}. Expected a message, list of messages, or dictionary with a 'messages' key containing messages.`
    );
  }
  return {
    trajectory: _combineMessages(
      currentTrajectory?.trajectory,
      coercedNewUpdate
    ),
    turnCounter,
  };
}

function _createStaticSimulatedUser(
  staticResponses: (string | Messages)[]
): (params: {
  trajectory: ChatCompletionMessage[];
  turnCounter: number;
  threadId: string;
}) => ChatCompletionMessage {
  return function _returnNextMessage(params: {
    trajectory: ChatCompletionMessage[];
    turnCounter: number;
    threadId: string;
  }): ChatCompletionMessage {
    const turns = params.turnCounter;
    if (turns === undefined || typeof turns !== "number") {
      throw new Error(
        "Internal error: Turn counter must be an integer in the trajectory."
      );
    }

    // First conversation turn is satisfied by the initial input
    if (turns >= staticResponses.length) {
      throw new Error(
        "Number of conversation turns is greater than the number of static user responses. Please reduce the number of turns or provide more responses."
      );
    }

    const nextResponse = staticResponses[turns];
    if (typeof nextResponse === "string") {
      return { role: "user", content: nextResponse, id: uuidv4() };
    }
    return _coerceAndAssignIdToMessage(nextResponse);
  };
}

/**
 * Run a simulation for multi-turn conversations between an application and a simulated user.
 *
 * This function runs a simulation between an app and
 * either a dynamic user simulator or a list of static user responses. The simulation supports
 * evaluation of conversation trajectories and customizable stopping conditions.
 *
 * Conversation trajectories are represented as lists of message objects with "role" and "content" keys.
 * The "app" param you provide will receive the next message in sequence as an input, and should
 * return a message, a list of messages, or an object with a `messages` list.
 * All app messages are merged in order and deduplicated by ID before the next user turn.
 *
 * Once "maxTurns" is reached or a provided stopping condition is met, the final trajectory
 * will be passed to provided trajectory evaluators, which will receive the final trajectory
 * as an "outputs" param.
 *
 * When calling the created simulator, you may also provide a "referenceOutputs" param,
 * which will be passed directly through to the provided evaluators.
 *
 * @param {Object} params - Configuration parameters for the simulator
 * @param {MultiturnSimulationParams["app"]} params.app - Your application. Receives the latest user message and thread ID.
 * @param {(params: {trajectory: ChatCompletionMessage[], turnCounter: number, threadId: string}) => ChatCompletionMessage | Promise<ChatCompletionMessage> | (string | Messages)[]} params.user - The simulated user. Can be:
 *        - A function that takes the current conversation trajectory and returns a message.
 *        - A list of strings or Messages representing static user responses
 * @param {number} [params.maxTurns] - Maximum number of conversation turns to simulate
 * @param {SimpleEvaluator[]} [params.trajectoryEvaluators] - Optional list of evaluator functions that assess the conversation
 *        trajectory. Each evaluator will receive the final trajectory of the conversation as
 *        a param named "outputs" and a param named "referenceOutputs" if provided.
 * @param {(params: {trajectory: ChatCompletionMessage[], turnCounter: number, threadId: string}) => boolean | Promise<boolean>} [params.stoppingCondition] - Optional callable that determines if the simulation should end early.
 *        Takes the current trajectory as input and returns a boolean.
 * @param {unknown} [params.referenceOutputs] - Optional reference outputs for evaluation
 * @param {string} [params.threadId] - Optional thread ID. If not provided, a random one will be generated.
 *
 * @returns Returns a Promise that resolves to a MultiturnSimulationResult containing:
 *     - evaluatorResults: List of results from trajectory evaluators
 *     - trajectory: The complete conversation trajectory
 *
 * @example
 * ```typescript
 * import { runMultiturnSimulation } from "openevals";
 *
 * // Create a simulator with static user responses
 * const result = runMultiturnSimulation({
 *   app: myChatApp,
 *   user: ["Hello!", "How are you?", "Goodbye"],
 *   maxTurns: 3,
 *   trajectoryEvaluators: [myEvaluator]
 * });
 * ```
 */
export const runMultiturnSimulation = async (
  params: MultiturnSimulationParams
) => {
  // Wrap at runtime to avoid side effects
  const runSimulator = traceable(
    async (params: MultiturnSimulationParams) => {
      if (params.threadId === undefined) {
        // eslint-disable-next-line no-param-reassign
        params.threadId = uuidv4();
      }
      const {
        app,
        user,
        maxTurns,
        trajectoryEvaluators,
        stoppingCondition,
        referenceOutputs,
        threadId,
      } = params;

      if (maxTurns === undefined && stoppingCondition === undefined) {
        throw new Error(
          "At least one of maxTurns or stoppingCondition must be provided."
        );
      }
      let turnCounter = 0;
      let currentReducedTrajectory: MultiturnSimulatorTrajectory = {
        trajectory: [],
        turnCounter: 0,
      };
      const wrappedApp = _wrap(app, "app", threadId);

      let wrappedSimulatedUser;
      if (Array.isArray(user)) {
        const staticResponses = user;
        const simulatedUser = _createStaticSimulatedUser(staticResponses);
        wrappedSimulatedUser = _wrap(simulatedUser, "simulated_user", threadId);
      } else {
        wrappedSimulatedUser = _wrap(user, "simulated_user", threadId);
      }

      // eslint-disable-next-line no-constant-condition
      while (true) {
        if (maxTurns !== undefined && turnCounter >= maxTurns) {
          break;
        }
        const rawInputs = await wrappedSimulatedUser({
          trajectory: currentReducedTrajectory.trajectory,
          turnCounter,
          threadId,
        });

        const currentInputs = _coerceAndAssignIdToMessage(rawInputs);

        currentReducedTrajectory = _trajectoryReducer(
          currentReducedTrajectory,
          currentInputs,
          "user",
          turnCounter
        );

        const rawOutputs = await wrappedApp({
          inputs: currentInputs,
          threadId,
        });

        turnCounter += 1;

        currentReducedTrajectory = _trajectoryReducer(
          currentReducedTrajectory,
          rawOutputs,
          "app",
          turnCounter
        );

        if (
          stoppingCondition !== undefined &&
          (await stoppingCondition({
            trajectory: currentReducedTrajectory.trajectory,
            turnCounter,
            threadId,
          }))
        ) {
          break;
        }
      }

      const results: EvaluatorResult[] = [];
      delete currentReducedTrajectory.turnCounter;

      for (const trajectoryEvaluator of trajectoryEvaluators || []) {
        try {
          const trajectoryEvalResults = await trajectoryEvaluator({
            outputs: currentReducedTrajectory.trajectory,
            referenceOutputs,
          });

          if (Array.isArray(trajectoryEvalResults)) {
            results.push(...trajectoryEvalResults);
          } else {
            results.push(trajectoryEvalResults);
          }
        } catch (e) {
          console.error(`Error in trajectory evaluator: ${e}`);
        }
      }

      return {
        trajectory: currentReducedTrajectory.trajectory,
        evaluatorResults: results,
      };
    },
    { name: "multiturn_simulation" }
  );

  return runSimulator(params);
};
