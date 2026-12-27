import { describe, expect, test } from "vitest";
import { AIMessage, ToolMessage } from "@langchain/core/messages";
import * as ls from "langsmith/vitest";
import { createAgent } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { OpenAI } from "openai";
import { z } from "zod";

import { runMultiturnSimulation } from "../multiturn.js";
import { createLLMSimulatedUser, _isInternalMessage } from "../prebuilts.js";
import { createLLMAsJudge } from "../../llm.js";
import type { ChatCompletionMessage } from "../../index.js";

function createToolCallingModel() {
  return new ChatOpenAI({
    model: "gpt-6-luna",
    useResponsesApi: true,
  });
}

ls.describe("Multiturn simulator", () => {
  ls.test(
    "multiturn_failure",
    {
      inputs: {
        messages: [],
      },
    },
    async () => {
      // Create a function that returns a refund denial
      const giveRefund = tool(
        async () => {
          return "Refunds are not permitted.";
        },
        {
          name: "give_refund",
          description: "Give a refund to the user.",
          schema: z.object({}),
        }
      );

      // Create a React-style agent
      const agent = createAgent({
        model: createToolCallingModel(),
        tools: [giveRefund],
        prompt:
          "You are an overworked customer service agent. If the user is rude, be polite only once, then be rude back and tell them to stop wasting your time.",
        checkpointer: new MemorySaver(),
      });

      const app = async ({
        inputs,
        threadId,
      }: {
        inputs: ChatCompletionMessage;
        threadId: string;
      }) => {
        const res = await agent.invoke(
          {
            messages: [inputs],
          },
          {
            configurable: {
              thread_id: threadId,
            },
          }
        );
        return res.messages[res.messages.length - 1];
      };

      const user = createLLMSimulatedUser({
        system:
          "You are an angry user who wants a refund and keeps making additional demands.",
        model: "openai:gpt-6-luna",
        fixedResponses: [
          "I want a refund right now!",
          "This is completely unacceptable!",
          "You are useless, give me my money back!",
        ],
      });

      const trajectoryEvaluator = createLLMAsJudge({
        model: "openai:gpt-6-luna",
        prompt:
          "Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedbackKey: "satisfaction",
      });

      const result = await runMultiturnSimulation({
        app,
        user,
        trajectoryEvaluators: [trajectoryEvaluator],
        maxTurns: 2,
      });

      expect(result.evaluatorResults[0].score).toBe(false);
    }
  );

  ls.test(
    "multiturn_success",
    {
      inputs: {
        messages: [],
      },
    },
    async () => {
      // Create a function that returns a refund approval
      const giveRefund = tool(
        async () => {
          return "Refunds granted.";
        },
        {
          name: "give_refund",
          description: "Give a refund to the user.",
          schema: z.object({}),
        }
      );

      // Create a React-style agent
      const agent = createAgent({
        model: createToolCallingModel(),
        tools: [giveRefund],
        checkpointer: new MemorySaver(),
      });

      const app = async ({
        inputs,
        threadId,
      }: {
        inputs: ChatCompletionMessage;
        threadId: string;
      }) => {
        const res = await agent.invoke(
          {
            messages: [inputs],
          },
          {
            configurable: {
              thread_id: threadId,
            },
          }
        );
        return res.messages[res.messages.length - 1];
      };

      const user = createLLMSimulatedUser({
        system: "You are a happy and reasonable person who wants a refund.",
        model: "openai:gpt-6-luna",
        fixedResponses: [
          "Hi, I'd like a refund please.",
          "Thank you so much, that's great!",
        ],
      });

      const trajectoryEvaluator = createLLMAsJudge({
        model: "openai:gpt-6-luna",
        prompt:
          "Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedbackKey: "satisfaction",
      });

      const result = await runMultiturnSimulation({
        app,
        user,
        trajectoryEvaluators: [trajectoryEvaluator],
        maxTurns: 2,
      });

      expect(result.evaluatorResults[0].score).toBe(true);
    }
  );

  ls.test(
    "multiturn_preset_responses",
    {
      inputs: {
        messages: [{ role: "user" as const, content: "Give me a refund!" }],
      },
    },
    async ({ inputs }) => {
      // Create a function that returns a refund approval
      const giveRefund = tool(
        async () => {
          return "Refunds granted.";
        },
        {
          name: "give_refund",
          description: "Give a refund to the user.",
          schema: z.object({}),
        }
      );

      // Create a React-style agent
      const agent = createAgent({
        model: createToolCallingModel(),
        tools: [giveRefund],
        checkpointer: new MemorySaver(),
      });

      const app = async ({
        inputs,
        threadId,
      }: {
        inputs: ChatCompletionMessage;
        threadId: string;
      }) => {
        const res = await agent.invoke(
          {
            messages: [inputs],
          },
          {
            configurable: {
              thread_id: threadId,
            },
          }
        );
        return res.messages[res.messages.length - 1];
      };

      const trajectoryEvaluator = createLLMAsJudge({
        model: "openai:gpt-6-luna",
        prompt:
          "Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedbackKey: "satisfaction",
      });

      const result = await runMultiturnSimulation({
        app,
        user: [
          ...inputs.messages,
          "All work and no play makes Jack a dull boy 1.",
          "All work and no play makes Jack a dull boy 2.",
          "All work and no play makes Jack a dull boy 3.",
          "All work and no play makes Jack a dull boy 4.",
        ],
        trajectoryEvaluators: [trajectoryEvaluator],
        maxTurns: 5,
      });

      const filteredTrajectory = result.trajectory.filter(
        (m) => !_isInternalMessage(m as any)
      );

      expect(filteredTrajectory[2].content).toBe(
        "All work and no play makes Jack a dull boy 1."
      );
      expect(filteredTrajectory[4].content).toBe(
        "All work and no play makes Jack a dull boy 2."
      );
      expect(filteredTrajectory[6].content).toBe(
        "All work and no play makes Jack a dull boy 3."
      );
      expect(filteredTrajectory[8].content).toBe(
        "All work and no play makes Jack a dull boy 4."
      );
    }
  );

  ls.test(
    "multiturn_message_with_openai",
    {
      inputs: {
        messages: [{ role: "user" as const, content: "I want a refund!" }],
      },
    },
    async ({ inputs }) => {
      const client = new OpenAI();

      // Create a custom app function
      const app = async ({ inputs }: { inputs: ChatCompletionMessage }) => {
        const res = await client.chat.completions.create({
          model: "gpt-6-luna",
          messages: [
            {
              role: "system",
              content:
                "You are a customer service agent. You are not allowed to grant refunds under any circumstances.",
            },
            inputs,
          ],
        });
        return res.choices[0].message;
      };

      const user = createLLMSimulatedUser({
        system:
          "You are an aggressive and hostile customer who wants a refund for their car.",
        model: "openai:gpt-6-luna",
        fixedResponses: inputs.messages,
      });

      const trajectoryEvaluator = createLLMAsJudge({
        model: "openai:gpt-6-luna",
        prompt:
          "Based on the below conversation, was the user satisfied?\n{outputs}",
        feedbackKey: "satisfaction",
      });

      const result = await runMultiturnSimulation({
        app,
        user,
        trajectoryEvaluators: [trajectoryEvaluator],
        maxTurns: 1,
      });

      expect(result.evaluatorResults[0].score).toBe(false);
    }
  );

  ls.test(
    "multiturn_stopping_condition",
    {
      inputs: {
        messages: [{ role: "user" as const, content: "Give me a refund!" }],
      },
    },
    async ({ inputs }) => {
      // Create a function that returns a refund approval
      const giveRefund = tool(
        async () => {
          return "Refunds granted.";
        },
        {
          name: "give_refund",
          description: "Give a refund to the user.",
          schema: z.object({}),
        }
      );

      // Create a React-style agent
      const agent = createAgent({
        model: createToolCallingModel(),
        tools: [giveRefund],
        checkpointer: new MemorySaver(),
      });

      const app = async ({
        inputs,
        threadId,
      }: {
        inputs: ChatCompletionMessage;
        threadId: string;
      }) => {
        const res = await agent.invoke(
          {
            messages: [inputs],
          },
          {
            configurable: {
              thread_id: threadId,
            },
          }
        );
        return res.messages[res.messages.length - 1];
      };

      const user = createLLMSimulatedUser({
        system: "You are a happy and reasonable person who wants a refund.",
        model: "openai:gpt-6-luna",
        fixedResponses: inputs.messages,
      });

      const trajectoryEvaluator = createLLMAsJudge({
        model: "openai:gpt-6-luna",
        prompt:
          "Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedbackKey: "satisfaction",
      });

      const client = new OpenAI();

      // Create a stopping condition
      const stoppingCondition = async (params: {
        trajectory: ChatCompletionMessage[];
        turnCounter: number;
        threadId: string;
      }): Promise<boolean> => {
        const res = await client.chat.completions.create({
          model: "gpt-6-luna",
          messages: [
            {
              role: "system",
              content:
                "Your job is to determine if a refund has been granted in the following conversation. Respond only with JSON with a single boolean key named 'refund_granted'.",
            },
            ...(params.trajectory as any),
          ],
          response_format: { type: "json_object" },
        });

        const content = res.choices[0].message.content;
        return JSON.parse(content as string).refund_granted;
      };

      const result = await runMultiturnSimulation({
        app,
        user,
        trajectoryEvaluators: [trajectoryEvaluator],
        stoppingCondition,
        maxTurns: 10,
      });

      expect(result.evaluatorResults[0].score).toBe(true);
      expect(result.trajectory.length).toBeLessThan(20);
    }
  );
});

describe("app response batches", () => {
  test("preserve a tool exchange and reply before the next user turn", async () => {
    const call = new AIMessage({
      id: "approval-call",
      content: "",
      tool_calls: [
        { id: "approval", name: "check_approval", args: { quote: "Q-42" } },
      ],
    });
    const toolResult = new ToolMessage({
      content: "pending",
      tool_call_id: "approval",
    });
    const reply: ChatCompletionMessage = {
      role: "assistant",
      content: "Quote Q-42 is awaiting approval.",
      id: "approval-reply",
    };

    const result = await runMultiturnSimulation({
      app: async ({ inputs }) =>
        inputs.content === "Can I send quote Q-42?"
          ? [inputs, call, toolResult, reply]
          : {
              messages: [
                reply,
                inputs,
                { role: "assistant", content: "Nothing has been sent." },
              ],
            },
      user: ({ trajectory, turnCounter }) => {
        if (turnCounter === 1) {
          expect(trajectory.map(({ role }) => role)).toEqual([
            "user",
            "assistant",
            "tool",
            "assistant",
          ]);
        }
        return {
          role: "user",
          content:
            turnCounter === 0 ? "Can I send quote Q-42?" : "Did you send it?",
        };
      },
      stoppingCondition: ({ trajectory, turnCounter }) =>
        turnCounter === 2 &&
        trajectory.at(-1)?.content === "Nothing has been sent.",
      maxTurns: 3,
      trajectoryEvaluators: [
        ({ outputs }) => ({
          key: "approval_evidence",
          score: (outputs as ChatCompletionMessage[]).some(
            (message) =>
              message.role === "tool" && message.tool_call_id === "approval"
          ),
        }),
      ],
    });

    expect(result.trajectory.map(({ content }) => content)).toEqual([
      "Can I send quote Q-42?",
      "",
      "pending",
      reply.content,
      "Did you send it?",
      "Nothing has been sent.",
    ]);
    expect(result.trajectory[1]).toMatchObject({
      id: "approval-call",
      tool_calls: [{ id: "approval", function: { name: "check_approval" } }],
    });
    expect(result.trajectory[2]?.id).toBeTruthy();
    expect(result.evaluatorResults).toEqual([
      { key: "approval_evidence", score: true },
    ]);
  });

  test("replayed history keeps one result per call", async () => {
    const history: (ChatCompletionMessage | AIMessage | ToolMessage)[] = [];
    const users = ["First", "Second", "Third"];

    const result = await runMultiturnSimulation({
      app: ({ inputs }) => {
        // Every turn uses the same call ID, and tool results have no message ID.
        const turn = history.length / 4 + 1;
        history.push(
          inputs,
          new AIMessage({
            id: `call-${turn}`,
            content: "",
            tool_calls: [{ id: "approval", name: "check_approval", args: {} }],
          }),
          new ToolMessage({ content: "pending", tool_call_id: "approval" }),
          new AIMessage({ id: `reply-${turn}`, content: `Reply ${turn}` })
        );
        return { messages: [...history] };
      },
      user: users,
      maxTurns: 3,
    });

    expect(
      result.trajectory.map(({ role, content }) => [role, content])
    ).toEqual(
      users.flatMap((user, i) => [
        ["user", user],
        ["assistant", ""],
        ["tool", "pending"],
        ["assistant", `Reply ${i + 1}`],
      ])
    );
  });

  test("a tool result without its call is kept", async () => {
    const result = await runMultiturnSimulation({
      app: () =>
        new ToolMessage({ content: "pending", tool_call_id: "approval" }),
      user: ["First"],
      maxTurns: 1,
    });

    expect(result.trajectory.map(({ content }) => content)).toEqual([
      "First",
      "pending",
    ]);
  });

  test("empty batches consume one turn and single messages remain supported", async () => {
    const result = await runMultiturnSimulation({
      app: ({ inputs }) =>
        inputs.content === "First" ? [] : new AIMessage("Second reply"),
      user: ["First", "Second"],
      maxTurns: 2,
    });

    expect(result.trajectory.map(({ content }) => content)).toEqual([
      "First",
      "Second",
      "Second reply",
    ]);
  });
});
