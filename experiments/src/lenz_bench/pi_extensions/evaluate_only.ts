/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under CC BY-NC 4.0. See the LICENSE file
 * in the root directory of this source tree.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFileSync } from "node:child_process";
import { Type } from "typebox";

type ConfigValue = number | string | boolean;
type EvaluateParams = { config: Record<string, ConfigValue> };

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "evaluate",
    label: "evaluate",
    description: "Run one real experiment on a configuration and return every outcome.",
    promptSnippet: "run one real experiment on a configuration",
    parameters: Type.Object({
      config: Type.Record(
        Type.String(),
        Type.Union([Type.Number(), Type.String(), Type.Boolean()]),
        { description: "Configuration keyed by the parameter names in the task" },
      ),
    }),
    async execute(
      _id: string,
      params: EvaluateParams,
      _signal: unknown,
      _update: unknown,
      context: { cwd: string },
    ) {
      try {
        const output = execFileSync("./evaluate", [JSON.stringify(params.config)], {
          cwd: context.cwd,
          encoding: "utf8",
          maxBuffer: 32 * 1024 * 1024,
        });
        return {
          content: [{ type: "text", text: output.trim() || "(empty)" }],
          details: {},
        };
      } catch (error: unknown) {
        const failure = error as {
          stdout?: string;
          stderr?: string;
          message?: string;
        };
        const text = `${failure.stdout ?? ""}${failure.stderr ?? ""}${failure.message ?? error}`.trim();
        return {
          content: [{ type: "text", text: text || "evaluate error" }],
          details: {},
          isError: true,
        };
      }
    },
  });
}
