import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { loadState, saveState, validateConfig, type RetroConfig } from "../extension/config.ts";
import { getRecentCommits } from "../extension/git.ts";
import piRetroExtension, {
  createPiAuthResolver,
  formatRetroStatus,
  handleConfigureTool,
  handleRetroCommand,
  inputWithDefault,
  renderRetroDiscussion,
  renderRetroEntry,
  type PiCommandContext,
  type PiExtensionAPI,
  type RetroDiscussionEntryData,
  type RetroRunEntryData,
} from "../extension/index.ts";
import { createFetchLlmClient, extractJson, type LlmClient, type LlmPrompt, type LlmStreamEvent } from "../extension/llm.ts";
import { estimateHistoricalSavings, formatRetroSummary, parseIssues, parseJudgeVerdict, parseProposals, parseSingleProposal, runRetro, loadCheckpoint, saveCheckpoint, type RetroProgress } from "../extension/retro.ts";
import { ensureSymlink, modelConfigFromRegistry, setupHarnessRepo } from "../extension/setup.ts";
import { loadEvalCases } from "../extension/bench.ts";

function setupFixture(): {
  rootDir: string;
  harnessRepo: string;
  sessionsDir: string;
  stateFile: string;
  configPath: string;
  config: RetroConfig;
} {
  const rootDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-e2e-"));
  const harnessRepo = path.join(rootDir, "harness");
  const sessionsDir = path.join(rootDir, "sessions");
  const stateFile = path.join(rootDir, "state.json");
  const configPath = path.join(rootDir, "pi-retro.json");

  fs.mkdirSync(path.join(harnessRepo, "skills"), { recursive: true });
  fs.mkdirSync(path.join(harnessRepo, "prompts"), { recursive: true });
  fs.writeFileSync(path.join(harnessRepo, "AGENTS.md"), "# Harness\n\nBe concise.\n", "utf8");
  fs.writeFileSync(path.join(harnessRepo, "DECISIONS.md"), "# Rejected Proposals\n", "utf8");

  execFileSync("git", ["init", "-b", "main"], { cwd: harnessRepo, stdio: "ignore" });
  execFileSync("git", ["config", "user.name", "pi-retro-test"], { cwd: harnessRepo, stdio: "ignore" });
  execFileSync("git", ["config", "user.email", "test@local"], { cwd: harnessRepo, stdio: "ignore" });
  execFileSync("git", ["add", "-A"], { cwd: harnessRepo, stdio: "ignore" });
  execFileSync("git", ["commit", "-m", "chore: init harness"], { cwd: harnessRepo, stdio: "ignore" });

  // Create a Pi v3 session with friction
  const projDir = path.join(sessionsDir, "my-project");
  fs.mkdirSync(projDir, { recursive: true });
  const sessionLines = [
    { type: "session", version: 3, id: "sess-abc", cwd: "/home/dev/app", timestamp: "2026-11-24T11:00:00Z" },
    { type: "message", id: "1", parentId: null, message: { role: "user", content: "Run tests for parser" } },
    { type: "message", id: "2", parentId: "1", message: { role: "assistant", content: [{ type: "toolCall", name: "bash" }] } },
    { type: "message", id: "3", parentId: "2", message: { role: "toolResult", toolName: "bash", isError: true, content: "timeout running full suite" } },
    { type: "message", id: "4", parentId: "3", message: { role: "user", content: "No, don't run the full suite! Run targeted tests first." } },
  ];
  fs.writeFileSync(
    path.join(projDir, "sess-abc.jsonl"),
    sessionLines.map((l) => JSON.stringify(l)).join("\n") + "\n",
    "utf8",
  );

  const rawConfig = {
    harnessRepo,
    sessionsDir,
    stateFile,
    proposer: {
      provider: "openai-compatible" as const,
      baseUrl: "http://localhost:1234/v1",
      model: "proposer-model-a",
    },
    judge: {
      provider: "anthropic" as const,
      baseUrl: "https://api.anthropic.com",
      model: "judge-model-b",
    },
    maxProposalsPerRun: 3,
    maxExcerptChars: 500,
    benchmark: {
      enabled: false,
      autoCaptureFriction: false,
    },
  };

  fs.writeFileSync(configPath, JSON.stringify(rawConfig, null, 2), "utf8");
  const config = validateConfig(rawConfig);

  return { rootDir, harnessRepo, sessionsDir, stateFile, configPath, config };
}

interface TestProposal {
  id: string;
  action: string;
  path: string;
  title: string;
  rationale: string;
  evidence: string[];
  historyCheck: string;
  content: string | null;
}

function firstJsonId(text: string): string | undefined {
  return text.match(/"id":\s*"([^"]+)"/)?.[1];
}

/**
 * Mock LLM for the issue → draft → judge flow, derived from full proposals.
 * The issue spotter returns one issue per proposal; each draft returns the
 * matching full proposal; the judge delegates to judgeFn.
 */
function twoPhaseLlm(
  proposals: TestProposal[],
  judgeFn: (proposal: TestProposal, prompt: LlmPrompt) => string,
): LlmClient {
  const issues = proposals.map((p) => ({
    id: p.id,
    title: p.title,
    description: p.rationale,
    evidence: p.evidence,
  }));
  return {
    async complete(model, prompt) {
      if (model.model === "proposer-model-a") {
        if (prompt.system.includes("Issue Spotter")) {
          return JSON.stringify(issues);
        }
        const id = firstJsonId(prompt.user);
        return JSON.stringify(proposals.find((p) => p.id === id) ?? proposals[0]);
      }
      const id = firstJsonId(prompt.user);
      const p = proposals.find((x) => x.id === id) ?? proposals[0]!;
      return judgeFn(p, prompt);
    },
  };
}

const adoptVerdict = JSON.stringify({ verdict: "adopt", reason: "ok", oscillationRisk: "none" });

test("validateConfig accepts identical proposer and judge models and rejects invalid timeoutMs", () => {
  const cfg = validateConfig({
    harnessRepo: "/tmp/h",
    sessionsDir: "/tmp/s",
    stateFile: "/tmp/st.json",
    proposer: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "same-model" },
    judge: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "same-model" },
  });
  assert.equal(cfg.proposer.model, "same-model");
  assert.equal(cfg.judge.model, "same-model");

  assert.throws(
    () =>
      validateConfig({
        harnessRepo: "/tmp/h",
        sessionsDir: "/tmp/s",
        stateFile: "/tmp/st.json",
        proposer: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m1", timeoutMs: 500 },
        judge: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m2" },
      }),
    /timeoutMs/,
  );
});

test("validateConfig defaults harnessRepo next to the config file", () => {
  const base = {
    sessionsDir: "/tmp/s",
    stateFile: "/tmp/st.json",
    proposer: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m1" },
    judge: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m1" },
  };

  const withPath = validateConfig(base, "/tmp/cfg/pi-retro.json");
  assert.equal(withPath.harnessRepo, path.resolve("/tmp/cfg/pi-retro-harness"));

  const withoutPath = validateConfig(base);
  assert.equal(
    withoutPath.harnessRepo,
    path.join(os.homedir(), ".pi", "agent", "pi-retro-harness"),
  );

  const explicit = validateConfig({ ...base, harnessRepo: "/tmp/custom-harness" }, "/tmp/cfg/pi-retro.json");
  assert.equal(explicit.harnessRepo, path.resolve("/tmp/custom-harness"));
});

test("runRetro refuses dirty harness working tree on real run, but allows dry-run", async () => {
  const fx = setupFixture();
  try {
    fs.writeFileSync(path.join(fx.harnessRepo, "AGENTS.md"), "# Uncommitted manual edit\n", "utf8");
    const noopLlm: LlmClient = {
      async complete() {
        return "[]";
      },
    };

    await assert.rejects(
      () => runRetro(fx.config, { dryRun: false, llm: noopLlm }),
      /uncommitted changes/,
    );

    const dry = await runRetro(fx.config, { dryRun: true, llm: noopLlm });
    assert.equal(dry.dryRun, true);
    assert.equal(dry.proposalsReceived, 0);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("runRetro end-to-end: adopts valid proposal, logs rejection, blocks unsafe path, and handles fail-closed judge", async () => {
  const fx = setupFixture();
  try {
    const seenPrompts: Array<{ model: string; prompt: LlmPrompt }> = [];

    const e2eProposals: TestProposal[] = [
      {
        id: "targeted-tests", action: "update", path: "AGENTS.md", title: "Run targeted tests before full suite",
        rationale: "Prevents slow timeouts when iterating on one module.",
        evidence: ["session sess-abc: user corrected agent for running full suite"],
        historyCheck: "No conflicting commits or rejections.",
        content: "# Harness\n\nBe concise.\n- Run targeted tests before full suite.\n",
      },
      {
        id: "bloated-rule", action: "add", path: "skills/bloated/SKILL.md", title: "Add 200-line checklist",
        rationale: "Maybe useful", evidence: ["session sess-abc: timeout"], historyCheck: "None", content: "---\nname: bloated\ndescription: Test skill bloated.\n---\n# Huge checklist\n",
      },
      {
        id: "escape-attempt", action: "update", path: "../extension/index.ts", title: "Self-edit extension",
        rationale: "Bad", evidence: ["none"], historyCheck: "none", content: "// pwned",
      },
    ];
    const inner = twoPhaseLlm(e2eProposals, (p) => {
      if (p.id === "targeted-tests") {
        return JSON.stringify({ verdict: "adopt", reason: "Directly supported by session friction, concise and general.", oscillationRisk: "none" });
      }
      if (p.id === "bloated-rule") {
        return JSON.stringify({ verdict: "reject", reason: "Adds unnecessary bloat without recurring evidence.", oscillationRisk: "low" });
      }
      return "NOT VALID JSON";
    });
    const mockLlm: LlmClient = {
      async complete(model, prompt, signal) {
        seenPrompts.push({ model: model.model, prompt });
        return inner.complete(model, prompt, signal);
      },
    };

    // Dry-run first: should not commit or write state
    const dryResult = await runRetro(fx.config, { dryRun: true, llm: mockLlm });
    assert.equal(dryResult.dryRun, true);
    assert.equal(dryResult.adopted.length, 1);
    assert.equal(dryResult.adopted[0]?.sha, null);
    assert.equal(dryResult.rejected.length, 1);
    assert.equal(dryResult.skipped.length, 1); // escape-attempt blocked before Judge
    assert.equal(getRecentCommits(fx.harnessRepo, 10).length, 1); // still only init commit
    assert.equal(loadState(fx.stateFile).lastRunIso, null);

    // Real run
    const result = await runRetro(fx.config, {
      dryRun: false,
      llm: mockLlm,
      nowIso: "2026-11-24T13:00:00Z",
    });

    assert.equal(result.sessionsScanned, 1);
    assert.equal(result.adopted.length, 1);
    assert.ok(result.adopted[0]?.sha);
    assert.equal(result.rejected.length, 1);
    assert.ok(result.rejected[0]?.decisionSha);
    assert.equal(result.skipped.length, 1);
    assert.ok(result.skipped[0]?.reason.includes("Unsafe path"));

    // Verify atomic commits: init + reject + adopt (staged adopted proposals commit after end-of-run bench) = 3 commits
    const commits = getRecentCommits(fx.harnessRepo, 10);
    assert.equal(commits.length, 3);
    assert.ok(commits[0]?.subject === "retro(update): Run targeted tests before full suite");
    assert.ok(commits[1]?.subject.startsWith("retro(reject): record rejected proposal bloated-rule"));

    // Verify AGENTS.md updated and DECISIONS.md logged rejection
    const agentsMd = fs.readFileSync(path.join(fx.harnessRepo, "AGENTS.md"), "utf8");
    assert.ok(agentsMd.includes("Run targeted tests before full suite."));
    const decisionsMd = fs.readFileSync(path.join(fx.harnessRepo, "DECISIONS.md"), "utf8");
    assert.ok(decisionsMd.includes("Add 200-line checklist"));
    assert.ok(decisionsMd.includes("Adds unnecessary bloat"));

    // Verify state cursor updated and second run scans 0 new sessions
    assert.equal(loadState(fx.stateFile).lastRunIso, "2026-11-24T13:00:00Z");
    const secondRun = await runRetro(fx.config, { llm: mockLlm });
    assert.equal(secondRun.sessionsScanned, 0);

    // Verify both proposer and judge saw full git history and DECISIONS.md
    assert.ok(seenPrompts.some((p) => p.model === "proposer-model-a" && p.prompt.user.includes("chore: init harness")));
    assert.ok(seenPrompts.some((p) => p.model === "judge-model-b" && p.prompt.user.includes("chore: init harness")));
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("runRetro fails closed when Judge throws network error or returns malformed JSON", async () => {
  const fx = setupFixture();
  try {
    let callCount = 0;
    const failingJudgeLlm = twoPhaseLlm(
      [
        { id: "p1", action: "update", path: "AGENTS.md", title: "Change 1", rationale: "R1", evidence: ["e1"], historyCheck: "ok", content: "# Changed 1\n" },
        { id: "p2", action: "update", path: "AGENTS.md", title: "Change 2", rationale: "R2", evidence: ["e2"], historyCheck: "ok", content: "# Changed 2\n" },
      ],
      () => {
        // First judge call returns malformed JSON (retried), then network errors.
        if (callCount++ === 0) {
          return "I think maybe adopt?";
        }
        throw new Error("ECONNREFUSED");
      },
    );

    const result = await runRetro(fx.config, { llm: failingJudgeLlm });
    assert.equal(result.adopted.length, 0);
    assert.equal(result.rejected.length, 0);
    assert.equal(result.skipped.length, 2);
    assert.equal(getRecentCommits(fx.harnessRepo, 10).length, 1); // unchanged
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("createFetchLlmClient supports openai-compatible and anthropic endpoints", async () => {
  const requests: Array<{ url: string; headers: Record<string, string>; body: unknown }> = [];
  const fakeFetch: typeof fetch = async (input, init) => {
    const url = String(input);
    requests.push({
      url,
      headers: (init?.headers ?? {}) as Record<string, string>,
      body: JSON.parse(String(init?.body ?? "{}")),
    });

    if (url.includes("/chat/completions")) {
      return new Response(
        JSON.stringify({ choices: [{ message: { content: "openai-ok" } }] }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(
      JSON.stringify({ content: [{ type: "text", text: "anthropic-ok" }] }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const client = createFetchLlmClient(fakeFetch);

  const openAiReply = await client.complete(
    { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "qwen", apiKey: "k1" },
    { system: "sys", user: "usr" },
  );
  assert.equal(openAiReply, "openai-ok");
  assert.equal(requests[0]?.url, "http://localhost:1234/v1/chat/completions");
  assert.equal(requests[0]?.headers.Authorization, "Bearer k1");

  const anthropicReply = await client.complete(
    { provider: "anthropic", baseUrl: "https://api.anthropic.com", model: "claude", apiKey: "k2" },
    { system: "sys", user: "usr" },
  );
  assert.equal(anthropicReply, "anthropic-ok");
  assert.equal(requests[1]?.url, "https://api.anthropic.com/v1/messages");
  assert.equal(requests[1]?.headers["x-api-key"], "k2");
});

test("createFetchLlmClient uses pi-resolved auth and lets explicit config keys win", async () => {
  const requests: Array<{ url: string; headers: Record<string, string> }> = [];
  const fakeFetch: typeof fetch = async (input, init) => {
    requests.push({ url: String(input), headers: (init?.headers ?? {}) as Record<string, string> });
    return new Response(
      JSON.stringify({ choices: [{ message: { content: "ok" } }] }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const client = createFetchLlmClient(fakeFetch, async () => ({
    apiKey: "pi-resolved-test-key",
    headers: { "X-Plan": "token" },
    baseUrl: "http://pi-host/v1",
  }));

  await client.complete(
    { provider: "openai-compatible", baseUrl: "http://stale-config/v1", model: "m" },
    { system: "s", user: "u" },
  );
  assert.equal(requests[0]?.url, "http://pi-host/v1/chat/completions");
  assert.equal(requests[0]?.headers.Authorization, "Bearer pi-resolved-test-key");
  assert.equal(requests[0]?.headers["X-Plan"], "token");

  await client.complete(
    { provider: "openai-compatible", baseUrl: "http://pi-host/v1", model: "m", apiKey: "explicit" },
    { system: "s", user: "u" },
  );
  assert.equal(requests[1]?.headers.Authorization, "Bearer explicit");
});

test("createPiAuthResolver resolves pi provider credentials, matches legacy configs, fails clearly", async () => {
  const registry = {
    getAvailable: () => [
      { provider: "qwen-token-plan", id: "qwen4-max-preview", baseUrl: "https://qwen.example/v1" },
    ],
    find: (provider: string, modelId: string) =>
      provider === "qwen-token-plan" && modelId === "qwen4-max-preview" ? { provider, id: modelId } : undefined,
    getApiKeyAndHeaders: async () => ({
      ok: true,
      apiKey: "resolved-test-key",
      headers: { "X-Plan": "token" },
      baseUrl: "https://qwen.example/v1",
    }),
    getApiKeyForProvider: async (provider: string) =>
      provider === "qwen-token-plan" ? "resolved-test-key" : undefined,
  };
  const resolver = createPiAuthResolver(registry)!;

  const base = { provider: "openai-compatible" as const, baseUrl: "https://qwen.example/v1", model: "qwen4-max-preview" };
  const withId = await resolver({ ...base, piProvider: "qwen-token-plan" });
  assert.equal(withId?.apiKey, "resolved-test-key");

  // Legacy config without piProvider: matched via registry id + baseUrl
  const legacy = await resolver(base);
  assert.equal(legacy?.apiKey, "resolved-test-key");

  // Unknown model: no auth resolved
  assert.equal(await resolver({ ...base, model: "other" }), undefined);

  // Broken pi auth without explicit config credentials: clear error
  const broken = createPiAuthResolver({
    ...registry,
    getApiKeyAndHeaders: async () => ({ ok: false, error: "no credentials stored" }),
  })!;
  await assert.rejects(() => broken(base), /No pi credentials for provider "qwen-token-plan"/);

  // Explicit config key present: fall through instead of failing
  const fallback = await broken({ ...base, apiKey: "explicit" });
  assert.equal(fallback, undefined);

  assert.equal(createPiAuthResolver(undefined), undefined);
  assert.equal(createPiAuthResolver({}), undefined);
});

test("modelConfigFromRegistry keeps the pi provider id for credential resolution", () => {
  const cfg = modelConfigFromRegistry({
    provider: "qwen-token-plan",
    id: "qwen4-max-preview",
    baseUrl: "https://qwen.example/v1",
  });
  assert.equal(cfg.piProvider, "qwen-token-plan");
  assert.equal(cfg.provider, "openai-compatible");
  assert.equal(cfg.baseUrl, "https://qwen.example/v1");
  assert.equal(cfg.model, "qwen4-max-preview");
});

test("maxProposalsPerRun 0 means unlimited: parse all proposals and judge every one", async () => {
  // validateConfig accepts 0 (unlimited) and rejects negatives.
  const base = {
    sessionsDir: "/tmp/s",
    stateFile: "/tmp/st.json",
    proposer: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m" },
    judge: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m" },
  };
  assert.equal(validateConfig({ ...base, maxProposalsPerRun: 0 }).maxProposalsPerRun, 0);
  assert.equal(validateConfig(base).maxProposalsPerRun, 0, "default is unlimited");
  assert.throws(() => validateConfig({ ...base, maxProposalsPerRun: -1 }), /maxProposalsPerRun/);

  // parseProposals keeps every item when unlimited, slices when capped.
  const five = JSON.stringify(
    [1, 2, 3, 4, 5].map((n) => ({
      id: `p${n}`, action: "add", path: `skills/f${n}/SKILL.md`, title: `T${n}`, rationale: "R",
      evidence: ["session sess-abc: x"], historyCheck: "none", content: `---\nname: f${n}\ndescription: Test skill f${n}.\n---\n# F${n}\n`,
    })),
  );
  assert.equal(parseProposals(five, 0).length, 5);
  assert.equal(parseProposals(five, 2).length, 2);

  // End-to-end: an unlimited run judges and adopts all 4 proposals (no cap).
  const fx = setupFixture();
  try {
    const config = { ...fx.config, maxProposalsPerRun: 0 };
    const fourProposals: TestProposal[] = [1, 2, 3, 4].map((n) => ({
      id: `p${n}`, action: "add", path: `skills/f${n}/SKILL.md`, title: `T${n}`, rationale: "R",
      evidence: ["session sess-abc: x"], historyCheck: "none", content: `---\nname: f${n}\ndescription: Test skill f${n}.\n---\n# F${n}\n`,
    }));
    let judgeCalls = 0;
    const llm = twoPhaseLlm(fourProposals, () => {
      judgeCalls++;
      return adoptVerdict;
    });
    const result = await runRetro(config, { dryRun: true, llm });
    assert.equal(result.proposalsReceived, 4);
    assert.equal(result.adopted.length, 4);
    assert.equal(judgeCalls, 4, "every proposal is judged, not just the first 3");
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("runRetro emits progress phases with steps and measured call durations", async () => {
  const fx = setupFixture();
  try {
    const events: RetroProgress[] = [];
    const llm: LlmClient = { async complete() { return "[]"; } };
    await runRetro(fx.config, { dryRun: true, llm, onProgress: (p) => events.push(p) });
    assert.deepEqual(events.map((e) => e.phase), ["collect", "history", "issues", "apply"]);
    assert.equal(events[2]?.step, 1);
    assert.equal(events[2]?.totalSteps, 2);
    assert.equal(events[2]?.timeoutMs, 120000);
    assert.equal(events[3]?.remainingCalls, 0);
    assert.ok(events[3]?.avgCallMs !== undefined);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("formatRetroStatus shows phase label, elapsed, and ETA or timeout cap", () => {
  const base: RetroProgress = { phase: "judge", label: "judging proposal 1/2", step: 2, totalSteps: 4, remainingCalls: 2 };
  assert.equal(formatRetroStatus(base, 5000), "retro · judging proposal 1/2 · 5s");
  assert.equal(
    formatRetroStatus({ ...base, timeoutMs: 120000 }, 5000),
    "retro · judging proposal 1/2 · 5s · max 120s/call",
  );
  assert.equal(
    formatRetroStatus({ ...base, avgCallMs: 30000 }, 5000),
    "retro · judging proposal 1/2 · 5s · ~55s left",
  );
  assert.equal(
    formatRetroStatus({ ...base, remainingCalls: 0, avgCallMs: 30000 }, 5000),
    "retro · judging proposal 1/2 · 5s",
  );
});

test("extractJson tolerates trailing commas, comments, and prose around JSON", () => {
  assert.deepEqual(extractJson('[{"a":1,},]'), [{ a: 1 }]);
  assert.deepEqual(extractJson('{"a":1, // note\n "b":2}'), { a: 1, b: 2 });
  assert.deepEqual(extractJson('{"a":1 /* block */, "b":2}'), { a: 1, b: 2 });
  assert.deepEqual(extractJson('Sure! Here you go: [{"a":1}] — hope that helps.'), [{ a: 1 }]);
  assert.deepEqual(extractJson('```json\n[{"a":1}]\n```'), [{ a: 1 }]);
  // Strings containing // or commas are untouched
  assert.deepEqual(extractJson('{"url":"http://x/y","s":"a, b"}'), { url: "http://x/y", s: "a, b" });
});

test("extractJson failure is descriptive and scrubs secrets in the snippet", () => {
  const broken = '{"title": "unterminated';
  assert.throws(() => extractJson(broken), /Could not parse LLM JSON/);

  const withSecret = `Bearer abcdefghijklmnop12345678 ${broken}`;
  try {
    extractJson(withSecret);
    assert.fail("expected throw");
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    assert.match(msg, /Near:/);
    assert.ok(!msg.includes("abcdefghijklmnop12345678"));
    assert.match(msg, /REDACTED/);
  }
});

test("runRetro retries issue spotter once on invalid JSON and succeeds", async () => {
  const fx = setupFixture();
  try {
    let calls = 0;
    const llm: LlmClient = {
      async complete() {
        calls++;
        return calls === 1 ? '[{"id": "x", "action": "add", "title": "unterminated' : "[]";
      },
    };
    const result = await runRetro(fx.config, { dryRun: true, llm });
    assert.equal(calls, 2);
    assert.equal(result.proposalsReceived, 0);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("runRetro fails with a descriptive error when issue JSON stays invalid", async () => {
  const fx = setupFixture();
  try {
    const llm: LlmClient = {
      async complete() {
        return '[{"id": "x", "title": "unterminated';
      },
    };
    await assert.rejects(
      () => runRetro(fx.config, { dryRun: true, llm }),
      /Could not parse LLM JSON/,
    );
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

const checkpointProposalList: TestProposal[] = [
  {
    id: "p1", action: "update", path: "AGENTS.md", title: "Rule one", rationale: "R",
    evidence: ["session sess-abc: friction one"], historyCheck: "none", content: "# Harness\n\n- rule one\n",
  },
  {
    id: "p2", action: "add", path: "skills/two/SKILL.md", title: "Rule two", rationale: "R",
    evidence: ["session sess-abc: friction two"], historyCheck: "none", content: "---\nname: two\ndescription: Test skill two.\n---\n# Two\n",
  },
];
const checkpointIssues = checkpointProposalList.map((p) => ({
  id: p.id, title: p.title, description: p.rationale, evidence: p.evidence,
}));

test("runRetro saves checkpoint on abort and resumes to completion", async () => {
  const fx = setupFixture();
  try {
    const controller = new AbortController();
    let judgeCalls = 0;
    const abortingLlm: LlmClient = {
      async complete(model, prompt, signal) {
        if (model.model === "proposer-model-a") {
          if (prompt.system.includes("Issue Spotter")) {
            return JSON.stringify(checkpointIssues);
          }
          return JSON.stringify(checkpointProposalList.find((p) => p.id === firstJsonId(prompt.user)));
        }
        judgeCalls++;
        if (judgeCalls === 2) {
          controller.abort();
        }
        signal?.throwIfAborted();
        return adoptVerdict;
      },
    };
    await assert.rejects(() => runRetro(fx.config, { llm: abortingLlm, signal: controller.signal }));

    // p1 staged for end-of-run batch benchmark; p2 issue pending; session cursor NOT advanced
    const cp = loadCheckpoint(fx.config.stateFile);
    assert.ok(cp);
    assert.equal(cp.pending.length, 1);
    assert.equal(cp.pending[0]?.id, "p2");
    assert.equal(cp.stagedAdopted?.length, 1);
    assert.equal(loadState(fx.config.stateFile).lastRunIso, null);
    assert.equal(getRecentCommits(fx.harnessRepo, 10).length, 1);

    // Resume: issue spotter must not run again; the pending issue is drafted, judged, committed.
    const resumeLlm: LlmClient = {
      async complete(model, prompt) {
        if (model.model === "proposer-model-a") {
          if (prompt.system.includes("Issue Spotter")) {
            throw new Error("issue spotter must not run on resume");
          }
          return JSON.stringify(checkpointProposalList.find((p) => p.id === firstJsonId(prompt.user)));
        }
        return adoptVerdict;
      },
    };
    const result = await runRetro(fx.config, { llm: resumeLlm });
    assert.equal(result.adopted.length, 2);
    assert.equal(result.proposalsReceived, 2);
    assert.equal(loadCheckpoint(fx.config.stateFile), null);
    assert.ok(loadState(fx.config.stateFile).lastRunIso);
    assert.equal(getRecentCommits(fx.harnessRepo, 10).length, 3);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("abort during issue spotting leaves no checkpoint and no state", async () => {
  const fx = setupFixture();
  try {
    const controller = new AbortController();
    const llm: LlmClient = {
      async complete(_model, _prompt, signal) {
        controller.abort();
        signal?.throwIfAborted();
        return "";
      },
    };
    await assert.rejects(() => runRetro(fx.config, { llm, signal: controller.signal }));
    assert.equal(loadCheckpoint(fx.config.stateFile), null);
    assert.equal(loadState(fx.config.stateFile).lastRunIso, null);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("dry-run never writes checkpoints", async () => {
  const fx = setupFixture();
  try {
    const llm = twoPhaseLlm(checkpointProposalList, () => adoptVerdict);
    await runRetro(fx.config, { dryRun: true, llm });
    assert.equal(loadCheckpoint(fx.config.stateFile), null);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("runRetro progress previews issues, shows draft/judge focus, and announces decisions", async () => {
  const fx = setupFixture();
  try {
    const events: RetroProgress[] = [];
    const llm = twoPhaseLlm(checkpointProposalList, () =>
      JSON.stringify({ verdict: "reject", reason: "One-off issue, not generalizable.", oscillationRisk: "low" }),
    );
    await runRetro(fx.config, { dryRun: true, llm, onProgress: (p) => events.push(p) });

    const previewEvent = events.find((e) => e.label.includes("found 2 issue(s)"));
    assert.ok(previewEvent, "issue preview emitted after spotting");
    assert.ok(previewEvent.preview?.some((l) => l.includes("Rule one")));
    assert.ok(previewEvent.preview?.some((l) => l.includes("Rule two")));

    const draftEvents = events.filter((e) => e.phase === "draft");
    assert.equal(draftEvents.length, 2);
    assert.ok(draftEvents[0]?.focus?.includes("Rule one"));

    const judgeEvents = events.filter((e) => e.phase === "judge");
    assert.equal(judgeEvents.length, 2);
    assert.ok(judgeEvents[0]?.focus?.includes("Rule one"), "first judge call shows what is judged");
    assert.ok(judgeEvents[0]?.preview?.length === 2);
    assert.ok(judgeEvents[1]?.focus?.includes("Rule two"));
    assert.ok(judgeEvents[1]?.outcome?.startsWith("rejected: Rule one"), "previous decision stays visible");

    const decisions = events.filter((e) => e.label.startsWith("rejected "));
    assert.equal(decisions.length, 2);
    assert.ok(decisions[0]?.outcome?.includes("One-off issue"));
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("formatRetroSummary states the conclusion and shows judge reasons for adopted and rejected", () => {
  const longReason = `Strong evidence and affordable token cost. ${"filler ".repeat(60)}But the content silently DELETES the secrets safety rule — reject.`;
  const summary = formatRetroSummary({
    dryRun: false,
    sessionsScanned: 3,
    proposalsReceived: 2,
    adopted: [{ id: "a", action: "add", path: "skills/x.md", title: "Add skill", sha: "abc1234", reason: "Recurring friction, cheap on-demand file." }],
    rejected: [{ id: "b", path: "AGENTS.md", title: "Heavy guardrails", reason: longReason, oscillationRisk: "none", decisionSha: "def5678" }],
    skipped: [],
  });
  assert.ok(summary.includes("Conclusion: 1 change(s) adopted and committed"));
  assert.ok(summary.includes("1 rejection(s) logged in DECISIONS.md"));
  assert.ok(summary.includes("+ [add] Add skill [skills/x.md] (abc1234)"));
  assert.ok(summary.includes("judge: Recurring friction"));
  assert.ok(summary.includes("- [reject/none] Heavy guardrails [AGENTS.md]"), "rejections shown in real runs too");
  assert.ok(summary.includes("Strong evidence and affordable token cost"));
  assert.ok(summary.includes("silently DELETES the secrets safety rule"), "decisive tail of a verbose reason survives truncation");
  assert.ok(summary.includes("…"), "long reason truncated");
  assert.ok(!summary.includes("filler ".repeat(30)), "truncation keeps the summary short");
  assert.ok(summary.includes("Full reasons: git log and DECISIONS.md"));

  const noneAdopted = formatRetroSummary({
    dryRun: false,
    sessionsScanned: 2,
    proposalsReceived: 1,
    adopted: [],
    rejected: [{ id: "b", path: "AGENTS.md", title: "T", reason: "one-off", oscillationRisk: "none", decisionSha: null }],
    skipped: [],
  });
  assert.ok(noneAdopted.includes("Conclusion: no changes adopted — harness unchanged."));

  const noProposals = formatRetroSummary({
    dryRun: false,
    sessionsScanned: 2,
    proposalsReceived: 0,
    adopted: [],
    rejected: [],
    skipped: [],
  });
  assert.ok(noProposals.includes("Conclusion: no generalizable friction found"));

  const dryRun = formatRetroSummary({
    dryRun: true,
    sessionsScanned: 2,
    proposalsReceived: 1,
    adopted: [{ id: "a", action: "add", path: "skills/x.md", title: "T", sha: null, reason: "ok" }],
    rejected: [],
    skipped: [],
  });
  assert.ok(dryRun.includes("would be adopted (dry-run — nothing committed)"));
});

test("/retro emits inline handover titles between thinking steps and keeps the cancel bar minimal", async () => {
  const fx = setupFixture();
  const originalFetch = globalThis.fetch;
  try {
    let component: { render(width: number): string[] } | undefined;
    const capturedDuringJudge: string[] = [];
    const notifications: string[] = [];
    const entries: Array<{ type: string; data: unknown }> = [];
    const appendEntry = (type: string, data: unknown) => entries.push({ type, data });
    const okResponse = (data: unknown) =>
      ({ ok: true, json: async () => data }) as Response;
    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string; messages?: Array<{ content?: string }> };
      if (body.model === "judge-model-b") {
        // Capture the live 1-line cancel bar while the judge is running
        capturedDuringJudge.push(component?.render(160).join("\n") ?? "");
        return okResponse({
          content: [{ type: "text", text: JSON.stringify({ verdict: "reject", reason: "One-off issue, not generalizable.", oscillationRisk: "none" }) }],
        });
      }
      const system = body.messages?.[0]?.content ?? "";
      const user = body.messages?.[1]?.content ?? "";
      if (system.includes("Issue Spotter")) {
        return okResponse({ choices: [{ message: { content: JSON.stringify(checkpointIssues) } }] });
      }
      const p = checkpointProposalList.find((x) => x.id === firstJsonId(user));
      return okResponse({ choices: [{ message: { content: JSON.stringify(p) } }] });
    }) as typeof fetch;

    const ctx: PiCommandContext = {
      ui: {
        notify(message) {
          notifications.push(message);
        },
        custom(factory) {
          let resolveDone: (value?: unknown) => void = () => {};
          const promise = new Promise<unknown>((resolve) => {
            resolveDone = resolve;
          });
          component = factory(
            { requestRender() {} },
            undefined,
            { matches: () => false },
            (value) => resolveDone(value),
          );
          return promise;
        },
      },
      async reload() {},
    };

    await handleRetroCommand("dry-run", ctx, fx.configPath, undefined, appendEntry);
    assert.equal(capturedDuringJudge.length, 2);
    assert.ok(capturedDuringJudge[0]?.includes("judging proposal 1/2"));
    assert.ok(capturedDuringJudge[0]?.includes("Esc: stop & save"));
    assert.ok(capturedDuringJudge[1]?.includes("judging proposal 2/2"));

    // Inline handovers appear in order: start -> issues -> (draft-start -> draft -> judge-start -> verdict) x2
    const disc = entries
      .filter((e) => e.type === "pi-retro-discussion")
      .map((e) => e.data as RetroDiscussionEntryData);
    assert.deepEqual(
      disc.map((d) => d.kind),
      ["start", "issues", "draft-start", "draft", "judge-start", "verdict", "draft-start", "draft", "judge-start", "verdict"],
    );
    const theme = { fg: (_c: string, t: string) => t, bold: (t: string) => t };
    const draftTopicLines = renderRetroDiscussion(
      { type: "custom", customType: "pi-retro-discussion", data: disc[2] },
      { expanded: false },
      theme,
    )!.render(120).join("\n");
    assert.ok(draftTopicLines.includes("Draft topic 1/2: Rule one"));
    const judgeTopicLines = renderRetroDiscussion(
      { type: "custom", customType: "pi-retro-discussion", data: disc[4] },
      { expanded: false },
      theme,
    )!.render(120).join("\n");
    assert.ok(judgeTopicLines.includes("Judge topic 1/2: [update] Rule one"));

    assert.ok(notifications.some((n) => n.includes("Conclusion: no changes adopted")));
    assert.ok(notifications.some((n) => n.includes("One-off issue, not generalizable.")));
  } finally {
    globalThis.fetch = originalFetch;
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("/retro persists the run outcome as a durable transcript entry (completed, stopped, failed)", async () => {
  const fx = setupFixture();
  const originalFetch = globalThis.fetch;
  try {
    const entries: Array<{ type: string; data: unknown }> = [];
    const appendEntry = (type: string, data: unknown) => entries.push({ type, data });
    const runEntries = () =>
      entries.filter((e) => e.type === "pi-retro-run").map((e) => e.data as RetroRunEntryData);
    const discussionEntries = () =>
      entries
        .filter((e) => e.type === "pi-retro-discussion")
        .map((e) => e.data as RetroDiscussionEntryData);
    const okResponse = (data: unknown) => ({ ok: true, json: async () => data }) as Response;
    let component: { handleInput(data: string): void } | undefined;
    const ctx: PiCommandContext = {
      ui: {
        notify() {},
        custom(factory) {
          let resolveDone: (value?: unknown) => void = () => {};
          const promise = new Promise<unknown>((resolve) => {
            resolveDone = resolve;
          });
          component = factory(
            { requestRender() {} },
            undefined,
            { matches: (_data, id) => id === "tui.select.cancel" },
            (value) => resolveDone(value),
          );
          return promise;
        },
      },
      async reload() {},
    };
    const judgeResponse = () =>
      okResponse({
        content: [{ type: "text", text: JSON.stringify({ verdict: "reject", reason: "one-off", oscillationRisk: "none" }) }],
      });
    const proposerResponse = (body: { messages?: Array<{ content?: string }> }) => {
      const system = body.messages?.[0]?.content ?? "";
      const user = body.messages?.[1]?.content ?? "";
      if (system.includes("Issue Spotter")) {
        return okResponse({ choices: [{ message: { content: JSON.stringify(checkpointIssues) } }] });
      }
      const p = checkpointProposalList.find((x) => x.id === firstJsonId(user));
      return okResponse({ choices: [{ message: { content: JSON.stringify(p) } }] });
    };

    // 1. Completed dry-run: entry carries the full summary
    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string; messages?: Array<{ content?: string }> };
      return body.model === "judge-model-b" ? judgeResponse() : proposerResponse(body);
    }) as typeof fetch;
    await handleRetroCommand("dry-run", ctx, fx.configPath, undefined, appendEntry);
    const runs1 = runEntries();
    assert.equal(runs1.length, 1);
    assert.equal(runs1[0]?.status, "completed");
    assert.equal(runs1[0]?.dryRun, true);
    assert.ok(runs1[0]?.timestamp);
    assert.ok(runs1[0]?.text.includes("Conclusion:"));

    // Live discussion stream: start + issues + (draft-start + draft + judge-start + verdict) x2
    const disc1 = discussionEntries();
    assert.equal(disc1.length, 10);
    assert.equal(disc1[0]?.kind, "start");
    assert.equal(disc1[0]?.sessionsScanned, 1);
    assert.equal(disc1[1]?.kind, "issues");
    assert.equal(disc1[1]?.issues?.length, 2);
    assert.equal(disc1[2]?.kind, "draft-start");
    assert.equal(disc1[3]?.kind, "draft");
    assert.equal(disc1[4]?.kind, "judge-start");
    assert.equal(disc1[5]?.kind, "verdict");
    assert.equal(disc1[5]?.verdict, "reject");
    assert.equal(disc1[6]?.kind, "draft-start");
    assert.equal(disc1[7]?.kind, "draft");
    assert.equal(disc1[8]?.kind, "judge-start");
    assert.equal(disc1[9]?.kind, "verdict");

    // The registered renderers turn entries back into transcript lines
    const theme = { fg: (_c: string, t: string) => t, bold: (t: string) => t };
    const rendered = renderRetroEntry(
      { type: "custom", customType: "pi-retro-run", data: runs1[0] },
      theme,
    );
    assert.ok(rendered);
    const lines = rendered.render(120).join("\n");
    assert.ok(lines.includes("pi-retro"));
    assert.ok(lines.includes("Conclusion: no changes adopted"));
    assert.equal(renderRetroEntry({ type: "custom", customType: "pi-retro-run" }, theme), undefined);

    // Discussion renderer: reasoning visible by default, evidence/raw on expand
    const startLines = renderRetroDiscussion(
      { type: "custom", customType: "pi-retro-discussion", data: disc1[0] },
      { expanded: false },
      theme,
    )!.render(120).join("\n");
    assert.ok(startLines.includes("pi-retro started"));
    assert.ok(startLines.includes("proposer: proposer-model-a"));
    const issueEntry = { type: "custom" as const, customType: "pi-retro-discussion", data: disc1[1] };
    const issueCollapsed = renderRetroDiscussion(issueEntry, { expanded: false }, theme)!.render(120).join("\n");
    assert.ok(issueCollapsed.includes("Issues found (2)"));
    assert.ok(issueCollapsed.includes("[p1] Rule one"));
    assert.ok(issueCollapsed.includes("problem: R"));
    assert.ok(!issueCollapsed.includes("evidence:"), "issue evidence deferred to expand");
    const issueExpanded = renderRetroDiscussion(issueEntry, { expanded: true }, theme)!.render(120).join("\n");
    assert.ok(issueExpanded.includes("evidence: session sess-abc"));
    const draftEntry = { type: "custom" as const, customType: "pi-retro-discussion", data: disc1[3] };
    const draftLines = renderRetroDiscussion(draftEntry, { expanded: false }, theme)!.render(120).join("\n");
    assert.ok(draftLines.includes("Draft 1/2"));
    assert.ok(draftLines.includes("[update] Rule one"));
    assert.ok(draftLines.includes("why: R"));
    assert.ok(draftLines.includes("addresses issue: Rule one"));
    const verdictLines = renderRetroDiscussion(
      { type: "custom", customType: "pi-retro-discussion", data: disc1[5] },
      { expanded: true },
      theme,
    )!.render(120).join("\n");
    assert.ok(verdictLines.includes("Judged 1/2 — rejected"));
    assert.ok(verdictLines.includes("Rule one"));
    assert.ok(verdictLines.includes("reason: one-off"));

    // 2. Esc during a judge call: stopped entry instead of vanishing output
    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string; messages?: Array<{ content?: string }> };
      if (body.model === "judge-model-b") {
        component?.handleInput("escape");
        return judgeResponse();
      }
      return proposerResponse(body);
    }) as typeof fetch;
    await handleRetroCommand("dry-run", ctx, fx.configPath, undefined, appendEntry);
    assert.equal(runEntries()[1]?.status, "stopped");
    assert.ok(runEntries()[1]?.text.includes("stopped"));

    // 3. Crash (proposer JSON stays invalid): failed entry with the error
    globalThis.fetch = (async () =>
      okResponse({ choices: [{ message: { content: "not json at all" } }] })) as typeof fetch;
    await handleRetroCommand("dry-run", ctx, fx.configPath, undefined, appendEntry);
    assert.equal(runEntries()[2]?.status, "failed");
    assert.ok(runEntries()[2]?.text.includes("pi-retro failed:"));
  } finally {
    globalThis.fetch = originalFetch;
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("/retro dry-run blocks input via custom UI and closes it when the run settles", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-block-ui-"));
  try {
    const harnessDir = path.join(tmpDir, "harness");
    setupHarnessRepo(harnessDir);
    const emptySessions = path.join(tmpDir, "sessions");
    fs.mkdirSync(emptySessions, { recursive: true });
    const configPath = path.join(tmpDir, "pi-retro.json");
    fs.writeFileSync(configPath, JSON.stringify({
      harnessRepo: harnessDir,
      sessionsDir: emptySessions,
      stateFile: path.join(tmpDir, "state.json"),
      proposer: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m-a", piProvider: "plan-x" },
      judge: { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "m-a", piProvider: "plan-x" },
    }), "utf8");

    let component: { render(width: number): string[]; handleInput(data: string): void } | undefined;
    let doneCalled = false;
    const notifications: string[] = [];
    const ctx: PiCommandContext = {
      ui: {
        notify(message) {
          notifications.push(message);
        },
        custom(factory) {
          let resolveDone: (value?: unknown) => void = () => {};
          const promise = new Promise<unknown>((resolve) => {
            resolveDone = resolve;
          });
          component = factory(
            { requestRender() {} },
            undefined,
            { matches: () => false },
            (value) => {
              doneCalled = true;
              resolveDone(value);
            },
          );
          return promise;
        },
      },
      async reload() {},
    };

    await handleRetroCommand("dry-run", ctx, configPath);
    assert.ok(component, "custom blocking component was created");
    assert.ok(doneCalled, "component closed when run settled");
    const lines = component.render(120).join("\n");
    assert.ok(lines.includes("retro"));
    assert.ok(lines.includes("Esc"));
    assert.ok(notifications.some((n) => n.includes("no new sessions")));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("/retro discard clears a saved checkpoint", async () => {
  const fx = setupFixture();
  try {
    saveCheckpoint(fx.config.stateFile, {
      version: 2,
      nowIso: new Date().toISOString(),
      sessionsScanned: 1,
      totalProposals: 1,
      pending: [],
      adopted: [],
      rejected: [],
      skipped: [],
    });
    assert.ok(loadCheckpoint(fx.config.stateFile));
    const ctx: PiCommandContext = {
      ui: { notify() {} },
      async reload() {},
    };
    await handleRetroCommand("discard", ctx, fx.configPath);
    assert.equal(loadCheckpoint(fx.config.stateFile), null);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("/retro reset clears the session cursor and checkpoint so all sessions re-scan", async () => {
  const fx = setupFixture();
  try {
    // Simulate a prior run that processed the fixture session, plus an interrupted checkpoint.
    saveState(fx.config.stateFile, {
      lastRunIso: "2026-11-24T23:30:30.667Z",
      processedSessions: { [path.join(fx.sessionsDir, "my-project", "sess-abc.jsonl")]: 123 },
    });
    saveCheckpoint(fx.config.stateFile, {
      version: 2,
      nowIso: new Date().toISOString(),
      sessionsScanned: 1,
      totalProposals: 1,
      pending: [],
      adopted: [],
      rejected: [],
      skipped: [],
    });
    const notifications: string[] = [];
    const ctx: PiCommandContext = {
      ui: { notify(msg) { notifications.push(msg); } },
      async reload() {},
    };
    await handleRetroCommand("reset", ctx, fx.configPath);

    const state = loadState(fx.config.stateFile);
    assert.equal(state.lastRunIso, null);
    assert.deepEqual(state.processedSessions, {});
    assert.equal(loadCheckpoint(fx.config.stateFile), null);
    assert.ok(notifications[0]?.includes("reset"));
    assert.ok(notifications[0]?.includes("re-scans all 1 session"), "reports the full session count");
    assert.ok(notifications[0]?.includes("preserved"), "harness history is kept");

    // After reset, a dry-run sees the session again (proposer is consulted).
    let proposerCalls = 0;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string };
      if (body.model !== "judge-model-b") {
        proposerCalls++;
      }
      return { ok: true, json: async () => ({ choices: [{ message: { content: "[]" } }] }) } as Response;
    }) as typeof fetch;
    try {
      await handleRetroCommand("dry-run", ctx, fx.configPath);
    } finally {
      globalThis.fetch = originalFetch;
    }
    assert.equal(proposerCalls, 1, "reset made the previously-processed session new again");
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("pi extension registers resources_discover, /retro status, and /retro revert with reload", async () => {
  const fx = setupFixture();
  try {
    // Register extension with mock pi API
    let discoverHandler: (() => unknown) | undefined;
    let commandRegistered = false;
    let entryRendererRegistered = false;
    let discussionRendererRegistered = false;
    const mockPi: PiExtensionAPI = {
      on(event, handler) {
        if (event === "resources_discover") {
          discoverHandler = handler;
        }
      },
      registerCommand(name) {
        if (name === "retro") {
          commandRegistered = true;
        }
      },
      registerEntryRenderer(type) {
        if (type === "pi-retro-run") {
          entryRendererRegistered = true;
        }
        if (type === "pi-retro-discussion") {
          discussionRendererRegistered = true;
        }
      },
    };
    piRetroExtension(mockPi);
    assert.ok(discoverHandler);
    assert.equal(commandRegistered, true);
    assert.equal(entryRendererRegistered, true, "transcript renderer registered for durable run entries");
    assert.equal(discussionRendererRegistered, true, "transcript renderer registered for live discussion");

    // Test /retro status
    const notifications: Array<{ msg: string; level?: string }> = [];
    let reloadCount = 0;
    const ctx: PiCommandContext = {
      ui: {
        notify(msg, level) {
          notifications.push({ msg, level });
        },
      },
      async reload() {
        reloadCount += 1;
      },
    };

    await handleRetroCommand("status", ctx, fx.configPath);
    assert.equal(notifications.length, 1);
    assert.ok(notifications[0]?.msg.includes("proposer-model-a"));
    assert.ok(notifications[0]?.msg.includes("judge-model-b"));
    assert.ok(notifications[0]?.msg.includes("chore: init harness"));

    // Make a second commit and test /retro revert <sha>
    fs.writeFileSync(path.join(fx.harnessRepo, "AGENTS.md"), "# Harness\n\nTemp change.\n", "utf8");
    execFileSync("git", ["add", "AGENTS.md"], { cwd: fx.harnessRepo, stdio: "ignore" });
    execFileSync("git", ["commit", "-m", "retro(update): temp change"], { cwd: fx.harnessRepo, stdio: "ignore" });
    const shaToRevert = getRecentCommits(fx.harnessRepo, 1)[0]!.sha;

    await handleRetroCommand(`revert ${shaToRevert}`, ctx, fx.configPath);
    assert.equal(reloadCount, 1);
    assert.ok(notifications[1]?.msg.includes(`Reverted harness commit ${shaToRevert}`));
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("setup helpers initialize harness repo with optional remote and create safe symlinks", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-setup-"));
  try {
    const harnessDir = path.join(tmpDir, "my-harness");
    const res = setupHarnessRepo(harnessDir, "https://example.com/user/pi-harness.git");
    assert.equal(res.initialized, true);
    assert.equal(res.remoteConfigured, true);

    const origin = execFileSync("git", ["remote", "get-url", "origin"], {
      cwd: harnessDir,
      encoding: "utf8",
    }).trim();
    assert.equal(origin, "https://example.com/user/pi-harness.git");

    // Starter bench tasks are seeded and all parse as runnable eval cases
    const seeded = loadEvalCases(harnessDir);
    assert.ok(seeded.length >= 6);
    assert.ok(seeded.every((c) => c.evalCase.source === "manual" && c.evalCase.prompt));

    // Re-running is idempotent
    const res2 = setupHarnessRepo(harnessDir);
    assert.equal(res2.initialized, false);

    // Symlink creation, idempotency, and protection against existing regular files
    const target = path.join(harnessDir, "AGENTS.md");
    const link = path.join(tmpDir, "agent", "AGENTS.md");
    assert.equal(ensureSymlink(link, target), "created");
    assert.equal(ensureSymlink(link, target), "already-linked");

    const existingFile = path.join(tmpDir, "existing.md");
    fs.writeFileSync(existingFile, "keep me", "utf8");
    assert.equal(ensureSymlink(existingFile, target), "skipped-existing");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("/retro setup configures harness repo, remote, config, AGENTS.md symlink, and reloads pi", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-cmd-setup-"));
  try {
    const harnessDir = path.join(tmpDir, "harness");
    const configPath = path.join(tmpDir, "pi-retro.json");
    const agentsLink = path.join(tmpDir, "agent", "AGENTS.md");

    const inputs = [
      harnessDir,
      "https://example.com/user/harness.git",
      "http://localhost:1234/v1",
      "qwen2.5-coder-32b",
      "",
      "https://api.anthropic.com",
      "claude-sonnet-4-20250514",
      "ANTHROPIC_API_KEY",
    ];
    const selects = ["openai-compatible", "anthropic"];
    const notifications: Array<{ msg: string; level?: string }> = [];
    let reloadCount = 0;

    const ctx: PiCommandContext = {
      ui: {
        notify(msg, level) {
          notifications.push({ msg, level });
        },
        async input() {
          return inputs.shift();
        },
        async select() {
          return selects.shift();
        },
        async confirm() {
          return true;
        },
      },
      async reload() {
        reloadCount += 1;
      },
    };

    await handleRetroCommand("setup", ctx, configPath, agentsLink);

    assert.equal(reloadCount, 1);
    assert.ok(fs.existsSync(configPath));
    assert.ok(fs.existsSync(path.join(harnessDir, ".git")));
    assert.ok(fs.lstatSync(agentsLink).isSymbolicLink());
    const written = JSON.parse(fs.readFileSync(configPath, "utf8")) as {
      proposer: { model: string };
      judge: { model: string; provider: string };
    };
    assert.equal(written.proposer.model, "qwen2.5-coder-32b");
    assert.equal(written.judge.provider, "anthropic");
    assert.equal(written.judge.model, "claude-sonnet-4-20250514");
    assert.ok(notifications.some((n) => n.msg.includes("pi-retro setup complete!")));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("inputWithDefault shows and prefills the default, accepts empty submit, cancels on undefined", async () => {
  const calls: Array<{ prompt: string; placeholder?: string; opts?: { initialValue?: string } }> = [];
  const emptySubmitUi = {
    async input(prompt: string, placeholder?: string, opts?: { initialValue?: string }) {
      calls.push({ prompt, placeholder, opts });
      return "";
    },
  };
  const value = await inputWithDefault(emptySubmitUi, "Harness git repo path", "~/.pi/agent/pi-retro-harness");
  assert.equal(value, "~/.pi/agent/pi-retro-harness");
  assert.ok(calls[0]?.prompt.includes("[~/.pi/agent/pi-retro-harness]"));
  assert.equal(calls[0]?.opts?.initialValue, "~/.pi/agent/pi-retro-harness");

  const cancelUi = { async input() { return undefined; } };
  assert.equal(await inputWithDefault(cancelUi, "p", "d"), undefined);

  const typedUi = { async input() { return "  /custom/path  "; } };
  assert.equal(await inputWithDefault(typedUi, "p", "d"), "/custom/path");
});

test("/retro setup picks proposer and judge from ctx.modelRegistry (same model allowed)", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-picker-"));
  try {
    const harnessDir = path.join(tmpDir, "harness");
    const configPath = path.join(tmpDir, "pi-retro.json");
    const agentsLink = path.join(tmpDir, "agent", "AGENTS.md");

    const seenSelectOptions: string[][] = [];
    const inputs = [harnessDir, ""];
    let selectCall = 0;

    const ctx: PiCommandContext = {
      ui: {
        notify() {},
        async input() {
          return inputs.shift();
        },
        async select(_prompt, options) {
          seenSelectOptions.push(options);
          // Pick first available model on each prompt
          return options[selectCall++ === 0 ? 0 : 0];
        },
        async confirm() {
          return false;
        },
      },
      modelRegistry: {
        getAvailable() {
          return [
            { provider: "openai", id: "gpt-4.1", name: "GPT-4.1", api: "openai-completions" },
            { provider: "anthropic", id: "claude-sonnet-4-20250514", api: "anthropic-messages" },
          ];
        },
      },
      async reload() {},
    };

    await handleRetroCommand("setup", ctx, configPath, agentsLink);

    // Both selects show all models + Custom; picking the same model twice is valid
    assert.equal(seenSelectOptions[0]?.length, 3);
    assert.equal(seenSelectOptions[1]?.length, 3);
    assert.ok(seenSelectOptions[1]?.[0]?.includes("gpt-4.1"));

    const written = JSON.parse(fs.readFileSync(configPath, "utf8")) as {
      proposer: { provider: string; baseUrl: string; model: string; apiKeyEnv: string };
      judge: { provider: string; baseUrl: string; model: string; apiKeyEnv: string };
    };
    assert.equal(written.proposer.provider, "openai-compatible");
    assert.equal(written.proposer.baseUrl, "https://api.openai.com/v1");
    assert.equal(written.proposer.model, "gpt-4.1");
    assert.equal(written.proposer.apiKeyEnv, "OPENAI_API_KEY");
    assert.equal(written.judge.provider, "openai-compatible");
    assert.equal(written.judge.baseUrl, "https://api.openai.com/v1");
    assert.equal(written.judge.model, "gpt-4.1");
    assert.equal(written.judge.apiKeyEnv, "OPENAI_API_KEY");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("pi_retro_configure tool lets the pi agent write validated config and initialize harness", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-retro-tool-cfg-"));
  try {
    const harnessDir = path.join(tmpDir, "harness");
    const configPath = path.join(tmpDir, "pi-retro.json");
    const agentsLink = path.join(tmpDir, "agent", "AGENTS.md");

    const summary = await handleConfigureTool(
      {
        harnessRepo: harnessDir,
        linkAgentsMd: true,
        proposer: {
          provider: "openai-compatible",
          baseUrl: "http://localhost:1234/v1",
          model: "qwen2.5-coder-32b",
        },
        judge: {
          provider: "anthropic",
          baseUrl: "https://api.anthropic.com",
          model: "claude-sonnet-4-20250514",
          apiKeyEnv: "ANTHROPIC_API_KEY",
        },
      },
      configPath,
      agentsLink,
    );

    assert.ok(summary.includes("Configured pi-retro"));
    assert.ok(fs.existsSync(configPath));
    assert.ok(fs.existsSync(path.join(harnessDir, ".git")));
    assert.ok(fs.lstatSync(agentsLink).isSymbolicLink());
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("runRetro enforces maxAgentsMdTokens budget, allows shrinking, and passes bounded past-savings brief to Judge", async () => {
  const fx = setupFixture();
  try {
    const tightConfig = validateConfig({
      ...fx.config,
      maxAgentsMdTokens: 60,
      maxHistoryCheckSessions: 5,
    });

    const seenJudgePrompts: string[] = [];
    const budgetProposals: TestProposal[] = [
      {
        id: "bloated-agents", action: "expand", path: "AGENTS.md", title: "Huge wall of text in AGENTS.md",
        rationale: "Run targeted tests before full suite to prevent timeout.",
        evidence: ["session sess-abc: timeout running full suite"], historyCheck: "ok",
        content: "# Harness\n\n" + "Very verbose prose about tests. ".repeat(30),
      },
      {
        id: "terse-agents", action: "update", path: "AGENTS.md", title: "Run targeted tests before full suite",
        rationale: "Avoid timeout running full suite.",
        evidence: ["session sess-abc: timeout running full suite"], historyCheck: "ok",
        content: "# Harness\n\n- Run targeted tests first.\n",
      },
    ];
    const mockLlm = twoPhaseLlm(budgetProposals, (_p, prompt) => {
      seenJudgePrompts.push(prompt.user);
      return JSON.stringify({ verdict: "adopt", reason: "Terse and high ROI.", oscillationRisk: "none" });
    });

    const result = await runRetro(tightConfig, { dryRun: true, llm: mockLlm });
    assert.equal(result.skipped.length, 1);
    assert.ok(result.skipped[0]?.reason.includes("maxAgentsMdTokens"));
    assert.equal(result.adopted.length, 1);
    assert.equal(result.adopted[0]?.id, "terse-agents");

    // Judge received the Token Cost & Bounded Past-Savings Brief
    assert.equal(seenJudgePrompts.length, 1);
    assert.ok(seenJudgePrompts[0]?.includes("TOKEN COST & BOUNDED PAST-SAVINGS BRIEF"));
    assert.ok(seenJudgePrompts[0]?.includes("AGENTS.md budget:"));
    assert.ok(seenJudgePrompts[0]?.includes("Past-history check (bounded to last 1 sessions)"));
    assert.ok(seenJudgePrompts[0]?.includes("1 session(s)"));

    // Unit check for estimateHistoricalSavings
    const est = estimateHistoricalSavings(
      {
        id: "t1",
        action: "update",
        path: "AGENTS.md",
        title: "Run targeted tests before full suite",
        rationale: "Avoid timeout running full suite",
        evidence: ["timeout running full suite"],
        historyCheck: "ok",
        content: "# Harness\n",
      },
      [
        {
          sessionId: "s-past-1",
          filePath: "s1.jsonl",
          mtimeMs: 1,
          turnCount: 3,
          toolErrorCount: 1,
          frictionSignals: [
            { kind: "tool_error", detail: "bash error: timeout running full suite" },
            { kind: "user_correction", detail: "don't run the full suite, run targeted tests" },
          ],
          excerpts: [],
        },
      ],
    );
    assert.equal(est.sessionsChecked, 1);
    assert.equal(est.matchingSessions, 1);
    assert.equal(est.matchingFrictionTurns, 2);
    assert.equal(est.estimatedSavedTokens, 16_000);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

function sseResponse(events: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const ev of events) {
        controller.enqueue(encoder.encode(ev));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
}

test("createFetchLlmClient streams thinking and text tokens for OpenAI-compatible and Anthropic SSE", async () => {
  const sentBodies: Array<Record<string, unknown>> = [];
  const fakeFetch: typeof fetch = async (input, init) => {
    const url = String(input);
    const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    sentBodies.push(body);

    if (url.includes("/chat/completions") && body.model === "qwen-reasoning") {
      return sseResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"Checking "}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":"sessions..."}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"[{\\"id\\":\\"x\\"}]"}}]}\n\n',
        "data: [DONE]\n\n",
      ]);
    }
    if (url.includes("/chat/completions") && body.model === "local-think-tags") {
      // Split <think> and </think> across chunk boundaries
      return sseResponse([
        'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"nk>Step 1: inspect</th"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"ink>{\\"ok\\":true}"}}]}\n\n',
        "data: [DONE]\n\n",
      ]);
    }
    return sseResponse([
      'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"Evaluating ROI..."}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"verdict\\":\\"adopt\\"}"}}\n\n',
      'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]);
  };

  const client = createFetchLlmClient(fakeFetch);

  // 1. OpenAI-compatible reasoning_content SSE
  const openAiEvents: LlmStreamEvent[] = [];
  const openAiText = await client.complete(
    { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "qwen-reasoning" },
    { system: "s", user: "u" },
    undefined,
    (ev) => openAiEvents.push(ev),
  );
  assert.equal(sentBodies[0]?.stream, true);
  assert.equal(openAiText, '[{"id":"x"}]');
  assert.equal(
    openAiEvents.filter((e) => e.kind === "thinking").map((e) => e.delta).join(""),
    "Checking sessions...",
  );
  assert.equal(
    openAiEvents.filter((e) => e.kind === "text").map((e) => e.delta).join(""),
    '[{"id":"x"}]',
  );

  // 2. OpenAI-compatible inline <think>...</think> split across chunks
  const tagEvents: LlmStreamEvent[] = [];
  const tagText = await client.complete(
    { provider: "openai-compatible", baseUrl: "http://localhost:1234/v1", model: "local-think-tags" },
    { system: "s", user: "u" },
    undefined,
    (ev) => tagEvents.push(ev),
  );
  assert.equal(tagText, '{"ok":true}');
  assert.equal(
    tagEvents.filter((e) => e.kind === "thinking").map((e) => e.delta).join(""),
    "Step 1: inspect",
  );

  // 3. Anthropic thinking_delta + text_delta SSE
  const anthEvents: LlmStreamEvent[] = [];
  const anthText = await client.complete(
    { provider: "anthropic", baseUrl: "https://api.anthropic.com", model: "claude-sonnet" },
    { system: "s", user: "u" },
    undefined,
    (ev) => anthEvents.push(ev),
  );
  assert.equal(sentBodies[2]?.stream, true);
  assert.equal(anthText, '{"verdict":"adopt"}');
  assert.equal(
    anthEvents.filter((e) => e.kind === "thinking").map((e) => e.delta).join(""),
    "Evaluating ROI...",
  );
});

test("/retro streams thinking and output live in the TUI and persists thinking in transcript", async () => {
  const fx = setupFixture();
  const originalFetch = globalThis.fetch;
  try {
    let component: { render(width: number): string[]; handleInput(data: string): void } | undefined;
    const snapshots: string[] = [];
    const entries: Array<{ type: string; data: unknown }> = [];
    const appendEntry = (type: string, data: unknown) => entries.push({ type, data });

    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string; messages?: Array<{ content?: string }> };
      if (body.model === "judge-model-b") {
        return sseResponse([
          'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"Judge checking evidence and token ROI."}}\n\n',
          `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":${JSON.stringify(JSON.stringify({ verdict: "reject", reason: "Not recurring yet.", oscillationRisk: "none" }))}}}\n\n`,
        ]);
      }
      const system = body.messages?.[0]?.content ?? "";
      const user = body.messages?.[1]?.content ?? "";
      if (system.includes("Issue Spotter")) {
        return sseResponse([
          'data: {"choices":[{"delta":{"reasoning_content":"Spotting recurring friction across sessions."}}]}\n\n',
          `data: {"choices":[{"delta":{"content":${JSON.stringify(JSON.stringify([checkpointIssues[0]]))}}}]}\n\n`,
          "data: [DONE]\n\n",
        ]);
      }
      const p = checkpointProposalList.find((x) => x.id === firstJsonId(user)) ?? checkpointProposalList[0]!;
      return sseResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"Drafting a concise AGENTS.md update."}}]}\n\n',
        `data: {"choices":[{"delta":{"content":${JSON.stringify(JSON.stringify(p))}}}]}\n\n`,
        "data: [DONE]\n\n",
      ]);
    }) as typeof fetch;

    const ctx: PiCommandContext = {
      ui: {
        notify() {},
        custom(factory) {
          let resolveDone: (value?: unknown) => void = () => {};
          const promise = new Promise<unknown>((resolve) => {
            resolveDone = resolve;
          });
          component = factory(
            {
              requestRender() {
                if (component) {
                  snapshots.push(component.render(120).join("\n"));
                }
              },
            },
            { fg: (_c: string, t: string) => t, bold: (t: string) => t },
            { matches: () => false },
            (value) => resolveDone(value),
          );
          return promise;
        },
      },
      async reload() {},
    };

    await handleRetroCommand("dry-run", ctx, fx.configPath, undefined, appendEntry);

    // Live TUI rendered both thinking tokens and model output as they streamed
    assert.ok(
      snapshots.some((s) => s.includes("Thinking:") && s.includes("Spotting recurring friction")),
      "live TUI showed issue spotter thinking tokens",
    );
    assert.ok(
      snapshots.some((s) => s.includes("Model output:") && s.includes("Rule one")),
      "live TUI showed streamed model output",
    );
    assert.ok(
      snapshots.some((s) => s.includes("Judge checking evidence and token ROI.")),
      "live TUI showed judge thinking tokens",
    );

    // Persisted transcript entries include thinking and render it by default (collapsed)
    const theme = { fg: (_c: string, t: string) => t, bold: (t: string) => t };
    const disc = entries
      .filter((e) => e.type === "pi-retro-discussion")
      .map((e) => e.data as RetroDiscussionEntryData);
    const issuesEntry = disc.find((d) => d.kind === "issues");
    const draftEntry = disc.find((d) => d.kind === "draft");
    const verdictEntry = disc.find((d) => d.kind === "verdict");
    assert.equal(issuesEntry?.thinking, "Spotting recurring friction across sessions.");
    assert.equal(draftEntry?.thinking, "Drafting a concise AGENTS.md update.");
    assert.equal(verdictEntry?.thinking, "Judge checking evidence and token ROI.");

    const renderedVerdict = renderRetroDiscussion(
      { type: "custom", customType: "pi-retro-discussion", data: verdictEntry },
      { expanded: false },
      theme,
    )!.render(120).join("\n");
    assert.ok(renderedVerdict.includes("thinking:"));
    assert.ok(renderedVerdict.includes("Judge checking evidence and token ROI."));
  } finally {
    globalThis.fetch = originalFetch;
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("extractJson recovers from raw newlines, bad backslash escapes, inner code fences, prose brackets, and truncated arrays", () => {
  // 1. Raw newlines and tabs inside string values
  const withRawNewline = '{\n  "title": "Line 1\nLine 2\tindented"\n}';
  assert.deepEqual(extractJson(withRawNewline), { title: "Line 1\nLine 2\tindented" });

  // 2. Invalid backslash escapes (\_, \d, \$, Windows paths) inside strings
  const withBadEscapes = '{"pattern": "\\d+ \\$HOME foo\\_bar C:\\Users\\dev"}';
  assert.deepEqual(extractJson(withBadEscapes), { pattern: "\\d+ \\$HOME foo\\_bar C:\\Users\\dev" });

  // 3. Outer ```json fence wrapping JSON whose content contains inner ```bash fences
  const withInnerFence = [
    "```json",
    '{"id":"s1","content":"# Skill\\n```bash\\necho hi\\n```\\nDone"}',
    "```",
  ].join("\n");
  assert.deepEqual(extractJson(withInnerFence), {
    id: "s1",
    content: "# Skill\n```bash\necho hi\n```\nDone",
  });

  // 4. Prose containing [1] before the actual JSON payload
  const withProseBracket = 'Note [1]: here is the result:\n[{"id":"a","title":"T"}]';
  assert.deepEqual(extractJson(withProseBracket), [{ id: "a", title: "T" }]);

  // 5. Truncated JSON array recovers all complete leading objects
  const truncatedArray = '[{"id":"a","ok":1},{"id":"b","ok":2},{"id":"c","title":"cut off mid';
  assert.deepEqual(extractJson(truncatedArray), [
    { id: "a", ok: 1 },
    { id: "b", ok: 2 },
  ]);
});

test("schema parsers tolerate wrapper objects, single-element arrays, string evidence, and casing", () => {
  const issues = parseIssues(
    JSON.stringify({
      issues: [
        { id: "i1", title: "T1", description: "D1", evidence: "session s1: err" },
        { id: "broken-missing-desc", title: "Bad" },
      ],
    }),
    0,
  );
  assert.equal(issues.length, 1);
  assert.deepEqual(issues[0]?.evidence, ["session s1: err"]);

  const proposal = parseSingleProposal(
    JSON.stringify([
      {
        id: "p1",
        action: "UPDATE",
        path: "AGENTS.md",
        title: "Tighten rule",
        rationale: "Saves tokens",
        evidence: "session s1: retry",
        content: "# Harness\n",
      },
    ]),
  );
  assert.equal(proposal.action, "update");
  assert.deepEqual(proposal.evidence, ["session s1: retry"]);

  const verdict = parseJudgeVerdict(
    JSON.stringify([{ verdict: "ADOPT", reason: "Good ROI.", oscillationRisk: "NONE" }]),
  );
  assert.equal(verdict.verdict, "adopt");
  assert.equal(verdict.oscillationRisk, "none");
});

test("runRetro recovers on 2nd fresh retry when initial reply and 1st repair both fail JSON", async () => {
  const fx = setupFixture();
  try {
    let calls = 0;
    const llm: LlmClient = {
      async complete() {
        calls++;
        if (calls <= 2) {
          return '{"broken": "unterminated';
        }
        return "[]";
      },
    };
    const result = await runRetro(fx.config, { dryRun: true, llm });
    assert.equal(calls, 3);
    assert.equal(result.proposalsReceived, 0);
  } finally {
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});

test("/retro streams thinking in the normal read area (aboveEditor widget) while pinning status at the bottom", async () => {
  const fx = setupFixture();
  const originalFetch = globalThis.fetch;
  try {
    let widgetComp: { render(width: number): string[] } | undefined;
    let statusComp: { render(width: number): string[] } | undefined;
    let widgetPlacement: string | undefined;
    let widgetCleared = false;
    const widgetSnapshots: string[] = [];
    const statusSnapshots: string[] = [];

    globalThis.fetch = (async (_url: unknown, init?: { body?: string }) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { model?: string; messages?: Array<{ content?: string }> };
      if (body.model === "judge-model-b") {
        return sseResponse([
          'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"Checking judge ROI."}}\n\n',
          `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":${JSON.stringify(JSON.stringify({ verdict: "reject", reason: "One-off.", oscillationRisk: "none" }))}}}\n\n`,
        ]);
      }
      const system = body.messages?.[0]?.content ?? "";
      const user = body.messages?.[1]?.content ?? "";
      if (system.includes("Issue Spotter")) {
        return sseResponse([
          'data: {"choices":[{"delta":{"reasoning_content":"Reading sessions carefully."}}]}\n\n',
          `data: {"choices":[{"delta":{"content":${JSON.stringify(JSON.stringify([checkpointIssues[0]]))}}}]}\n\n`,
          "data: [DONE]\n\n",
        ]);
      }
      const p = checkpointProposalList.find((x) => x.id === firstJsonId(user)) ?? checkpointProposalList[0]!;
      return sseResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"Drafting minimal rule."}}]}\n\n',
        `data: {"choices":[{"delta":{"content":${JSON.stringify(JSON.stringify(p))}}}]}\n\n`,
        "data: [DONE]\n\n",
      ]);
    }) as typeof fetch;

    const theme = { fg: (_c: string, t: string) => t, bold: (t: string) => t };
    const ctx: PiCommandContext = {
      ui: {
        notify() {},
        setWidget(key, content, opts) {
          if (key !== "pi-retro-stream") {
            return;
          }
          if (content === undefined) {
            widgetCleared = true;
            widgetComp = undefined;
            return;
          }
          widgetPlacement = opts?.placement;
          if (typeof content === "function") {
            widgetComp = content(
              {
                requestRender() {
                  if (widgetComp) {
                    widgetSnapshots.push(widgetComp.render(120).join("\n"));
                  }
                },
              },
              theme,
            );
          }
        },
        custom(factory) {
          let resolveDone: (value?: unknown) => void = () => {};
          const promise = new Promise<unknown>((resolve) => {
            resolveDone = resolve;
          });
          statusComp = factory(
            {
              requestRender() {
                if (statusComp) {
                  statusSnapshots.push(statusComp.render(120).join("\n"));
                }
              },
            },
            theme,
            { matches: () => false },
            (value) => resolveDone(value),
          );
          return promise;
        },
      },
      async reload() {},
    };

    await handleRetroCommand("dry-run", ctx, fx.configPath);

    assert.equal(widgetPlacement, "aboveEditor");
    assert.equal(widgetCleared, true, "stream widget is cleared once /retro settles");
    // Read area widget received thinking & model output
    assert.ok(widgetSnapshots.some((s) => s.includes("Thinking:") && s.includes("Reading sessions carefully.")));
    assert.ok(widgetSnapshots.some((s) => s.includes("Thinking:") && s.includes("Checking judge ROI.")));
    assert.ok(widgetSnapshots.some((s) => s.includes("Model output:")));
    // Minimal 1-line cancel bar stays compact and does NOT pin multi-line status or duplicate thinking
    assert.ok(statusSnapshots.some((s) => s.includes("Esc: stop & save")));
    assert.ok(statusSnapshots.every((s) => s.split("\n").length === 1), "cancel bar stays a single line");
    assert.ok(statusSnapshots.every((s) => !s.includes("Reading sessions carefully.")));
  } finally {
    globalThis.fetch = originalFetch;
    fs.rmSync(fx.rootDir, { recursive: true, force: true });
  }
});
