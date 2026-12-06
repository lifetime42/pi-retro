import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_HARNESS_REPO,
  defaultAgentPath,
  expandHome,
  type LlmProvider,
  type ModelConfig,
} from "./config.ts";

const TEMPLATE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "harness-template");

export { DEFAULT_HARNESS_REPO };

export interface PiRegistryModel {
  provider: string;
  id: string;
  name?: string;
  api?: string;
  baseUrl?: string;
}

const KNOWN_PROVIDER_DEFAULTS: Record<
  string,
  { provider: LlmProvider; baseUrl: string; apiKeyEnv?: string }
> = {
  anthropic: {
    provider: "anthropic",
    baseUrl: "https://api.anthropic.com",
    apiKeyEnv: "ANTHROPIC_API_KEY",
  },
  openai: {
    provider: "openai-compatible",
    baseUrl: "https://api.openai.com/v1",
    apiKeyEnv: "OPENAI_API_KEY",
  },
  openrouter: {
    provider: "openai-compatible",
    baseUrl: "https://openrouter.ai/api/v1",
    apiKeyEnv: "OPENROUTER_API_KEY",
  },
  groq: {
    provider: "openai-compatible",
    baseUrl: "https://api.groq.com/openai/v1",
    apiKeyEnv: "GROQ_API_KEY",
  },
  xai: {
    provider: "openai-compatible",
    baseUrl: "https://api.x.ai/v1",
    apiKeyEnv: "XAI_API_KEY",
  },
  mistral: {
    provider: "openai-compatible",
    baseUrl: "https://api.mistral.ai/v1",
    apiKeyEnv: "MISTRAL_API_KEY",
  },
  deepseek: {
    provider: "openai-compatible",
    baseUrl: "https://api.deepseek.com/v1",
    apiKeyEnv: "DEEPSEEK_API_KEY",
  },
  ollama: {
    provider: "openai-compatible",
    baseUrl: "http://localhost:11434/v1",
  },
  lmstudio: {
    provider: "openai-compatible",
    baseUrl: "http://localhost:1234/v1",
  },
};

export function modelConfigFromRegistry(model: PiRegistryModel): ModelConfig {
  const providerKey = model.provider.trim().toLowerCase();
  const known = KNOWN_PROVIDER_DEFAULTS[providerKey];

  const isAnthropic =
    model.api === "anthropic-messages" ||
    providerKey === "anthropic" ||
    known?.provider === "anthropic";

  const provider: LlmProvider = isAnthropic ? "anthropic" : "openai-compatible";
  const baseUrl =
    model.baseUrl?.trim() ||
    known?.baseUrl ||
    (isAnthropic ? "https://api.anthropic.com" : "http://localhost:1234/v1");

  const cfg: ModelConfig = {
    provider,
    baseUrl,
    model: model.id.trim(),
    piProvider: model.provider.trim(),
  };

  if (known?.apiKeyEnv) {
    cfg.apiKeyEnv = known.apiKeyEnv;
  }

  return cfg;
}

export function formatRegistryModelOption(model: PiRegistryModel): string {
  const label = `${model.provider}/${model.id}`;
  if (model.name && model.name !== model.id) {
    return `${label} (${model.name})`;
  }
  return label;
}

const STARTER_AGENTS_MD = `# Agent Harness Instructions

Core operating guidelines, guardrails, and tool usage rules for \`pi\`.
This file is managed by \`pi-retro\` in a dedicated git repository.

## General Principles

- Keep changes minimal, targeted, and directly tied to the user's request.
- Read relevant files before editing; never guess file contents or APIs.
- Verify changes with targeted tests before running broader suites.
- When a tool fails, inspect the error output carefully before retrying with a different approach.

## Safety & Guardrails

- Never print, log, or commit secrets, API keys, or credentials.
- Ask before destructive or irreversible operations.
`;

const STARTER_DECISIONS_MD = `# Rejected Proposals (Anti-Oscillation Log)

This file records proposals rejected by the Judge model during \`/retro\` runs.
Both the Proposer and Judge read this file alongside the full git history to avoid
re-introducing rejected or reverted ideas without new evidence addressing the original failure reason.
`;

function readStarterTemplate(relPath: string, fallback: string): string {
  const candidate = path.join(TEMPLATE_DIR, relPath);
  if (fs.existsSync(candidate)) {
    return fs.readFileSync(candidate, "utf8");
  }
  return fallback;
}

function hasGitConfig(cwd: string, key: string): boolean {
  try {
    const out = execFileSync("git", ["config", "--get", key], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    return out.length > 0;
  } catch {
    return false;
  }
}

export function setupHarnessRepo(
  harnessPath: string,
  remoteUrl?: string,
): {
  harnessRepo: string;
  initialized: boolean;
  remoteConfigured: boolean;
} {
  const targetDir = path.resolve(expandHome(harnessPath));
  let initialized = false;

  if (!fs.existsSync(path.join(targetDir, ".git"))) {
    fs.mkdirSync(path.join(targetDir, "skills"), { recursive: true });
    fs.mkdirSync(path.join(targetDir, "prompts"), { recursive: true });

    const agentsPath = path.join(targetDir, "AGENTS.md");
    if (!fs.existsSync(agentsPath)) {
      fs.writeFileSync(agentsPath, readStarterTemplate("AGENTS.md", STARTER_AGENTS_MD), "utf8");
    }
    const decisionsPath = path.join(targetDir, "DECISIONS.md");
    if (!fs.existsSync(decisionsPath)) {
      fs.writeFileSync(decisionsPath, readStarterTemplate("DECISIONS.md", STARTER_DECISIONS_MD), "utf8");
    }
    const skillsKeep = path.join(targetDir, "skills", ".gitkeep");
    if (!fs.existsSync(skillsKeep)) {
      fs.writeFileSync(skillsKeep, "", "utf8");
    }
    const promptsKeep = path.join(targetDir, "prompts", ".gitkeep");
    if (!fs.existsSync(promptsKeep)) {
      fs.writeFileSync(promptsKeep, "", "utf8");
    }
    // Starter bench tasks; never overwrite evals the user already has.
    const templateEvals = path.join(TEMPLATE_DIR, "evals");
    if (fs.existsSync(templateEvals)) {
      fs.cpSync(templateEvals, path.join(targetDir, "evals"), { recursive: true, force: false });
    }

    execFileSync("git", ["init", "-b", "main"], { cwd: targetDir, stdio: "ignore" });
    if (!hasGitConfig(targetDir, "user.name")) {
      execFileSync("git", ["config", "user.name", "pi-retro"], { cwd: targetDir });
    }
    if (!hasGitConfig(targetDir, "user.email")) {
      execFileSync("git", ["config", "user.email", "pi-retro@local"], { cwd: targetDir });
    }
    execFileSync("git", ["add", "-A"], { cwd: targetDir, stdio: "ignore" });
    execFileSync("git", ["commit", "-m", "chore: initialize pi-retro harness"], {
      cwd: targetDir,
      stdio: "ignore",
    });
    initialized = true;
  }

  let remoteConfigured = false;
  const trimmedRemote = remoteUrl?.trim();
  if (trimmedRemote) {
    let hasOrigin = false;
    try {
      execFileSync("git", ["remote", "get-url", "origin"], {
        cwd: targetDir,
        stdio: "ignore",
      });
      hasOrigin = true;
    } catch {
      hasOrigin = false;
    }

    if (hasOrigin) {
      execFileSync("git", ["remote", "set-url", "origin", trimmedRemote], { cwd: targetDir });
    } else {
      execFileSync("git", ["remote", "add", "origin", trimmedRemote], { cwd: targetDir });
    }
    remoteConfigured = true;
  }

  return { harnessRepo: targetDir, initialized, remoteConfigured };
}

function isBrokenSymlink(filePath: string): boolean {
  try {
    fs.lstatSync(filePath);
    return true;
  } catch {
    return false;
  }
}

export function ensureSymlink(
  linkPath: string,
  targetPath: string,
): "created" | "already-linked" | "skipped-existing" {
  const resolvedLink = path.resolve(expandHome(linkPath));
  const resolvedTarget = path.resolve(expandHome(targetPath));

  if (fs.existsSync(resolvedLink) || isBrokenSymlink(resolvedLink)) {
    const stat = fs.lstatSync(resolvedLink);
    if (stat.isSymbolicLink()) {
      const currentTarget = path.resolve(
        path.dirname(resolvedLink),
        fs.readlinkSync(resolvedLink),
      );
      if (currentTarget === resolvedTarget) {
        return "already-linked";
      }
    }
    return "skipped-existing";
  }

  fs.mkdirSync(path.dirname(resolvedLink), { recursive: true });
  fs.symlinkSync(resolvedTarget, resolvedLink);
  return "created";
}

export function defaultAgentsSymlinkPath(): string {
  return path.resolve(expandHome(defaultAgentPath("AGENTS.md")));
}
