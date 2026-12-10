import "server-only";
import fs from "node:fs";
import path from "node:path";

// The About page's numbers, read from the committed final TEST results (results/test/) when
// the page is built. Nothing here is typed by hand: every number comes from those files,
// and any missing file or field stops the build with a clear error instead of a guess.

/** The part of one result file (docs/CONTRACTS.md section 6) that the About page reads. */
export type ResultFile = {
  run_name: string;
  config: { split: { part: string } };
  metrics: { n_cases: number; "recall@5": number };
};

/** recall@5 over several result files taken together, and how many cases that covers. */
export type PooledRecall = { recall: number; nCases: number };

/** What the auto-accept report says: the precision target and the threshold chosen on DEV. */
export type AutoAccept = { precisionTarget: number; chosenThreshold: number | null };

/**
 * The project's headline number (docs/EVAL-RULES.md section 5): recall@5 of the final step on
 * the NIST 800-53 TEST half, with its bootstrap confidence interval, as its file stores them.
 */
export type Headline = {
  recall: number;
  ciLow: number;
  ciHigh: number;
  ciLevel: number;
  nCases: number;
};

/** Everything the About page shows about the final TEST run. */
export type FinalResults = {
  baseline: PooledRecall;
  step1b: PooledRecall;
  step6b: PooledRecall;
  nCases: number;
  headline: Headline;
  autoAccept: AutoAccept;
};

// The final TEST run's files, one per standard (NIST 800-53 v5, ISO 27001, CWE) for each
// step that was scored; docs/TEST-RESULTS.md is made from the same files.
export const RESULT_FILES = {
  baseline: [
    "w2_test_baseline_nist_title-statement.json",
    "w2_test_baseline_iso-27001.json",
    "w2_test_baseline_cwe.json",
  ],
  step1b: [
    "w2_test_s1b_hybrid-rrf60-fts-title_nist.json",
    "w2_test_s1b_hybrid-rrf60-fts-title_iso-27001.json",
    "w2_test_s1b_hybrid-rrf60-fts-title_cwe.json",
  ],
  step6b: [
    "w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_nist-800-53-v5.json",
    "w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_iso-27001.json",
    "w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_cwe.json",
  ],
} as const;

// Step 6b's auto-accept report on combined TEST (precision target, threshold chosen on DEV).
export const THRESHOLD_FILE = "w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_threshold.json";

// The headline's file: step 6b on the NIST 800-53 TEST half (EVAL-RULES section 5 makes NIST
// recall@5 with its 95% CI the headline; the combined number is reported next to it).
export const HEADLINE_FILE = RESULT_FILES.step6b[0];

/**
 * The repo's results/test/ folder. `next build` and Vitest both run from ui/, so the
 * folder is one level up from the working directory.
 */
export function defaultResultsDir(): string {
  return path.join(process.cwd(), "..", "results", "test");
}

/**
 * recall@5 over all the cases of several result files: the sum of n_cases x recall@5,
 * divided by the sum of n_cases.
 *
 * Why this is exact: the repo pools runs (compliance_mapper/pooling.py) by concatenating
 * their per-case records and recomputing the mean over all of them, so a pooled recall@5 is
 * the case-weighted mean of the per-standard recall@5 values. Each file stores its mean
 * rounded to 6 decimals, so this can differ from the pooled value by at most half a unit
 * in the 6th decimal. It re-implements no metric: it only averages numbers the files store.
 */
export function pooledRecallAt5(files: ResultFile[]): PooledRecall {
  let weightedSum = 0;
  let nCases = 0;
  for (const file of files) {
    weightedSum += file.metrics.n_cases * file.metrics["recall@5"];
    nCases += file.metrics.n_cases;
  }
  if (nCases === 0) {
    throw new Error("pooledRecallAt5: no cases to pool");
  }
  return { recall: weightedSum / nCases, nCases };
}

/** True for a plain JSON object (not null, not an array), so its fields can be read. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * The value at a path of keys (e.g. ["config", "split", "part"]) in parsed JSON. Throws,
 * naming the file and the field, if any key on the way is missing.
 */
function pick(root: unknown, keys: string[], file: string): unknown {
  let value = root;
  for (const key of keys) {
    if (!isRecord(value) || !(key in value)) {
      throw new Error(`final results: ${file} has no field ${keys.join(".")}`);
    }
    value = value[key];
  }
  return value;
}

/** Like pick, but the value must also be a finite number. */
function pickNumber(root: unknown, keys: string[], file: string): number {
  const value = pick(root, keys, file);
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`final results: ${file} field ${keys.join(".")} is not a number`);
  }
  return value;
}

/** Reads and parses one JSON file from the results folder; throws if it is missing. */
function readJson(dir: string, name: string): unknown {
  const file = path.join(dir, name);
  if (!fs.existsSync(file)) {
    throw new Error(`final results: missing file ${file}`);
  }
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch (error) {
    throw new Error(`final results: ${file} is not valid JSON (${String(error)})`);
  }
}

/**
 * Reads one result file and checks the fields the page needs. Throws unless the file
 * scored the TEST half (config.split.part is "test"), so a DEV number can never appear
 * on the page as a TEST result.
 */
export function readResultFile(dir: string, name: string): ResultFile {
  const raw = readJson(dir, name);
  const runName = pick(raw, ["run_name"], name);
  if (typeof runName !== "string") {
    throw new Error(`final results: ${name} field run_name is not a string`);
  }
  const part = pick(raw, ["config", "split", "part"], name);
  if (part !== "test") {
    throw new Error(
      `final results: ${name} has config.split.part ${JSON.stringify(part)}, not "test"`,
    );
  }
  const nCases = pickNumber(raw, ["metrics", "n_cases"], name);
  if (!Number.isInteger(nCases) || nCases < 1) {
    throw new Error(`final results: ${name} field metrics.n_cases is not a positive whole number`);
  }
  const recall = pickNumber(raw, ["metrics", "recall@5"], name);
  if (recall < 0 || recall > 1) {
    throw new Error(`final results: ${name} field metrics.recall@5 is not between 0 and 1`);
  }
  return {
    run_name: runName,
    config: { split: { part } },
    metrics: { n_cases: nCases, "recall@5": recall },
  };
}

/**
 * Reads the headline from one result file: its recall@5, the confidence interval of recall@5
 * (metrics_ci) and that interval's level (ci_method.level), as the file stores them. The
 * same checks as readResultFile apply first (a TEST file, the fields present), and the
 * interval must be two numbers, low then high.
 */
export function readHeadline(dir: string, name: string): Headline {
  const file = readResultFile(dir, name);
  const raw = readJson(dir, name);
  const ci = pick(raw, ["metrics_ci", "recall@5"], name);
  if (
    !Array.isArray(ci) ||
    ci.length !== 2 ||
    !ci.every((bound) => typeof bound === "number" && Number.isFinite(bound)) ||
    ci[0] > ci[1]
  ) {
    throw new Error(`final results: ${name} field metrics_ci.recall@5 is not [low, high]`);
  }
  const ciLevel = pickNumber(raw, ["ci_method", "level"], name);
  return {
    recall: file.metrics["recall@5"],
    ciLow: ci[0],
    ciHigh: ci[1],
    ciLevel,
    nCases: file.metrics.n_cases,
  };
}

/**
 * Reads the auto-accept report: the precision target, the threshold chosen on DEV (null
 * when none reached the target, i.e. auto-accept is off) and its number of cases.
 */
export function readThresholdFile(dir: string, name: string): AutoAccept & { nCases: number } {
  const raw = readJson(dir, name);
  const precisionTarget = pickNumber(raw, ["precision_target"], name);
  const chosen = pick(raw, ["chosen_threshold"], name);
  if (chosen !== null && (typeof chosen !== "number" || !Number.isFinite(chosen))) {
    throw new Error(`final results: ${name} field chosen_threshold is neither null nor a number`);
  }
  const nCases = pickNumber(raw, ["n_cases"], name);
  return { precisionTarget, chosenThreshold: chosen, nCases };
}

/**
 * Loads everything the About page shows: pooled recall@5 of the baseline, step 1b and
 * step 6b on the combined TEST set, the NIST headline with its CI, and the auto-accept
 * report. Throws if the three steps
 * (or the auto-accept report) do not cover the same number of cases, because then they
 * would not be scored on the same TEST set.
 */
export function loadFinalResults(dir: string = defaultResultsDir()): FinalResults {
  const pool = (names: readonly string[]) =>
    pooledRecallAt5(names.map((name) => readResultFile(dir, name)));
  const baseline = pool(RESULT_FILES.baseline);
  const step1b = pool(RESULT_FILES.step1b);
  const step6b = pool(RESULT_FILES.step6b);
  if (step1b.nCases !== baseline.nCases || step6b.nCases !== baseline.nCases) {
    throw new Error(
      `final results: the steps cover different case totals (baseline ${baseline.nCases}, ` +
        `step 1b ${step1b.nCases}, step 6b ${step6b.nCases})`,
    );
  }
  const threshold = readThresholdFile(dir, THRESHOLD_FILE);
  if (threshold.nCases !== baseline.nCases) {
    throw new Error(
      `final results: ${THRESHOLD_FILE} covers ${threshold.nCases} cases, ` +
        `the result files ${baseline.nCases}`,
    );
  }
  return {
    baseline,
    step1b,
    step6b,
    nCases: baseline.nCases,
    headline: readHeadline(dir, HEADLINE_FILE),
    autoAccept: {
      precisionTarget: threshold.precisionTarget,
      chosenThreshold: threshold.chosenThreshold,
    },
  };
}
