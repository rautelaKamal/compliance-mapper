import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import {
  HEADLINE_FILE,
  RESULT_FILES,
  THRESHOLD_FILE,
  loadFinalResults,
  pooledRecallAt5,
  type ResultFile,
} from "../lib/final-results";

// A made-up result file with only the fields the loader reads.
function resultFile(nCases: number, recall: number, part = "test"): ResultFile {
  return {
    run_name: "made-up",
    config: { split: { part } },
    metrics: { n_cases: nCases, "recall@5": recall },
  };
}

describe("pooledRecallAt5", () => {
  test("is the case-weighted mean of the files' recall@5", () => {
    // (2 x 0.5 + 6 x 0.25) / 8 = 2.5 / 8
    const pooled = pooledRecallAt5([resultFile(2, 0.5), resultFile(6, 0.25)]);
    expect(pooled.recall).toBeCloseTo(0.3125, 12);
    expect(pooled.nCases).toBe(8);
  });

  test("one file gives back its own recall@5", () => {
    const pooled = pooledRecallAt5([resultFile(40, 0.42)]);
    expect(pooled.recall).toBeCloseTo(0.42, 12); // 40 x 0.42 / 40 is not exact in floating point
    expect(pooled.nCases).toBe(40);
  });

  test("no cases at all throws instead of dividing by zero", () => {
    expect(() => pooledRecallAt5([])).toThrow(/no cases/);
  });
});

describe("loadFinalResults on the committed results/test/ files", () => {
  // These expectations are the only place the final numbers are typed, as a check of the
  // loader against docs/TEST-RESULTS.md (combined TEST: 0.2684, 0.3335, 0.5053).
  test("gives the baseline, step 1b and step 6b recall@5 over 255 cases", () => {
    const results = loadFinalResults();
    expect(results.baseline.recall.toFixed(3)).toBe("0.268");
    // 0.33349 to 3 decimals (docs/TEST-RESULTS.md shows it as 0.3335 to 4 decimals).
    expect(results.step1b.recall.toFixed(3)).toBe("0.333");
    expect(results.step6b.recall.toFixed(3)).toBe("0.505");
    expect(results.nCases).toBe(255);
    expect(results.autoAccept).toEqual({ precisionTarget: 0.7, chosenThreshold: null });
  });

  test("gives the NIST headline with its CI (README: 0.5000 [0.420, 0.580], n=150)", () => {
    expect(loadFinalResults().headline).toEqual({
      recall: 0.5,
      ciLow: 0.42,
      ciHigh: 0.58,
      ciLevel: 0.95,
      nCases: 150,
    });
  });
});

describe("loadFinalResults fails loudly", () => {
  let dir: string;

  // Writes one made-up result file into the temporary folder.
  function writeResult(name: string, nCases: number, recall: number, part = "test") {
    const file = {
      ...resultFile(nCases, recall, part),
      metrics_ci: { "recall@5": [recall - 0.1, recall + 0.1] },
      ci_method: { level: 0.95 },
    };
    fs.writeFileSync(path.join(dir, name), JSON.stringify(file));
  }

  // Writes a full made-up set: 10 + 20 + 30 cases per step, and the threshold report.
  function writeFullSet() {
    for (const names of Object.values(RESULT_FILES)) {
      names.forEach((name, index) => writeResult(name, (index + 1) * 10, 0.5));
    }
    fs.writeFileSync(
      path.join(dir, THRESHOLD_FILE),
      JSON.stringify({ precision_target: 0.8, chosen_threshold: 0.9, n_cases: 60 }),
    );
  }

  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "about-final-results-"));
  });

  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  test("a complete made-up set loads, with a chosen threshold kept as a number", () => {
    writeFullSet();
    writeResult(RESULT_FILES.step6b[2], 30, 0.9);
    const results = loadFinalResults(dir);
    // step 6b: (10 x 0.5 + 20 x 0.5 + 30 x 0.9) / 60 = 42 / 60
    expect(results.step6b.recall).toBeCloseTo(0.7, 12);
    expect(results.baseline.recall).toBeCloseTo(0.5, 12);
    expect(results.nCases).toBe(60);
    expect(results.autoAccept).toEqual({ precisionTarget: 0.8, chosenThreshold: 0.9 });
  });

  test("a headline file without its recall@5 CI throws and names the field", () => {
    writeFullSet();
    fs.writeFileSync(
      path.join(dir, HEADLINE_FILE),
      JSON.stringify({ ...resultFile(10, 0.5), ci_method: { level: 0.95 } }),
    );
    expect(() => loadFinalResults(dir)).toThrow(/has no field metrics_ci\.recall@5/);
  });

  test("a missing result file throws and names it", () => {
    writeFullSet();
    fs.rmSync(path.join(dir, RESULT_FILES.step1b[1]));
    expect(() => loadFinalResults(dir)).toThrow(/missing file .*iso-27001\.json/);
  });

  test("a missing threshold report throws", () => {
    writeFullSet();
    fs.rmSync(path.join(dir, THRESHOLD_FILE));
    expect(() => loadFinalResults(dir)).toThrow(/missing file .*threshold\.json/);
  });

  test("a result file that scored DEV, not TEST, throws", () => {
    writeFullSet();
    writeResult(RESULT_FILES.baseline[0], 10, 0.5, "dev");
    expect(() => loadFinalResults(dir)).toThrow(/config\.split\.part "dev", not "test"/);
  });

  test("steps with different case totals throw", () => {
    writeFullSet();
    writeResult(RESULT_FILES.step6b[0], 11, 0.5);
    expect(() => loadFinalResults(dir)).toThrow(/different case totals/);
  });

  test("a threshold report over another number of cases throws", () => {
    writeFullSet();
    fs.writeFileSync(
      path.join(dir, THRESHOLD_FILE),
      JSON.stringify({ precision_target: 0.8, chosen_threshold: null, n_cases: 59 }),
    );
    expect(() => loadFinalResults(dir)).toThrow(/covers 59 cases/);
  });

  test("a result file without recall@5 throws and names the field", () => {
    writeFullSet();
    fs.writeFileSync(
      path.join(dir, RESULT_FILES.baseline[2]),
      JSON.stringify({ run_name: "x", config: { split: { part: "test" } }, metrics: { n_cases: 30 } }),
    );
    expect(() => loadFinalResults(dir)).toThrow(/has no field metrics\.recall@5/);
  });

  test("a threshold report without chosen_threshold throws", () => {
    writeFullSet();
    fs.writeFileSync(
      path.join(dir, THRESHOLD_FILE),
      JSON.stringify({ precision_target: 0.8, n_cases: 60 }),
    );
    expect(() => loadFinalResults(dir)).toThrow(/has no field chosen_threshold/);
  });
});
