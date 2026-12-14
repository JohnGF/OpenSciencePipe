"use client";

import { useState } from "react";
import {
  buildReviewPlan,
  recommendWorkflow,
  type Comparison,
  type Evidence,
  type ReviewAnswers,
  type ReviewGoal,
  type SearchSettings,
} from "./reviewPlan";

const selectStyle = "mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800";

export default function ReviewPlanner({ search }: { search: SearchSettings }) {
  const [answers, setAnswers] = useState<ReviewAnswers>({
    goal: "explore",
    evidence: "unsure",
    comparison: "unsure",
    protocolReady: false,
  });
  const recommendation = recommendWorkflow(answers);
  const filename = recommendation.mode ? "review_run_config.json" : "review_plan.json";
  const reversedYears = search.start_year !== undefined && search.end_year !== undefined
    && search.start_year > search.end_year;
  const canDownload = Boolean(search.query.trim()) && !reversedYears;
  const needsProtocol = answers.goal === "screen" || answers.goal === "pool";

  function downloadPlan() {
    const plan = buildReviewPlan(answers, search);
    const blob = new Blob([JSON.stringify(plan, null, 2) + "\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <details className="rounded-xl border border-slate-200 bg-slate-50 p-4">
      <summary className="cursor-pointer font-medium text-slate-900">Plan a review</summary>
      <div className="mt-4 grid gap-4">
        <label className="text-sm font-medium text-slate-700">
          What do you want to do?
          <select
            className={selectStyle}
            value={answers.goal}
            onChange={(event) => setAnswers({ ...answers, goal: event.target.value as ReviewGoal })}
          >
            <option value="explore">Explore what evidence is available</option>
            <option value="map">Map themes and citation networks</option>
            <option value="screen">Screen studies against eligibility criteria</option>
            <option value="pool">Prepare effects for quantitative synthesis</option>
            <option value="qualitative">Plan a qualitative synthesis</option>
            <option value="mixed">Plan a mixed-methods synthesis</option>
          </select>
        </label>
        {answers.goal === "pool" && (
          <div className="grid gap-4 sm:grid-cols-2">
            <label className="text-sm font-medium text-slate-700">
              What evidence will you use?
              <select
                className={selectStyle}
                value={answers.evidence}
                onChange={(event) => setAnswers({ ...answers, evidence: event.target.value as Evidence })}
              >
                <option value="unsure">Still deciding</option>
                <option value="primary">Primary studies</option>
                <option value="reviews">Published reviews</option>
                <option value="mixed">Primary studies and reviews</option>
              </select>
            </label>
            <label className="text-sm font-medium text-slate-700">
              What comparison are you making?
              <select
                className={selectStyle}
                value={answers.comparison}
                onChange={(event) => setAnswers({ ...answers, comparison: event.target.value as Comparison })}
              >
                <option value="unsure">Still deciding</option>
                <option value="pairwise">One intervention versus a comparator</option>
                <option value="multiple">Multiple competing interventions</option>
                <option value="none">No intervention comparison</option>
              </select>
            </label>
          </div>
        )}
        {needsProtocol && (
          <label className="flex items-start gap-2 text-sm text-slate-700">
            <input
              type="checkbox"
              className="mt-0.5"
              checked={answers.protocolReady}
              onChange={(event) => setAnswers({ ...answers, protocolReady: event.target.checked })}
            />
            I have defined the review question and eligibility criteria.
          </label>
        )}
        <div className="rounded-lg border border-blue-100 bg-white p-3" aria-live="polite">
          <h3 className="font-medium text-slate-900">{recommendation.title}</h3>
          <p className="mt-1 text-sm text-slate-600">{recommendation.reason}</p>
          {recommendation.mode && (
            <code className="mt-2 block break-all text-xs text-slate-600">
              biblio-pipeline --config {filename}
            </code>
          )}
        </div>
        {reversedYears && <p className="text-sm text-red-700">Set an end year on or after the start year.</p>}
        {!search.query.trim() && <p className="text-sm text-slate-600">Enter your search query above to save the plan.</p>}
        <button
          type="button"
          className="justify-self-start rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-50"
          disabled={!canDownload}
          onClick={downloadPlan}
        >
          Download {recommendation.mode ? "run configuration" : "review plan"}
        </button>
      </div>
    </details>
  );
}
