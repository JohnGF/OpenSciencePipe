export type ReviewGoal = "explore" | "map" | "screen" | "pool" | "qualitative" | "mixed";
export type Evidence = "primary" | "reviews" | "mixed" | "unsure";
export type Comparison = "pairwise" | "multiple" | "none" | "unsure";

export type ReviewAnswers = {
  goal: ReviewGoal;
  evidence: Evidence;
  comparison: Comparison;
  protocolReady: boolean;
};

type Recommendation =
  | { title: string; reason: string; mode: "biblio" | "systematic" | "meta" }
  | { title: string; reason: string; mode: null };

export type SearchSettings = {
  query: string;
  limit: number;
  start_year?: number;
  end_year?: number;
};

export function recommendWorkflow(answers: ReviewAnswers): Recommendation {
  if (answers.goal === "explore") {
    return {
      title: "Preliminary search",
      reason: "Fetch a small sample to see what evidence is available before settling on a review method.",
      mode: null,
    };
  }
  if (answers.goal === "map") {
    return {
      title: "Science mapping",
      reason: "Explore publication patterns, themes, and citation networks.",
      mode: "biblio",
    };
  }
  if (answers.goal === "qualitative" || answers.goal === "mixed") {
    return {
      title: "Plan the synthesis method",
      reason: "Specify how you will appraise and synthesize the qualitative evidence. You can use Search & Collect to find candidate records.",
      mode: null,
    };
  }
  if (!answers.protocolReady) {
    return {
      title: "Define the review criteria",
      reason: "Write down the review question and eligibility criteria. A preliminary search can help you refine them.",
      mode: null,
    };
  }
  if (answers.goal === "screen") {
    return {
      title: "Systematic screening",
      reason: "Search and screen records against your eligibility criteria. Add your criteria file to the downloaded configuration before running.",
      mode: "systematic",
    };
  }
  if (answers.evidence !== "primary" || answers.comparison !== "pairwise") {
    return {
      title: "Check the synthesis design",
      reason: "The current preparation workflow is intended for pairwise comparisons of primary studies. Choose the appropriate method for other evidence or comparison designs before pooling.",
      mode: null,
    };
  }
  return {
    title: "Prepare effects for review",
    reason: "Extract candidate effects into a review sheet. Confirm eligibility, outcome, and uncertainty before submitting values for pooling.",
    mode: "meta",
  };
}

export function buildReviewPlan(answers: ReviewAnswers, search: SearchSettings) {
  const recommendation = recommendWorkflow(answers);
  const review_plan = {
    version: 1,
    answers,
    search: { ...search, query: search.query.trim() },
    recommendation,
  };
  if (!recommendation.mode) return { review_plan };

  return {
    ...review_plan.search,
    mode: recommendation.mode,
    ...(recommendation.mode === "meta" ? { meta_review_only: true } : {}),
    review_plan,
  };
}
