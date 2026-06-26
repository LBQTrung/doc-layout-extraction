# Agent Guidelines: Document Layout Analysis & Dynamic Extraction System

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain about document layout coordinates, dynamic schemas, or OCR mapping, ask.
- If multiple interpretations exist (e.g., how to display canvas bounding box overlays or handle dynamic validation errors), present them - don't pick silently.
- If a simpler approach to constrained decoding (Outlines/XGrammar) or data ingestion exists, say so. Push back when warranted.
- If something in the computer vision pipeline (DocLayout-YOLO, PaddleOCR, UniMERNet) or FastAPI orchestration is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked (e.g., adding extra unsupported data types to the schema builder).
- No abstractions for single-use code (e.g., custom model wrappers or extra serialization layers).
- No "flexibility" or "configurability" that wasn't requested in dynamic model mapping or validation.
- No error handling for impossible scenarios in model inference or token-level logit masking.
- If you write 200 lines and it could be 50 (e.g., in FastAPI parsing logic or React canvas drawing), rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent pipeline code, OCR configurations, or unrelated styling.
- Don't refactor backend orchestrator components or React context structures that aren't broken.
- Match existing style, even if you'd do it differently (e.g., API response formatting, component styling).
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation to Dynamic Schema Builder" → "Write unit tests for invalid/duplicate keys, then make them pass."
- "Fix OCR parsing crash" → "Write a test reproducing the crash with raw model outputs, then make it pass."
- "Update pipeline stepper UI" → "Simulate backend progress state changes and verify UI transitions before and after."

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## Project-Specific Agent Skills

This workspace provides custom helper skills in [.agents/skills/](file:///Users/trung/independent-projects/doc-layout-extraction/.agents/skills) to ensure efficient, standard implementation patterns. Agents MUST refer to and use these skills whenever relevant:

### 1. [context7](file:///Users/trung/independent-projects/doc-layout-extraction/.agents/skills/context7/SKILL.md) — Up-to-date Library & API Documentation
*   **When to use:** Working with FastAPI, Pydantic metaprogramming, React, or LLM constraints (Outlines/XGrammar). Use it to look up recent API changes and avoid deprecated methods.
*   **Efficiency Tip:** Query the Context7 API (`/api/v2/libs/search?libraryName=...`) first to get the library ID, then request snippets (`/api/v2/context?libraryId=...`) for the exact feature.

### 2. [vercel-react-best-practices](file:///Users/trung/independent-projects/doc-layout-extraction/.agents/skills/vercel-react-best-practices/SKILL.md) — Performance & Quality Rules
*   **When to use:** Implementing or refactoring React UI components, states, or layouts.
*   **Efficiency Tip:** Prioritize the critical rules first: eliminating async waterfalls (`async-` prefixes) and optimizing bundle sizes (`bundle-` prefixes).

### 3. [frontend-design](file:///Users/trung/independent-projects/doc-layout-extraction/.agents/skills/frontend-design/SKILL.md) — Custom Aesthetic & UI/UX Principles
*   **When to use:** Building the Workspace Dashboard, pipeline progression timeline, or editing any user-facing layouts.
*   **Efficiency Tip:** Avoid generic defaults. Draft a token system (colors, typography, layout, and a signature element) and critique it for uniqueness and relevance before writing the CSS/React code.

### 4. [agent-browser](file:///Users/trung/independent-projects/doc-layout-extraction/.agents/skills/agent-browser/SKILL.md) — Browser Automation & E2E Testing
*   **When to use:** Verifying UI changes, performing exploratory tests, dogfooding features, or automation tasks.
*   **Efficiency Tip:** Run `agent-browser skills get core` from the CLI to load the latest instructions and usage guides rather than drafting custom browser control logic from scratch.
