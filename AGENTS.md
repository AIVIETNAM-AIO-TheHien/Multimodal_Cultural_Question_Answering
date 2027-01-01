# Working in MMCultureQA

This repository covers SemEval 2027 Task 2, written English questions about MENA images (`qa_mena_en`). Start here when opening a session.

1. **Orient.** From the repository root run `git status --short --branch` and `git rev-parse --short HEAD`. Check `git remote -v` before remote work. Preserve existing edits. Open [STATUS](docs/STATUS.md) and the active plan for your task, if one exists.
2. **Load the smallest useful context.** Pick the relevant row in [ARCHITECTURE](docs/ARCHITECTURE.md). Read its entry point, the function it calls, its closest test and the evidence for the claim you need. Follow imports or search symbols if a dependency crosses that boundary. For research scope changes consult [ROADMAP](docs/ROADMAP.md) and [DECISIONS](docs/DECISIONS.md).
3. **Plan.** State the outcome, files in scope and observable acceptance checks. Use [PLANS](docs/PLANS.md) for complex or resumable work. Assign distinct file ownership when collaborating.
4. **Implement.** Select the existing MMQA project in Antigravity before sending a coding task via `agy`. Reuse its history and send the current objective, constraints and acceptance checks. Report project or model access problems. Use task skills when available (ponytail for code, notebook tooling for notebooks, data-quality tooling for split or metric investigations). Keep downloaded data, checkpoints and credentials out of Git.
5. **Verify.** Review the diff independently. Run the closest tests and exercise the actual entry point. After pipeline edits, smoke-test real IDs, questions and images before a full split. Use the [benchmark runbook](README.md) or [annotation protocol](annotation/README.md) for task-specific checks. For docs, resolve links from each file and trace claims to the cited source.
6. **Document and hand off.** Update the document that owns the changed fact using its update rule. Report branch/revision, changed files, checks and outcomes (including skips), evidence, open questions and the next action. Respect task-specific commit approval. When authorized, use small verified commits with English messages. Push or submit only on user instruction.

For competition work, inspect the diff in any sibling organizer checkout before reusing it. Verify current [participation rules](https://mmcultureqa-semeval27.github.io/participate/) and record the organizer checker/scorer revision. Apply the evaluation and submission decisions in [DECISIONS](docs/DECISIONS.md).

Update this entry point when session workflow, project routing or document ownership changes.

### Handoff for delegated research

The lead owns the repository handoff even when a worker can write only to an external run directory. Before dispatch, name the document owner and check [active plans](docs/plans/active/). Before reporting a milestone, check the actual diff and update [STATUS](docs/STATUS.md) with dated evidence, counts, unresolved gates and the next check. Record approved decisions or deviations in [DECISIONS](docs/DECISIONS.md) and link the affected [ROADMAP](docs/ROADMAP.md) stage. Keep provisional runs separate from accepted evidence. If repository writes are out of scope, report the pending documentation explicitly. Never copy private labels, questions or credentials into the handoff.

## Non-negotiable constraints

- Never fabricate data, citations, or results.
- Never modify raw datasets or overwrite historical
  experimental artifacts.
- Prevent reference-answer and evaluation-data leakage.
- Preserve approved research and annotation protocols.
- Obtain approval before paid API runs, expensive
  GPU experiments, or destructive operations.
- Never claim successful validation without evidence.

## Continuous improvement

When a recurring failure or workflow issue is found:

- Identify its root cause.
- Prefer automated checks over repeated instructions.
- Record reusable findings in the owning document.
- Propose changes to AGENTS.md when existing
  instructions are insufficient.
- Do not silently change project-wide rules.
