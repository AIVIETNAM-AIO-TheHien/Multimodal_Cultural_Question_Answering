# Execution plans

Use a plan when a change crosses module or research boundaries, consumes significant compute, modifies an evaluation protocol or must resume across sessions. For a small self-contained task, state the goal and acceptance check in the handoff.

Create a Markdown file in [active](plans/active/) named with the start date and a short descriptive slug. Link it from [STATUS](STATUS.md) while work is active. Keep enough detail for another contributor to run the next check without reconstructing the conversation.

| Field | What to record |
| --- | --- |
| Goal and scope | Observable outcome, branch and starting revision, owner, files or datasets affected, exclusions and required approvals. |
| Inputs and constraints | Link the controlling protocol and decision. For research, record revisions, split roles, prior exposure and frozen IDs or their manifest. For annotation, preserve blind A and separate B records. |
| Steps and exit checks | Pair each milestone with a command, observation or artifact that can demonstrate success. Name dependencies and any real-data smoke check before a full run. |
| Execution notes | Date material changes. Record commands actually run, results, skips, decisions and evidence paths. Identify the next unchecked step or blocker. |
| Closure | State the outcome against each exit check, remaining limitations, artifacts and next owner/action. Link any follow-up. |

Update the active file after a meaningful result, scope change, blocker or handoff. Leave interrupted work active with a resume point. After verification move the file to [completed](plans/completed/) and update its link in STATUS. If work ends early, label the archived outcome *abandoned* or *superseded* and explain why. Keep detailed run evidence in the relevant artifact and link it from the plan.

Update this guide when the plan format or lifecycle changes.
