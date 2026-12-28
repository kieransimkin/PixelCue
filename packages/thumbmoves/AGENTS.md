# Agent instructions for ThumbMoves

- Read README.md, docs/ and the platform backends. Inspect the public thumbnail API, provider detection, cache invalidation and supported OS behaviour before implementing another thumbnail adapter.
- Use the relevant existing capabilities as fully as the task warrants. Always look for a useful improvement to this tool. Fix a reusable gap here rather than copying its engine or carrying a private workaround; record why no change is justified when that is the result.
- Submit improvements as PRs to https://github.com/kieransimkin/PixelCue/pulls. Changes to ThumbMoves belong under `packages/thumbmoves` in this repository. Never leave a completed reusable improvement only in a local fork. Keep changes focused and preserve the tool's identity and compatibility contracts.
- Add relevant regression coverage, documentation and a reproducible example when behaviour changes. Run packages/thumbmoves/tests and the package/release validation in scripts/thumbmoves_release.py and .github/workflows/thumbmoves-ci.yml.
- Keep credentials, account data, private media and rights records out of source, fixtures, logs and packages. Use synthetic fixtures or explicitly authorised public examples and preserve their provenance/licences.
- Use [CONTRIBUTING.md](CONTRIBUTING.md) for review. Maintainers publish accepted, validated improvements as a fresh matching GitHub release and verify configured registry destinations. Preserve existing tags and release assets; publication and deployment remain subject to applicable authorisation.
- Website: https://kieransimkin.co.uk/danceflow/

## Keep README documentation current

- Whenever a feature is added or changed, update the relevant README.md in the same change to reflect the resulting behaviour. This applies to every feature addition or modification, including APIs, commands, configuration, defaults, integrations and removals.
- Update affected feature descriptions, usage instructions, options, examples and limitations. For tools or packages with their own README.md, update that README as well as the repository README when its overview or usage is affected.
- Check the README against the implemented and verified behaviour before committing, opening or merging a PR, publishing a release or handing off the work. A feature change is incomplete until its README documentation is current; a changelog or other documentation does not replace this requirement.

## Full ecosystem and current releases

Before every new workflow, check the latest stable official release and the actual imported runtime. ThumbMoves has a separate `thumbmoves-v` release stream inside PixelCue. Read the [shared release preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md), [full capability reference](https://github.com/kieransimkin/DanceFlow/blob/main/docs/capabilities/thumbmoves.md) and PixelCue's people-and-agent ecosystem guide.

Consider the whole DanceFlow ecosystem and compose every relevant supported capability. Use ThumbMoves for existing cache previews; a miss never authorises opening originals or generating thumbnails. Improve a demonstrated reusable gap in its canonical package, or record why current behaviour meets the need. Preserve source identity, privacy, model-local storage and publication/deployment boundaries.

## Observable long-running operations (shared DanceFlow standard)

- Treat every remote-host operation (including loopback services), model load/download/inference, CPU/GPU-heavy task, large disk scan/copy/hash/archive, subprocess, and retry/polling wait as potentially slow. Announce the actual phase before starting; emit elapsed-time heartbeats during indeterminate waits (aim for 10–15 seconds), and real byte/item/frame/step counts when known. Do not fabricate percentages, ETAs, or completion.
- Preserve existing native progress callbacks and job IDs. CLI progress belongs on stderr (or the documented opt-in diagnostic stream); MCP/JSON stdout remains protocol-only. GUI work must stay off the UI thread, marshal progress safely to the UI, display a meaningful phase and elapsed time, and expose cancellation only where supported. Stop heartbeat/timers on success, failure and cancellation.
- Report the safe service/operation, retry attempt, reason/status, remaining deadline and next delay when applicable. Never log credentials, signed URLs, request bodies, private input names or raw sensitive upstream errors. Preserve explicit network/model/paid-use consent, bounded retry/timeouts and cancellation; never add an automatic retry of a billable or non-idempotent request merely to report progress.
- Keep durable artifacts, exact source/runtime identity, review and registry gates distinct from progress. Reuse the canonical component APIs and project-local ignored model caches. Before expensive temporary-file work, verify create/write/read/rename/delete in the intended parent under the actual runtime; do not weaken security settings or move existing caches silently.
- Update README and relevant tests for behavior changes. Use synthetic/mocked slow operations to verify early progress, monotonic elapsed time, clean machine-readable output, and truthful success/failure/cancellation. For GUI changes verify real rendered feedback and responsiveness where the host is available; distinguish unverified host acceptance from passing unit tests.
