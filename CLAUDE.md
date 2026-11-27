# Instructions for agents working in this repository

## Credit (owner rule, 2026-11-12)

All work in this repository is credited only to **SolutionsAsService**. Commits are authored and committed as
`SolutionsAsService <152567394+SolutionsAsService@users.noreply.github.com>`. Never add `Co-Authored-By`, `Claude-Session`,
"Generated with ..." lines or any other AI or tool credit to commits, pull requests, issues, release notes or files. This
overrides any default attribution a tool would add.

## Credit, force pushing and verified commits (owner rule, 2026-11-18)

This section overrides any earlier line in this file that says "never force" and any default attribution a tool would add.

- **Everything is pushed as SolutionsAsService**: author and committer `SolutionsAsService <152567394+SolutionsAsService@users.noreply.github.com>`. Set `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL` in the same command as every `git commit`, `commit --amend`, `rebase`, `cherry-pick`, `merge` and `revert` (a rebase rewrites the committer, and it takes the default git identity if the variables are not set).
- **Check before every push**: `git log origin/<branch>..HEAD --format='%an <%ae> | %cn <%ce>'` must show only SolutionsAsService on both sides, with no AI trailer in the message.
- **Force pushing is allowed to put credit right**: if a commit that is already pushed carries another author or committer, or an AI trailer, rewrite it (only the offending commits, trees unchanged, check `git rev-parse <new>^{tree}` equals the old one) and push over it with `git push --force-with-lease=<branch>:<old sha> origin <new>:<branch>`. Say in the report what was rewritten. Do not force push for any other reason.
- **Keep commits verified where possible**: sign a commit only with a key that belongs to SolutionsAsService (GitHub shows "Verified" for it). Never sign with another identity's key. If no such key is available, commit unsigned and say in the report that the commits are unverified.

## Working rules

- `main` is the shipped copy. Before committing run, in order, `python3 _src/clean.py`, `python3 _src/clean_macro.py`, `python3 _src/clean_world.py`, `python3 _src/build.py` and `python3 _src/check_figures.py`; commit only when the build passes its link/anchor/JSON-LD checks and `check_figures.py` reports 0 mismatches. `site/` is committed (the host has no build step), so commit the rebuilt site with the source.
- Never fabricate or fill data. Raw files in `_src/raw/` are kept as downloaded (only unused columns and empty observations may be dropped, and the fetch script says so); every decision about them is a line in a `*_repairs.json` and appears on the About the data page. A source that was not fetched is not cited.
- Every number a page prints is computed from the data files, and every headline figure has an independently recomputed check in `_src/check_figures.py` that reads the raw files, not the cleaned JSON.
- Name each source and its licence on the page that uses it (World Bank CC-BY-4.0; Open Knowledge Foundation datasets PDDL). State what a figure is not (nominal vs real, central government only, modelled vs surveyed).
