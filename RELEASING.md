# Releasing

```bash
./release.sh X.Y.Z
```

The script refuses changed tracked files or an existing tag, runs the tests,
bumps `__version__` in `src/planetcropser/__init__.py`, updates the version in
the README install URL, commits, and tags `vX.Y.Z` locally. It does not push. It runs the tests with the interpreter
resolved by `scripts/dev-env --check`; if that reports no environment, run
`scripts/dev-env` first.

Then push and publish:

```bash
git push origin HEAD --follow-tags
```

Create a release on GitHub for the tag and describe the user-visible changes.
GitHub attaches the source archives automatically, so no build step is needed.
Optionally attach a wheel and sdist built with `python -m build`, but build only
from the tagged, clean tree.

Releases are done by a human. Agents must not run this script, tag, push, or
create a release.
