# Release checklist

Steps for cutting an LLMForge release. Nothing here is automated yet;
work through it in order and check items off in the release PR.

## Before tagging

- [ ] All release PRs merged to `main`.
- [ ] `python -m compileall -q llmforge` passes.
- [ ] Lightweight suite passes: `python -m unittest discover -s tests`
- [ ] End-to-end smoke test with a small model:
      `python examples/quickstart.py`
- [ ] Version bumped in `llmforge/_version.py` (single source of truth;
      `pyproject.toml` reads it dynamically).
- [ ] `CHANGELOG.md` updated: move Unreleased notes under the new
      version with the release date.
- [ ] Snapshot main as a `{version}-llmforge` branch after merging, so
      the released code stays viewable and downloadable.

## PyPI name

The distribution name is **`zandrix-llmforge`**. The plain `llmforge`
name on PyPI belongs to an unrelated package, so
`pip install llmforge` does not install this project — never tell
users to run it. The import package and CLI stay `llmforge`; only the
distribution name in `pyproject.toml` (`[project] name`) differs.

Checked 2026-12-15: `zandrix-llmforge` returned 404 from
`https://pypi.org/simple/zandrix-llmforge/`, so no distribution exists
under that name yet. A name that looks free can still be reserved or
blocked by PyPI's similarity rules, so the first upload is the real
test. Registering the project with the first upload claims the name.

## Publishing to PyPI (first time)

This is a one-time account setup, then the same upload steps each
release. Only the project owner should do the account/token parts.

1. Create a PyPI account at https://pypi.org/account/register/ and
   turn on two-factor authentication (required for uploading).
2. Create an API token: PyPI → Account settings → API tokens → Add API
   token. For the very first upload the token has to be account-scoped
   (the project doesn't exist yet); after the project exists, replace
   it with a project-scoped token for `zandrix-llmforge` and delete the
   account-scoped one. Store the token in a password manager, never in
   the repo or chat.
3. Build the distributions from a clean checkout of the release commit:

   ```sh
   python -m pip install --upgrade build twine
   rm -rf dist
   python -m build          # creates dist/*.tar.gz and dist/*.whl
   twine check dist/*       # metadata + README rendering check
   ```

4. Optional but recommended: upload to TestPyPI first and install from
   there in a clean venv. TestPyPI needs its own account/token.

   ```sh
   twine upload --repository testpypi dist/*
   python -m venv /tmp/check && /tmp/check/bin/pip install \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ zandrix-llmforge
   /tmp/check/bin/llmforge doctor
   ```

   (The extra index is needed because dependencies like torch live on
   real PyPI, not TestPyPI.)
5. Upload to PyPI. Twine asks for credentials: username is literally
   `__token__`, password is the API token.

   ```sh
   twine upload dist/*
   ```

6. Verify like a new user, in a clean venv:

   ```sh
   python -m venv /tmp/verify
   /tmp/verify/bin/pip install zandrix-llmforge
   /tmp/verify/bin/llmforge --version
   /tmp/verify/bin/llmforge doctor
   /tmp/verify/bin/python examples/quickstart.py
   ```

   Note this installs torch and friends, so it downloads a lot. That
   is expected for a real user install.
7. Tag the release (`vX.Y.Z`), create the GitHub release with the
   changelog section as notes, and attach the wheel + sdist.
8. Update the README install section to drop the "not on PyPI yet"
   wording, in a small follow-up PR.

Longer term, Trusted Publishing (OIDC from GitHub Actions) is better
than API tokens. It needs a publish workflow, which is blocked on the
workflow-permission item below.

## Repository settings (one-time, manual)

These cannot be done from code; a repo admin does them in Settings:

- [ ] Grant the automation GitHub App permission to modify workflow
      files, then land the fixed CI workflows (the current ones are
      gated on `github.repository == 'llmforge/llmforge'` and never run
      on `ZandrixAI/llmforge`).
- [ ] Upload the social preview image (Settings → General → Social
      preview; 1280×640 PNG/JPG under 1 MB).
- [ ] Add repository topics: llm, pytorch, inference,
      text-generation, huggingface, quantization, transformer,
      local-llm.
- [ ] Set the repo description and homepage/docs URL.
- [ ] Enable Discussions if we want a Q&A channel before promoting.

## After release

- [ ] Announce only once install + quickstart are verified from PyPI.
      Drafts are in `docs/LAUNCH_DRAFTS.md`; get approval before
      posting any of them.
- [ ] Watch issues for first-run failures; `llmforge doctor --json`
      output is the first thing to ask for.
