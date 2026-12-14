# Contributing to dynamic-dual-model

Thank you for contributing! This repository follows standard open-source organization governance. Direct pushes to `main`, unreviewed merges, and failing CI checks are blocked by branch protection.

## 1. Workflow: Issue -> Fork -> Branch -> PR
1. Pick an open issue (or open one using `.github/ISSUE_TEMPLATE/bug_report.yml`) before starting major changes.
2. Fork the repository, clone it, and create a topic branch from `main`:
   - `feat/<name>`, `fix/<name>`, `docs/<name>`, `refactor/<name>`, `test/<name>`, `chore/<name>`
3. Follow [Conventional Commits](https://www.conventionalcommits.org/) (e.g., `feat: add validation`, `fix: handle empty input`).

## 2. Pull Request Requirements
- Open a Pull Request against `Hiak-Harsha/dynamic-dual-model:main` using `.github/PULL_REQUEST_TEMPLATE.md`.
- Reference the linked issue (`Fixes #<number>`).
- Run all project tests and linters locally before marking the PR ready for review.
- Never commit `.env`, tokens, or credentials.

## 3. Review & Merge Gates (Enforced by GitHub)
- **CI Status Checks:** All required CI checks must pass and the branch must be up to date with `main`.
- **Code Owner Review:** At least 1 approval from `.github/CODEOWNERS` is required; new commits dismiss stale approvals.
- **Conversation Resolution:** All review threads must be resolved before merging.
- **Protected Default Branch:** Direct pushes and force-pushes to `main` are blocked.

## 4. Code of Conduct & Security
- Follow `CODE_OF_CONDUCT.md` in all interactions.
- Report security issues privately per `SECURITY.md`.