---
trigger: always_on
description: Prevent pushing directly to the main branch
---

# Git Safety Rule: Never Push to `main`

- **NEVER** run `git push` to the `main` branch (including `git push origin main`, `git push` while on `main`, or force-pushing to `main`).
- Always push changes to a feature/personal branch (e.g., `asmi`) instead.
- If the user asks to push while on `main`, warn them and ask whether to switch to or push to a non-`main` branch instead.
