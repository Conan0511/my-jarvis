---
name: code-reviewer
description: Review local source code for bugs, security risks, readability issues, and missing tests.
tags: [coding, review, quality]
---

# Code Reviewer Skill

Follow this workflow when reviewing code in a local project:

1. **Inspect scope first:** Use `list_directory` and `read_file` to understand the files involved before making judgments.
2. **Check correctness & edge cases:** Look for off-by-one errors, unhandled exceptions, race conditions, null/None handling, and incorrect types.
3. **Check security:** Flag path traversal, command injection, hardcoded secrets, SSRF, or unsafe deserialization.
4. **Check tests & maintainability:** Note missing unit tests, overly complex functions, or unclear naming.
5. **Output format:** Group findings by severity (**High**, **Medium**, **Low**) with exact file paths, concrete explanations, and concise fix suggestions.
