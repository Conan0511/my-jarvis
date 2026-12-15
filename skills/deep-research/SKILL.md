---
name: deep-research
description: Perform multi-step research across indexed local documents and the web, returning a structured synthesis with citations.
tags: [research, rag, citations]
---

# Deep Research Skill

Use this workflow when the user asks for an in-depth explanation, comparison, or literature synthesis:

1. **Check local knowledge first:** Call `search_knowledge_base` to find any relevant personal notes or project documents already indexed locally.
2. **Expand to the web when needed:** Use `search_web` with 2-3 targeted queries, then call `fetch_webpage` on the most authoritative sources to verify details.
3. **Cross-check & synthesize:** Reconcile discrepancies between sources and avoid repeating unverified snippets.
4. **Output format:**
   - **Executive Summary** (3-4 bullet takeaways)
   - **Key Findings** (organized by theme, with inline citations to local file paths or URLs)
   - **Open Questions / Next Steps**
