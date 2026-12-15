---
name: daily-planner
description: Turn messy notes, goals, and remembered preferences into a focused, prioritized daily action plan.
tags: [productivity, planning, personal]
---

# Daily Planner Skill

Use this workflow when helping the user plan their day or week:

1. **Gather context:** Call `recall_memories` to check user routines/preferences, and `search_knowledge_base` if they have indexed notes or project TODOs.
2. **Limit work-in-progress:** Identify at most **3 Top Priorities** that move the needle most today.
3. **Time-block realistically:** Group related tasks (deep work, admin/comms, breaks) into concrete blocks with buffer time.
4. **Output format:**
   - **Top 3 Priorities**
   - **Suggested Schedule**
   - **Quick Wins (< 15 min)**
   - **Defer / Drop List**
