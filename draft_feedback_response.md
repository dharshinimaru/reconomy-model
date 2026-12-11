# Response to draft feedback

How the final paper addresses each comment on our first draft.

| Comment on the first draft | Where it is addressed |
| --- | --- |
| Page numbers missing | Page numbers added to every page |
| Use full names; label the abstract | Byline; Abstract heading |
| Is 80% the community partner's target? | Section 1 (our starting value, partner to choose); Sections 7 and 10 translate it into members waiting |
| “Rebuilt demand for one tool” unclear; discuss the doubling claim | Section 2 (raw-loan rebuild defined); “doubled every year” replaced by measured growth, Section 8 and Figure 4 |
| Introduce the partner, its mission and our contacts | Section 1 |
| Explain the nicknames NE Seattle and Shoreline | Section 1 |
| Use full or last names in a professional setting | White and Epstein throughout |
| Show what the view looks like | Table A1 below |
| How is the older data used? | Section 2, “Which years we use”; Section 8 |
| Inventory-accuracy question not mentioned before | Introduced in Section 1, answered in Sections 2 and 10 |
| Simplifying assumptions | New Section 3 (moved up from the end) |
| Easier variable names; set of days; dependence on tool | Section 4: pairs (T, L), the set Days, Days_m |
| Copy-months, “covered” and x_m not defined | Section 4, “Three definitions” and “Decision variables” |
| Raw LaTeX hard to read | Typeset formulation in Section 4 |
| Big-M and “automatically true” not explained | Section 4, explanation of constraint (1) |
| Write the move cost as λ times the sum of y_m | Section 4, objective |
| Explain “closed-form answer” | Section 4, shortcut paragraph |
| Cite solver documentation | Section 5, references 6–7 |
| Why 365 binary variables? | Section 5: one per day of the 12-month window |
| Why only three tools? | Section 1 |
| Why lp_solve if the model is in Python? What are x, z_i, and the 5? | Section 5: worked example in the model's own notation, M = 5 explained; lp_solve removed |
| Connect chairs to the cost of storage moves | Section 6 |
| Tense (“needs” to “needed”) | Sections 6 and 10 |
| Units of the switching cost | Section 4, definition of λ |
| 365 copy-months not divisible by 12 | Section 6: copy-months are the sum of the monthly stocks |
| Decimals in the coverage table; meaning of the last column; how cost is measured | Section 6 and Table 6 |
| Figure and table captions separated from their figures and tables | Captions placed with Figure 1 and Table 10 |
| Add a growth term to the model | Section 8: rolling growth term tested |
| What is the growth factor, and why is that column smaller? | Section 8 and Table 8 |
| What does the “keep all out” column say? | Section 8 |
| Explain NE Seattle's flat-then-jump demand | Section 8 |
| What is BigQuery? Where is the raw-loan solver described? | Section 2 |
| Unclear table headings in the recommendations | Table 10 and the sentence under it |
| Expand the recommendations and show evidence | Section 10 |
| Explain MyTurn terminology | Sections 2 and 11 |
| Cite literature for the newsvendor comparison | Section 11, references 10–11 |
| Output of query A1 | Query A1 in the repository; how we used it to choose tools, Section 1 |
| Include the code and explain how to set it up | README and Code and data section |
| No references | References section |
| Peer review by Team 9 | \[TO ADD: Team 9's comments and our changes\] |

**Comments in the typed feedback from Prof. Billey (S.B.) and the TA (Z.C.)**

| Comment | Where it is addressed |
| --- | --- |
| Did you confirm 80% with the partner? Are they so cramped that capacity must be reduced? (S.B.) | Section 1: the level is REconomy's choice; Section 6.4 gives the floor slots each level needs; Section 10 asks REconomy to confirm |
| Set up the paper to compute 80%, 90% and 95% for comparison (S.B.) | Goal statement; Table 6; Figure 2 |
| Introduce the partner first, then “REconomy must decide…”, then “The goal of this project is to identify the minimum number…” (S.B.) | Section 1 |
| Write the objective in one line and justify each constraint from the goal (S.B.) | Section 4.1 |
| Teach the partner the technique (S.B.) | Plain-language definitions and justifications in Section 4; worked example in Section 5 |
| Captions on the wrong page; smaller tables (S.B.) | Each caption sits directly with its table or figure; the old coverage table was replaced by Table 6 |
| Several references on inventory problems, cited inline (S.B., Z.C.) | Related work in Section 11; references 10–16, cited in Sections 4, 7 and 11 |
| The recommendation is just the 80th percentile; is an integer program needed? Other constraints such as floor space? (Z.C.) | Section 4.2 (when the program matters); Sections 4.4 and 6.4 (shared floor space) |
| Why 80%? A model that balances meeting demand against the cost of moving (Z.C.) | Section 4.3 (balanced model) and Figure 2 |
| Unreadable math (Z.C.) | Typeset formulation in Section 4 |
| Use the waitlist to count unmet demand | Section 9, `request_level_plans.md` |

## Table A1. Sample rows of the usage view (query A5)

Four rows of the daily usage view (query A5)

| date | group_name | location | simultaneous_count |
| --- | --- | --- | --- |
| 2026-10-01 | Extension Cords | NE Seattle Tool Library | 39 |
| 2026-10-02 | Extension Cords | NE Seattle Tool Library | 39 |
| 2026-10-03 | Extension Cords | NE Seattle Tool Library | 37 |
| 2026-10-04 | Extension Cords | NE Seattle Tool Library | 38 |
