# Seasonal Tool Inventory Planning for Seattle REconomy

Code, queries and AI transcripts for our MATH 381 (Autumn 2026) project with Seattle REconomy's tool libraries.
Dharshini Maru and Dharveen Suntheresen.

| File | What it is |
| --- | --- |
| `tool_model.py` | Daily service-level model (paper Sections 4-8): integer program, balanced and shared-floor models, Poisson check, simulation, backtest. Reproduces Tables 4-8 and 10 and Figures 1-2. |
| `inventory_optimizer.py` | Request-level model with waitlist data (paper Section 9). |
| `Inventory_optimizer_user_manual.pdf` | User manual for `inventory_optimizer.py`. |
| `queries.sql` | BigQuery queries A1-A9 used in the paper. |
| `request_level_plans.md` | Monthly stock plans from the request-level model at the 95% goal (paper Section 9). |
| `draft_feedback_response.md` | Each comment on our first draft and where the final paper addresses it, plus sample rows of the usage view. |
| `transcripts/` | Transcripts of our conversations with AI tools (see the AI use statement in the paper). |

## Run the daily model

1. Install Python 3.10+, then `python3 -m pip install numpy pandas scipy matplotlib`.
2. In BigQuery Studio, run query A5 from `queries.sql` and save the result as `a5_export.csv` next to `tool_model.py`.
3. Run `python3 tool_model.py a5_export.csv`. It prints the tables and saves the figures (about 6 seconds).

## Run the request-level model

Export queries A8 (loans) and A9 (waitlist) as `loans.csv` and `waitlist.csv`, then for example:

```
python inventory_optimizer.py --loans loans.csv --waitlist waitlist.csv --target "pressure washer" \
  --loans-match-by name_contains --waitlist-match-by category_contains --exclude "surface cleaner" --location STL
```

See the user manual for all options.
