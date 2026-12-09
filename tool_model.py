"""tool_model.py: seasonal stock levels for Seattle REconomy's tool libraries (MATH 381, Autumn 2026).

Input : a5_export.csv, the output of query A5 (columns: date, group_name, location, simultaneous_count).
Output: the numbers in the paper's tables, figure1_heatmap.png and figure_tradeoff.png.

Setup (once):   python3 -m pip install numpy pandas scipy matplotlib
Run:            python3 tool_model.py a5_export.csv
"""
import sys, math, heapq
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.stats import poisson

SPACE = {'Extension Cords': 1.0, 'Folding Chairs': 1.0, 'Garden Tools': 1.0}  # floor slots per copy: replace with REconomy's measurements
USABLE = {('Extension Cords', 'NE Seattle'): 50, ('Extension Cords', 'Shoreline'): 73,
          ('Folding Chairs', 'NE Seattle'): 27, ('Folding Chairs', 'Shoreline'): 36,
          ('Garden Tools', 'NE Seattle'): 33, ('Garden Tools', 'Shoreline'): 27}   # from query A4
WINDOW = ('2025-11-01', '2026-10-31')       # the most recent 12 full months
MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()


def load(path):
    """Read the A5 export and add the zero-demand days that the BigQuery view leaves out."""
    raw = pd.read_csv(path, parse_dates=['date'])
    raw['location'] = raw['location'].str.replace(' Tool Library', '')
    last = raw['date'].max()
    parts = []
    for (tool, loc), g in raw.groupby(['group_name', 'location']):
        days = pd.date_range(g['date'].min(), last, freq='D')
        s = g.set_index('date')['simultaneous_count'].reindex(days, fill_value=0)
        parts.append(pd.DataFrame({'date': days, 'tool': tool, 'loc': loc, 'r': s.values}))
    return pd.concat(parts, ignore_index=True)


def q_alpha(r, alpha):
    """Smallest whole number x with demand <= x on at least ceil(alpha * n) of the n days."""
    r = np.sort(np.asarray(r))
    if len(r) == 0:
        return 0
    return int(r[math.ceil(alpha * len(r) - 1e-9) - 1])


def full_ip(days_r, days_m, alpha, lam, cap):
    """The Section 4 integer program, solved exactly as written (one binary z_d per day)."""
    n_d = len(days_r); M = int(max(days_r)) + 1
    nv = 12 + 12 + n_d                      # x_1..x_12, y_1..y_12, z_d
    c = np.r_[np.ones(12), lam * np.ones(12), np.zeros(n_d)]
    rows, lo, hi = [], [], []
    for i, (r, m) in enumerate(zip(days_r, days_m)):          # r_d <= x_m + M(1 - z_d)
        a = np.zeros(nv); a[m] = 1; a[24 + i] = -M; rows.append(a); lo.append(r - M); hi.append(np.inf)
    for m in range(12):                                          # coverage in each month
        a = np.zeros(nv); idx = [24 + i for i, mm in enumerate(days_m) if mm == m]; a[idx] = 1
        rows.append(a); lo.append(math.ceil(alpha * len(idx) - 1e-9)); hi.append(np.inf)
        p = (m - 1) % 12                                         # y_m >= |x_m - x_{m-1}|, x_0 = x_12
        a = np.zeros(nv); a[12 + m] = 1; a[m] = -1; a[p] += 1; rows.append(a); lo.append(0); hi.append(np.inf)
        a = np.zeros(nv); a[12 + m] = 1; a[m] = 1; a[p] -= 1; rows.append(a); lo.append(0); hi.append(np.inf)
    integ = np.r_[np.ones(12), np.zeros(12), np.ones(n_d)]
    ub = np.r_[[cap] * 12, [np.inf] * 12, np.ones(n_d)]
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integ,
               bounds=Bounds(np.zeros(nv), ub))
    return res.fun, np.round(res.x[:12]).astype(int)


def schedule(q, lam, cap):
    """Same model after removing the z_d: x_m >= q_m (see Section 4). 24 variables."""
    c = np.r_[np.ones(12), lam * np.ones(12)]; rows = []
    for m in range(12):
        p = (m - 1) % 12
        a = np.zeros(24); a[12 + m] = 1; a[m] = -1; a[p] += 1; rows.append(a)
        a = np.zeros(24); a[12 + m] = 1; a[m] = 1; a[p] -= 1; rows.append(a)
    res = milp(c, constraints=LinearConstraint(np.array(rows), 0, np.inf),
               integrality=np.r_[np.ones(12), np.zeros(12)],
               bounds=Bounds(np.r_[q, np.zeros(12)], np.r_[[cap] * 12, [np.inf] * 12]))
    x = np.round(res.x[:12]).astype(int)
    moves = int(sum(abs(x[m] - x[(m - 1) % 12]) for m in range(12)))
    return x, int(x.sum()), moves


def erlang_b(x, rho):
    """Share of requests that find all x copies out, when copies out ~ Poisson(rho)."""
    b = 1.0
    for k in range(1, x + 1):
        b = rho * b / (k + rho * b)
    return b


def simulate_month(x, rho, rng, mean_loan=4.0, days=31, burn=60, lognormal=False):
    """One simulated month of requests; returns (requests that found no copy, all requests)."""
    T = burn + days
    times = np.sort(rng.uniform(0, T, rng.poisson(rho / mean_loan * T)))
    out, waits, n = [], 0, 0
    for t in times:
        while out and out[0] <= t:
            heapq.heappop(out)
        full = len(out) >= x
        if not full:
            length = (rng.lognormal(math.log(mean_loan) - 0.5, 1.0) if lognormal   # same mean
                      else rng.exponential(mean_loan))
            heapq.heappush(out, t + length)
        if t >= burn:
            n += 1; waits += full
    return waits, n


def backtest(df):
    """Table 8: plan from data before 2026, score on 2026 days (share of days with demand <= stock)."""
    print('Table 8: share of 2026 days covered (%)')
    for (tool, loc), g in df.groupby(['tool', 'loc']):
        s = g.set_index('date')['r']; cap = USABLE[(tool, loc)]
        past, test = s[:'2025-12-31'], s['2026-01-01':]
        def score(stock):
            return round(100 * np.mean([r <= stock[d.month - 1] for d, r in test.items()]))
        allp = [q_alpha(past[past.index.month == m], 0.8) for m in range(1, 13)]
        y25 = [q_alpha(s['2025'][s['2025'].index.month == m], 0.8) for m in range(1, 13)]
        g_year = s['2025'].mean() / s['2024'].mean()
        annual = [min(cap, math.ceil(v * g_year)) for v in y25]
        rolling = []
        for m in range(1, 13):
            start = pd.Timestamp(2026, m, 1)
            recent = s[start - pd.Timedelta(days=90):start - pd.Timedelta(days=1)].mean()
            before = s[start - pd.Timedelta(days=455):start - pd.Timedelta(days=366)].mean()
            rolling.append(min(cap, math.ceil(y25[m - 1] * (recent / before if before > 0 else 1))))
        peak = [past[past.index.month == m].max() for m in range(1, 13)]
        print(f'  {tool}, {loc}: all past {score(allp)}, 2025 only {score(y25)}, 2025 x annual growth {score(annual)} '
              f'(g = {g_year:.2f}), 2025 x rolling growth {score(rolling)}, peak-based {score(peak)}, keep all out {score([cap] * 12)}')


def heatmap(plans, path='figure1_heatmap.png'):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    keys = list(plans); need = np.array([plans[k][0.8] for k in keys])
    share = need / np.array([USABLE[k] for k in keys])[:, None]
    fig, ax = plt.subplots(figsize=(9, 3.6)); im = ax.imshow(share, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    for i in range(len(keys)):
        for j in range(12):
            ax.text(j, i, need[i, j], ha='center', va='center', fontsize=9, color='white' if share[i, j] > 0.6 else 'black')
    ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([f'{t}, {l} (owns {USABLE[(t, l)]})' for t, l in keys])
    fig.colorbar(im, ax=ax, fraction=0.025).set_label('share of usable copies needed')
    fig.tight_layout(); fig.savefig(path, dpi=200); print('saved', path)


def soft_model(r, months, lam, mu, cap):
    """Section 4.3: minimize copy-months + lam * copies moved + mu * copy-days short (no fixed target)."""
    nd = len(r); nv = 24 + nd
    c = np.r_[np.ones(12), lam * np.ones(12), mu * np.ones(nd)]; rows, lo = [], []
    for i in range(nd):                                       # s_d >= r_d - x_m
        a = np.zeros(nv); a[24 + i] = 1; a[months[i]] = 1; rows.append(a); lo.append(r[i])
    for m in range(12):
        p = (m - 1) % 12
        a = np.zeros(nv); a[12 + m] = 1; a[m] = -1; a[p] += 1; rows.append(a); lo.append(0)
        a = np.zeros(nv); a[12 + m] = 1; a[m] = 1; a[p] -= 1; rows.append(a); lo.append(0)
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, np.inf),
               integrality=np.r_[np.ones(12), np.zeros(12 + nd)],
               bounds=Bounds(np.zeros(nv), np.r_[[cap] * 12, [np.inf] * (12 + nd)]))
    x = np.round(res.x[:12]).astype(int)
    short = int(sum(max(0, ri - x[mi]) for ri, mi in zip(r, months)))
    return x, int(x.sum()), int(sum(abs(x[m] - x[(m - 1) % 12]) for m in range(12))), short


def shared_floor(win, loc, F):
    """Section 4.4: one library, all tool types share F floor slots each month; minimize copy-days short."""
    tools = sorted({t for t, l in USABLE if l == loc}); gs = [win[(win.tool == t) & (win['loc'] == loc)] for t in tools]
    nx = 12 * len(tools); nd = [len(g) for g in gs]; nv = nx + sum(nd)
    c = np.r_[1e-3 * np.ones(nx), np.ones(sum(nd))]; rows, lo, hi = [], [], []; off = nx
    for t, g in enumerate(gs):
        for i, (r, m) in enumerate(zip(g.r.values, g.m.values)):   # s_{T,d} >= r_{T,d} - x_{T,m}
            a = np.zeros(nv); a[off + i] = 1; a[12 * t + m] = 1; rows.append(a); lo.append(r); hi.append(np.inf)
        off += len(g)
    for m in range(12):                                             # sum_T space_T * x_{T,m} <= F
        a = np.zeros(nv)
        for t, tool in enumerate(tools):
            a[12 * t + m] = SPACE[tool]
        rows.append(a); lo.append(0); hi.append(F)
    ub = np.r_[[USABLE[(t, loc)] for t in tools for _ in range(12)], [np.inf] * sum(nd)]
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi),
               integrality=np.r_[np.ones(nx), np.zeros(sum(nd))], bounds=Bounds(np.zeros(nv), ub))
    x = np.round(res.x[:nx]).astype(int).reshape(len(tools), 12)
    for t, g in enumerate(gs):
        days = np.mean([r <= x[t][m] for r, m in zip(g.r, g.m)])
        short = sum(max(0, r - x[t][m]) for r, m in zip(g.r, g.m)) / g.r.sum()
        print(f'    {tools[t]}: {100 * days:.0f}% of days covered, {100 * short:.1f}% of copy-days short')


def tradeoff_figure(g, q, pts, path='figure_tradeoff.png'):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs, ys = zip(*pts[0]); ax.plot(xs, ys, 'o-', color='#9aa5b1', lw=2, label='balanced model, one point per value of mu')
    for a, mk in ((0.8, 's'), (0.9, '^'), (0.95, 'D')):
        x, cm, mv = schedule(q[a], 0, 50); short = 100 * sum(max(0, r - x[m]) for r, m in zip(g.r, g.m)) / g.r.sum()
        ax.plot(cm, short, mk, color='#1f5fa8', ms=9)
        ax.annotate(f'{int(100 * a)}% target', (cm, short), textcoords='offset points', xytext=(6, 10), fontsize=9, color='#1f5fa8')
    ax.set_xlabel('floor space used over the year (copy-months)'); ax.set_ylabel('copy-days short\n(% of demand)')
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    ax.set_title('Extension cords, NE Seattle: each target is a point on the floor-space vs. shortage curve', loc='left', fontsize=10)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=200); print('saved', path)


def main(path):
    df = load(path)
    win = df[(df.date >= WINDOW[0]) & (df.date <= WINDOW[1])].copy(); win['m'] = win.date.dt.month - 1
    plans = {}
    print('Table 4 and Figure 1: copies needed per month (alpha = 0.8, 0.9, 0.95)')
    for (tool, loc), g in win.groupby(['tool', 'loc']):
        q = {a: [q_alpha(g[g.m == m].r, a) for m in range(12)] for a in (0.8, 0.9, 0.95)}
        plans[(tool, loc)] = q
        print(f'  {tool}, {loc}: q80 = {q[0.8]}  averages = {[round(np.mean(q[a]), 1) for a in q]}')
    print('Table 5: switching cost, Extension Cords at NE Seattle')
    key = ('Extension Cords', 'NE Seattle'); g = win[(win.tool == key[0]) & (win['loc'] == key[1])]
    for lam in (0, 1, 3):
        x, cm, mv = schedule(plans[key][0.8], lam, USABLE[key])
        f, xf = full_ip(g.r.values, g.m.values, 0.8, lam, USABLE[key])
        print(f'  lambda={lam}: {x.tolist()} copy-months={cm} moves={mv} | full IP objective {f:.0f} vs {cm + lam * mv}')
    print('Table 10: two-level schedules (lambda = 3)')
    for k in plans:
        for a in (0.8, 0.95):
            x, cm, mv = schedule(plans[k][a], 3, USABLE[k]); print(f'  {k}, {int(100 * a)}%: {x.tolist()}')
    print('Table 7: Poisson check and expected waits under the 80% plan')
    for (tool, loc), g in win.groupby(['tool', 'loc']):
        q = plans[(tool, loc)][0.8]; num = den = 0; cov_p = 0
        for m in range(12):
            r = g[g.m == m].r.values; mu = r.mean()
            xp = int(poisson.ppf(0.8, mu)) if mu > 0 else 0; cov_p += (r <= xp).sum()
            num += erlang_b(q[m], mu) * mu; den += mu
        print(f'  {tool}, {loc}: Poisson plan covers {100 * cov_p / len(g):.0f}% of days; '
              f'requests that find no copy ~ {100 * num / den:.1f}%')
    rng = np.random.default_rng(381)
    oct_r = win[(win.tool == key[0]) & (win['loc'] == key[1]) & (win.m == 9)].r.mean()
    print(f'  Erlang B, NE Seattle cords, October, x=40: {erlang_b(40, oct_r):.3f}')
    for logn in (False, True):
        sims = np.array([simulate_month(40, oct_r, rng, lognormal=logn) for _ in range(2000)])
        p = sims[:, 0] / sims[:, 1]; se = p.std(ddof=1) / math.sqrt(len(p))
        print(f'  Monte Carlo ({"log-normal" if logn else "exponential"} loans): mean {p.mean():.3f}, 95% CI '
              f'[{p.mean() - 1.96 * se:.3f}, {p.mean() + 1.96 * se:.3f}], middle 95% of months '
              f'[{np.percentile(p, 2.5):.3f}, {np.percentile(p, 97.5):.3f}]')
    print('Table 6: service levels compared (lambda = 3)')
    for (tool, loc), g in win.groupby(['tool', 'loc']):
        for a in (0.8, 0.9, 0.95):
            x, cm, mv = schedule(plans[(tool, loc)][a], 3, USABLE[(tool, loc)])
            short = sum(max(0, r - x[m]) for r, m in zip(g.r, g.m))
            print(f'  {tool}, {loc}, {int(100 * a)}%: off-season {x.min()}, peak {x.max()}, stored {USABLE[(tool, loc)] - x.min()}, '
                  f'copy-months {cm}, moves {mv}, copy-days short {100 * short / g.r.sum():.1f}%')
    print('Section 6.4: floor slots needed for all three tools (lambda = 3 schedules)')
    for loc in ('NE Seattle', 'Shoreline'):
        for a in (0.8, 0.9, 0.95):
            need = sum(SPACE[t] * schedule(plans[(t, l)][a], 3, USABLE[(t, l)])[0] for t, l in plans if l == loc)
            print(f'  {loc}, {int(100 * a)}%: {need.max():.0f} slots in {MONTHS[int(need.argmax())]}')
    print('Section 6.4: shared floor space, NE Seattle')
    for F in (80, 70, 60, 50):
        print(f'  F = {F}'); shared_floor(win, 'NE Seattle', F)
    print('Figure 2: trade-off for NE Seattle cords (balanced model)')
    g = win[(win.tool == key[0]) & (win['loc'] == key[1])]; pts = {}
    for lam in (0, 3):
        pts[lam] = []
        for mu in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
            x, cm, mv, short = soft_model(g.r.values, g.m.values, lam, mu, USABLE[key])
            pts[lam].append((cm, 100 * short / g.r.sum())); print(f'  lambda={lam} mu={mu}: copy-months {cm}, moves {mv}, short {100 * short / g.r.sum():.2f}%')
    tradeoff_figure(g, plans[key], pts)
    backtest(df)
    heatmap(plans)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'a5_export.csv')
