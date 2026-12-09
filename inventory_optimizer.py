#Run this file to initialize functions, then use the below block to use the functions
import argparse
import contextlib
import io
import math
import re

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.stats import poisson

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
#Library timezone
TIMEZONE = 'America/Los_Angeles'
#The loans file spells out location names but the waitlist file uses short codes, so both get turned into the short code before being compared
LOCATION_CODES = {'ne seattle tool library': 'NESTL',
                  'shoreline tool library': 'STL'}
#Finds the item IDs which are standalone numbers 4-6 digits long and aren't subsets of longer runs of digits. (7+ digit numbers are skipped)
ID_PATTERN = r'(?<!\d)\d{4,6}(?!\d)'
#Flags holds containing test or testing to ignore them
TEST_PATTERN = r'\btest(?:ing)?\b'
HOLD_COLUMNS = ['hold_id', 'member_id', 'category', 'tool', 'item_name',
                'location', 'status', 'held_item_id', 'created_at', 'updated_at']
HOLD_FIELDS = ['hold_id', 'member_id', 'held_item_id', 'created_at',
                   'updated_at', 'completed', 'fulfilled']
#Different labels for different types of customer outcomes
SOURCE_BY_RANK = {0: 'checkout', 1: 'checkout_from_hold', 2: 'unmet_hold',
                  3: 'inferred_from_hold'}


#Converts from UTC to local time
def to_local_time(series, tz=None):
  try:
    out = pd.to_datetime(series, utc=True, format='ISO8601')
  except (TypeError, ValueError):
    out = pd.to_datetime(series, utc=True)
  return out.dt.tz_convert(tz).dt.tz_localize(None) if tz else out.dt.tz_convert(None)


#Normalizes text for matching
def clean_text(series):
  return series.fillna('').astype(str).str.strip().str.lower()


#Turns a single name or a list of names into a list
def as_list(values):
  if values is None:
    return []
  if isinstance(values, str):
    return [values]
  return list(values)


#Checks every row of a column against one text or a list of texts, ignoring capitals. With contains=True the text only has to appear somewhere in the row, otherwise the whole row has to equal it. Matching any one of the texts counts.
def matches(series, targets, contains):
  text = clean_text(series)
  keys = [str(t).strip().lower() for t in as_list(targets)]
  if contains:
    hit = pd.Series(False, index=series.index)
    for key in keys:
      hit = hit | text.str.contains(key, regex=False)
    return hit
  return text.isin(keys)


#Writes a target (or a list of targets) as one piece of text for printing
def target_label(target):
  return ' / '.join(as_list(target))


#Turns location names into the short codes the waitlist uses (names that aren't in LOCATION_CODES are just uppercased if the user decides to simply type the code)
def location_code(series):
  text = series.fillna('').astype(str).str.strip()
  return text.str.lower().map(LOCATION_CODES).fillna(text.str.upper())


#Reads the CSV and filters by name or category and location if specified
#Can also search for a list of names and names containing a string but optionally excluding other strings
def load_loans(path, target, loans_match_by, location=None, exclude=()):
  loans = pd.read_csv(path, dtype={'item_id': str, 'membership_id': str})
  loans['checked_out'] = to_local_time(loans['checked_out'])
  loans['checked_in'] = to_local_time(loans['checked_in'])
  #The latest time anything happens anywhere in the file, used to tell recent open loans from old ones
  data_end = pd.concat([loans['checked_out'], loans['checked_in']]).max()
  #The earliest checkout anywhere in the file, used to tell if the first month of data is only partly recorded
  data_start = loans['checked_out'].min()
  contains = loans_match_by.endswith('_contains')
  if loans_match_by.startswith('name'):
    loans = loans[matches(loans['item_name'], target, contains)]
  else:
    #The loans export names the column 'categories', so that name is accepted too
    if 'category' not in loans.columns and 'categories' in loans.columns:
      loans = loans.rename(columns={'categories': 'category'})
    if 'category' not in loans.columns:
      raise ValueError("the loans file has no 'category' column, which loans_match_by='category' needs")
    loans = loans[matches(loans['category'], target, contains)]
  if exclude:
    loans = loans[~matches(loans['item_name'], exclude, True)]
  if location is not None:
    if 'location' not in loans.columns:
      raise ValueError("the loans file has no 'location' column, which location needs")
    loans = loans[location_code(loans['location']) == location_code(pd.Series([location])).iloc[0]]
  #Recent loans with no check in are asummed to still be out and ones longer than open_loan_days are given a typical loan length calculated by data
  loans = loans.dropna(subset=['checked_out']).copy()
  loans['still_out'] = loans['checked_in'].isna()
  loans['checked_in'] = loans['checked_in'].where(
      #Checks for accidental negative loan times and replaces the check in time with the check out time for negative loans for time frames of 0 rather than negative
      loans['checked_in'].isna() | (loans['checked_in'] >= loans['checked_out']), loans['checked_out']
  )
  loans = loans.reset_index(drop=True)
  loans.attrs['data_end'] = data_end
  loans.attrs['data_start'] = data_start
  return loans


#Treats check in that were immediatley checked back out by the same member as continuous loans
def merge_renewals(loans, gap_minutes):
  keep = ['membership_id', 'item_id', 'checked_out', 'checked_in', 'still_out']
  if loans.empty:
    return loans[keep].copy()
  loans = loans.sort_values(['membership_id', 'item_id', 'checked_out'])
  loans = loans.reset_index(drop=True)
  prev_in = loans.groupby(['membership_id', 'item_id'])['checked_in'].shift()
  gap = (loans['checked_out'] - prev_in).abs()
  continues = gap <= pd.Timedelta(minutes=gap_minutes)
  chain = (~continues).cumsum()
  merged = loans.groupby(chain).agg(
      membership_id=('membership_id', 'first'),
      item_id=('item_id', 'first'),
      checked_out=('checked_out', 'min'),
      checked_in=('checked_in', 'max'),
      still_out=('still_out', 'last'),
  )
  merged.loc[merged['still_out'], 'checked_in'] = pd.NaT
  return merged.reset_index(drop=True)


#Reads the CSV and guarantees every expected column exists to avoid errors and converts time to local time
#Creates a 'text' column which gets data from tool and if not there checks 'item_name'
def load_holds(path, tz=TIMEZONE):
  if path is None:
    holds = pd.DataFrame(columns=HOLD_COLUMNS)
  else:
    holds = pd.read_csv(path, dtype=str)
  for col in HOLD_COLUMNS:
    if col not in holds.columns:
      holds[col] = np.nan
  holds['created_at'] = to_local_time(holds['created_at'], tz)
  holds['updated_at'] = to_local_time(holds['updated_at'], tz)
  holds['text'] = holds['tool'].where(holds['tool'].notna(), holds['item_name'])
  #Fills missing hold_id with row index
  ids = pd.Series(holds.index.astype(str), index=holds.index)
  holds['hold_id'] = holds['hold_id'].fillna(ids)
  return holds.reset_index(drop=True)


#Returns the first month with at least min_monthly_holds as before that the waitlist dataset probably wasn't truly being filled in and we can't assume lack of demand
def waitlist_window_start(holds, min_monthly_holds):
  created = holds['created_at'].dropna()
  if created.empty:
    return pd.NaT
  counts = created.dt.to_period('M').value_counts().sort_index()
  busy = counts[counts >= min_monthly_holds]
  if busy.empty:
    return pd.NaT
  return busy.index[0].to_timestamp()


#Decides whether a hold is supposed to be counted (i.e matching category or name)
def hold_belongs(holds, target, match_by, known_ids):
  contains = match_by.endswith('_contains')
  if match_by.startswith('category'):
    return matches(holds['category'], target, contains)
  tool = clean_text(holds['text'])
  stripped = tool.str.replace(r'\s*[#(]\s*\d+\s*\)?\s*$', '', regex=True)
  keys = [str(t).strip().lower() for t in as_list(target)]
  by_name = matches(holds['text'], target, True) if contains else stripped.str.strip().isin(keys)
  by_held = holds['held_item_id'].isin(known_ids)
  by_tool = pd.Series(
      [any(i in known_ids for i in re.findall(ID_PATTERN, str(t)))
       for t in holds['text'].fillna('')],
      index=holds.index,
      dtype=bool,
  )
  return by_name | by_held | by_tool


#Flags completed and fulfilled holds
#Drops holds cancelled in under min_wait_hours as those are most likely someone changing their mind which doesn't constitute real demand
def prepare_holds(holds, min_wait_hours):
  holds = holds.dropna(subset=['created_at']).copy()
  if holds.empty:
    return pd.DataFrame(columns=HOLD_FIELDS), 0
  holds['updated_at'] = holds['updated_at'].where(
      holds['updated_at'] >= holds['created_at'], holds['created_at']
  )
  status = clean_text(holds['status'])
  holds['completed'] = status.eq('completed')
  holds['fulfilled'] = holds['completed'] | status.eq('holding')
  wait = holds['updated_at'] - holds['created_at']
  short_cancel = status.eq('cancelled') & (
      wait < pd.Timedelta(hours=min_wait_hours)
  )
  kept = holds[~short_cancel].reset_index(drop=True)
  return kept[HOLD_FIELDS], int(short_cancel.sum())


#Links holds to loans to avoid double counting between our 2 data sets and to count demand from when someone first asked
def link_holds(loans, holds, tolerance_days):
  loans = loans.sort_values('checked_out').reset_index(drop=True)
  loans['row'] = np.arange(len(loans))
  links = {}
  used = set()
  steps = [
      (holds[holds['held_item_id'].notna() & holds['fulfilled']],
       'item_id', 'held_item_id'),
      (holds[holds['held_item_id'].isna() & holds['completed']
             & holds['member_id'].notna()],
       'membership_id', 'member_id'),
  ]
  #Loans are matched to holds based on item ID and if there's not item ID then member
  for cands, left_key, right_key in steps:
    rest = loans[~loans['row'].isin(list(links))]
    cands = cands[~cands['hold_id'].isin(used)]
    cands = cands.dropna(subset=['created_at']).sort_values('created_at')
    rest = rest.dropna(subset=[left_key])
    if rest.empty or cands.empty:
      continue
    left = rest[['row', 'checked_out', left_key]]
    right = cands[['hold_id', 'created_at', right_key]].rename(
        columns={'created_at': 'hold_created_at'}
    )
    #Finds the most recent matching hold at most tolerance_days ago
    out = pd.merge_asof(
        left,
        right,
        left_on='checked_out',
        right_on='hold_created_at',
        left_by=left_key,
        right_by=right_key,
        tolerance=pd.Timedelta(days=tolerance_days),
        direction='backward',
    )
    #drop_duplicates makes sure one hold isn't linked to two loans
    out = out[out['hold_id'].notna()].drop_duplicates('hold_id', keep='first')
    for r, h, t in zip(out['row'], out['hold_id'], out['hold_created_at']):
      links[int(r)] = (h, t)
      used.add(h)
  loans['hold_id'] = loans['row'].map(
      lambda r: links[r][0] if r in links else None
  )
  loans['hold_created_at'] = pd.to_datetime(
      loans['row'].map(lambda r: links[r][1] if r in links else pd.NaT)
  )
  return loans, used


#Takes the max of how many were out at once by adding one every loan start and subtracting one every loan end and saving the max value that number gets
def max_overlap(starts, ends):
  if len(starts) == 0:
    return 0
  times = np.concatenate([starts, ends])
  sign = np.concatenate([np.ones(len(starts)), -np.ones(len(ends))])
  #lexsort sorts by time and if an end and start are at the same time (renewal) it won't count the tool as being back for that moment
  order = np.lexsort((sign, times))
  return int(np.cumsum(sign[order]).max())


#Loads and cleans loan data, linking holds to loans, inferring missing loans, and working out the units needed to fulfill each request
#Outputs a DataFrame with start, qty, source, d (units), month, and last unit return time
def build_requests(
    loans_csv,
    waitlist_csv,
    target,
    loans_match_by='name',
    waitlist_match_by='name',
    match_window_days=14,
    min_wait_hours=48.0,
    min_monthly_holds=10,
    renewal_gap_minutes=5,
    restrict_to_waitlist_window=True,
    infer_missing_loans=True,
    fallback_duration_days=3.0,
    min_loans_for_duration=10,
    fleet_size=None,
    waitlist_timezone=TIMEZONE,
    location=None,
    exclude=(),
    open_loan_days=60,
    ignore_before=None,
    verbose=True,
):
  for mode in (loans_match_by, waitlist_match_by):
    if mode not in ('name', 'name_contains', 'category', 'category_contains'):
      raise ValueError("loans_match_by and waitlist_match_by must be 'name', 'name_contains', 'category' or 'category_contains'")

  loans = load_loans(loans_csv, target, loans_match_by, location, exclude)
  data_end = loans.attrs.get('data_end')
  data_start = loans.attrs.get('data_start')
  known_ids = set(loans['item_id'].dropna())
  loans = merge_renewals(loans, renewal_gap_minutes)

  holds = load_holds(waitlist_csv, waitlist_timezone)
  #If a location is given only that location's holds are used, which also means the waitlist start date is worked out for that location alone
  if location is not None and waitlist_csv is not None:
    if holds['location'].isna().all():
      raise ValueError("the waitlist file has no 'location' column, which location needs")
    holds = holds[location_code(holds['location']) == location_code(pd.Series([location])).iloc[0]]
  window_start = waitlist_window_start(holds, min_monthly_holds)

  is_test = holds['text'].fillna('').str.contains(
      TEST_PATTERN, case=False, regex=True
  )
  removed = clean_text(holds['status']).eq('category removed')
  belongs = hold_belongs(holds, target, waitlist_match_by, known_ids)
  excluded = matches(holds['text'], exclude, True) if exclude else pd.Series(False, index=holds.index)
  mine = holds[belongs & ~is_test & ~removed & ~excluded].copy()
  kept, dropped_short = prepare_holds(mine, min_wait_hours)

  loans, used = link_holds(loans, kept, match_window_days)
  loans['duration'] = loans['checked_in'] - loans['checked_out']
  returned = loans.loc[~loans['still_out'], 'duration']
  #If there are enough loans to estimate a median duration then calculates it for inferred loan, if not uses fallback_duration_days, also used for unmet holds to guess how long they'd be out had the user got them on time
  #Only loans checked back in are used for the median
  if len(returned) >= min_loans_for_duration:
    est_duration = returned.median()
  else:
    est_duration = pd.Timedelta(days=fallback_duration_days)
  #Loans with no check-in: ones from the last open_loan_days before the end of the data are treated as still out, older ones are probably returns nobody recorded so they are given the typical loan length instead
  stale = loans['still_out'] & (loans['checked_out'] < data_end - pd.Timedelta(days=open_loan_days))
  loans.loc[stale, 'checked_in'] = loans.loc[stale, 'checked_out'] + est_duration
  loans.loc[loans['still_out'] & ~stale, 'checked_in'] = data_end
  loans['duration'] = loans['checked_in'] - loans['checked_out']

  #Inferred loans are completed waitlist entries that don't have matching loan data
  not_linked = ~kept['hold_id'].isin(used)
  inferred = kept[kept['completed'] & not_linked]
  if not infer_missing_loans:
    inferred = inferred.iloc[0:0]
  #A hold that hasn't been completed and isn't linked to a loan is unmet
  unmet = kept[~kept['completed'] & not_linked]

  #Fleet size is the amount assumed to be out when someone had to go on the waitlist (if the entire fleet is out one must go on the waitlist)
  if isinstance(fleet_size, str):
    if fleet_size != 'auto':
      raise ValueError("fleet_size must be an int, None, or 'auto'")
    pickups = kept[kept['completed'] & not_linked]['updated_at']
    seen_starts = np.concatenate([
        loans['checked_out'].astype('datetime64[ns]').to_numpy(),
        pickups.astype('datetime64[ns]').to_numpy(),
    ])
    seen_ends = np.concatenate([
        loans['checked_in'].astype('datetime64[ns]').to_numpy(),
        (pickups + est_duration).astype('datetime64[ns]').to_numpy(),
    ])
    fleet_size = max(max_overlap(seen_starts, seen_ends), 1)

  #A loan row corresponds to one item (i.e someone checking out 5 chairs gets 5 rows)
  #If a loan is from a hold, its start is when the hold was created
  order_id = loans.groupby(
      ['membership_id', 'checked_out'], dropna=False
  ).ngroup()
  row_start = loans['hold_created_at'].fillna(loans['checked_out'])
  start = row_start.groupby(order_id).transform('min')
  loan_rows = pd.DataFrame({
      'order_id': order_id.to_numpy(),
      'start': start.astype('datetime64[ns]').to_numpy(),
      'end': (start + loans['duration']).astype('datetime64[ns]').to_numpy(),
      'rank': np.where(loans['hold_id'].notna(), 1, 0),
  })
  offset = int(order_id.max()) + 1 if len(loans) else 0

  #Unmet and inferred holds get rows too, offset keeps their IDs from colliding with other loans
  def hold_rows(frame, rank, first_id):
    created = frame['created_at']
    return pd.DataFrame({
        'order_id': first_id + np.arange(len(frame)),
        'start': created.astype('datetime64[ns]').to_numpy(),
        'end': (created + est_duration).astype('datetime64[ns]').to_numpy(),
        'rank': rank,
    })

  rows = pd.concat(
      [loan_rows,
       hold_rows(unmet, 2, offset),
       hold_rows(inferred, 3, offset + len(unmet))],
      ignore_index=True,
  )
  if verbose:
    label = target_label(target) if location is None else f'{target_label(target)} @ {location}'
    print(
        f'[{label}]\n'
        f'  holds in scope: {len(mine)}, kept: {len(kept)}'
        f' (short cancels dropped: {dropped_short}), completed: '
        f"{int(kept['completed'].sum())}\n  linked to loans: {len(used)}, "
        f'inferred loans: {len(inferred)}, unmet: {len(unmet)}\n  '
        f'est. loan duration: {est_duration / pd.Timedelta(days=1):.1f} d, '
        f"open loans: {int(stale.sum())} given a typical length, {int((loans['still_out'] & ~stale).sum())} still out\n  "
        f'fleet size: {fleet_size}'
    )
  if rows.empty:
    return pd.DataFrame(columns=['start', 'qty', 'source', 'd', 'month', 'end'])

  #For order starting at time s, the minimum inventory needed for the order to be served is calculated as (number of units that started at or before s)-(number of units that ended before s)
  starts = np.sort(rows['start'].to_numpy())
  ends = np.sort(rows['end'].to_numpy())
  orders = rows.groupby('order_id').agg(
      start=('start', 'first'), end=('end', 'max'), qty=('start', 'size'),
      rank=('rank', 'max')
  ).reset_index(drop=True)
  orders['source'] = orders['rank'].map(SOURCE_BY_RANK)
  s = orders['start'].to_numpy()
  orders['d'] = (
      #Makes lookups O(log n) instead of comparing every row
      np.searchsorted(starts, s, side='right')
      - np.searchsorted(ends, s, side='left')
  )

  #Sets a floor for the demand for orders that were on hold (the demand is at least all of their units and the people queued infront of them)
  if fleet_size is not None and len(kept):
    ep_starts = np.sort(kept['created_at'].astype('datetime64[ns]').to_numpy())
    ep_ends = np.sort(kept['updated_at'].astype('datetime64[ns]').to_numpy())
    waiting = np.maximum(
        np.searchsorted(ep_starts, s, side='right')
        - np.searchsorted(ep_ends, s, side='right'),
        1,
    )
    floor = fleet_size + waiting + orders['qty'].to_numpy() - 1
    from_hold = (orders['rank'] >= 1).to_numpy()
    orders['d'] = np.where(from_hold, np.maximum(orders['d'], floor), orders['d'])

  #Drops items from before the waitlist dataset was being utilized so as not to have undersaturated months
  if restrict_to_waitlist_window and pd.notna(window_start) and len(mine):
    orders = orders[orders['start'] >= window_start]
  #Drops requests that start before ignore_before (a date like '2025-01-01'). It happens after the units needed are worked out so loans from before the date still count as being out at the start of the period
  if ignore_before is not None:
    cutoff = pd.Timestamp(ignore_before)
    dropped_early = int((orders['start'] < cutoff).sum())
    orders = orders[orders['start'] >= cutoff]
    if verbose:
      print(f'ignore_before {cutoff.date()}: dropped {dropped_early} requests that start earlier')
  orders = orders.reset_index(drop=True)
  orders['month'] = orders['start'].dt.month
  #The first and last moment of the period the requests come from are passed along, so the Monte Carlo counts quiet months at either end as months with 0 requests rather than skipping them
  first = [data_start]
  if restrict_to_waitlist_window and pd.notna(window_start) and len(mine):
    first.append(window_start)
  if ignore_before is not None:
    first.append(pd.Timestamp(ignore_before))
  out = orders[['start', 'qty', 'source', 'd', 'month', 'end']]
  out.attrs['data_start'] = pd.Series(first).dropna().max()
  out.attrs['data_end'] = data_end
  return out


#Builds and solves the stock model then prints the monthly reccomendations
#With weight_by_qty=True the tolerance counts units instead of checkouts (a 15 chair order counts 15 times). Each checkout is still covered all or nothing, so the model can't count 14 of 15 chairs as a partly served order
#max_stock is the most units the library can stock (for example the fleet it owns). The plan never goes above it, and if the tolerance can't be met within it the model covers as much as it can and says so
def optimize_monthly_inventory(requests, target, tau, trip_penalty=1.0, weight_by_qty=False, max_stock=None):
  if requests is None or len(requests) == 0:
    print(f"No requests found for '{target}'.")
    return None

  #Number of checkouts being modeled
  N = len(requests)
  #d[i] is how many units a request needs at its start
  d = requests['d'].to_numpy(dtype=float)
  #m[i] is the start month of a request from 0-11
  m = requests['month'].to_numpy(dtype=int) - 1
  #w[i] is how much request i counts towards the tolerance, 1 each or its number of units with weight_by_qty
  w = requests['qty'].to_numpy(dtype=float) if weight_by_qty else np.ones(N)
  #The most stock we'd need based on request data
  D = int(d.max())

  #Calculates the minimum number of units to meet the tolerance, if weight by quanitity is off it calculates the minimum number of checkouts
  #stops floating point noise from demanding an extra checkout
  need = math.ceil(tau * w.sum() - 1e-9)
  #Requests needing more units at once than max_stock can never be covered, so if too many of them exist the tolerance is lowered to the most that can be covered
  cap = D if max_stock is None else max(min(D, int(max_stock)), 0)
  reachable = int(w[d <= cap].sum())
  capped = need > reachable
  if capped:
    need = reachable
  #S is the number of stock levels a month can have (0 to cap)
  S = cap + 1
  #cov[k, s] is how much month k's requests count towards the tolerance if month k is stocked with s units. Every request in that month with d <= s is covered (covering a request that fits never costs anything), so choosing a stock level per month also decides which requests are covered
  cov = np.zeros((12, S))
  for k in range(12):
    in_month = m == k
    if not in_month.any():
      continue
    order = np.argsort(d[in_month])
    dk, wk = d[in_month][order], w[in_month][order]
    running = np.concatenate([[0.0], np.cumsum(wk)])
    cov[k] = running[np.searchsorted(dk, np.arange(S), side='right')]

  #Setting up 3 slices of an array:
  #Z (from 0 - 12*S-1) where Z[k*S + s] is 1 if month k is stocked with s units, K is the max amount of units available and every month's variables should add up to 1 
  #I (from 12*S - 12*S+11) which is the monthly stock
  #Y (from 12*S+12 - 12*S+23) which is a binary variable indicating if the stock will change from this month to the next
  #iZ, iI, and iY are where each block starts
  iZ, iI, iY = 0, 12 * S, 12 * S + 12
  n = 12 * S + 24

  #Solver minimizes for c * z which is sum of I[k] + trip_penalty * sum of Y[k]
  c = np.zeros(n)
  c[iI:iI + 12] = 1.0
  c[iY:iY + 12] = trip_penalty

  #Setting up the constraint matrix, lb<=A*x<=ub
  #A row index is stored in row, a column index in cols, and the value in vals
  #Rows are rules, of which there are 49: 1 for coverage, 12 for monthly stock levels, and 24 for trip rules
  #Columns are variables Z, I, Y
  #Every rule has a lower and upper bound which goes in lb and ub
  R = 49
  rows, cols, vals = [], [], []
  lb, ub = np.empty(R), np.empty(R)

  #Row 0 adds up cov[k, s] to get the stock level chosen each month to check if the covered units (if weighted by quantity) or checkouts (if unweighted) reach the tolerance
  for k in range(12):
    for lvl in range(S):
      if cov[k, lvl] > 0:
        rows.append(0)
        cols.append(iZ + k * S + lvl)
        vals.append(float(cov[k, lvl]))
  lb[0], ub[0] = need, np.inf

  #Each month picks a stock level as I[k]
  for k in range(12):
    ra, rb = 1 + k, 13 + k
    levels = iZ + k * S + np.arange(S)
    rows += [ra] * S
    cols += levels.tolist()
    vals += [1.0] * S
    lb[ra], ub[ra] = 1.0, 1.0
    rows += [rb] * (S + 1)
    cols += [iI + k] + levels.tolist()
    vals += [1.0] + [-float(lvl) for lvl in range(S)]
    lb[rb], ub[rb] = 0.0, 0.0

  #Sets Y[k]=1 if the months have differing values. Checks if the value increases or decreases, if it doesn't y=0 works, but the rules will fail if it changes unless y=1
  #If the values differ by more than cap+1 (never needs to) then Y[k]=1 doesn't work
  for k in range(12):
    #Modulo so Dec wraps around to Jan
    k2 = (k + 1) % 12
    ra, rb = 25 + k, 37 + k
    rows += [ra, ra, ra]
    cols += [iI + k2, iI + k, iY + k]
    vals += [1.0, -1.0, -(cap + 1.0)]
    rows += [rb, rb, rb]
    cols += [iI + k, iI + k2, iY + k]
    vals += [1.0, -1.0, -(cap + 1.0)]
    lb[ra], ub[ra] = -np.inf, 0.0
    lb[rb], ub[rb] = -np.inf, 0.0

  #Puts the arrays together into a matrix for the solver, almost every entry is 0 as each rule (row) usually utilizes 2 or 3 variables (columns)
  #A sparse matrix keeps the memory small as request number grows
  A = coo_matrix((vals, (rows, cols)), shape=(R, n)).tocsr()
  #Unknowns are at least 0 and whole numbers
  #z and y binary values are capped at 1
  #Stock values capped at D (or max_stock if set and lower than D) since that is the peak demand
  var_ub = np.ones(n)
  var_ub[iI:iI + 12] = cap

  #Put the matrix into the solver
  #milp finds the cheapest z that follows every rule
  res = milp(
      c,
      constraints=LinearConstraint(A, lb, ub),
      #Makes every variable an integer
      integrality=np.ones(n),
      bounds=Bounds(np.zeros(n), var_ub),
  )
  if not res.success or res.x is None:
    print(f'Solver failed: {res.message}')
    return None

  #Suggested inventory is the first 12 values of the output
  #np.rint cleans up floating point errors in integer solutions
  inventory = np.rint(res.x[iI:iI + 12]).astype(int)
  #Recounted from the inventory
  trips = int(sum(inventory[k] != inventory[(k + 1) % 12] for k in range(12)))
  #Recomputes how many orders we covered as the solver might cover some requests where it set x to 0
  hit = d <= inventory[m]
  covered = int(hit.sum())
  qty = requests['qty'].to_numpy(dtype=float)
  units_covered, units_total = int(qty[hit].sum()), int(qty.sum())

  print('\n' + '=' * 60)
  print(f'Target: {target}   (tolerance = {tau}' + (', counted in units)' if weight_by_qty else ')'))
  print('Requests by source:', requests['source'].value_counts().to_dict())
  print('Recommended inventory:',
        ', '.join(f'{mn}={v}' for mn, v in zip(MONTHS, inventory)))
  print(f'Total trips: {trips}')
  print(f'Checkouts covered: {covered}/{N} ({100 * covered / N:.1f}%)')
  print(f'Units covered (whole orders only): {units_covered}/{units_total} ({100 * units_covered / max(units_total, 1):.1f}%)')
  if max_stock is not None:
    over = d > cap
    print(f'Stock limit {max_stock}: most units needed at once in the data {D}, '
          f'{int(over.sum())} checkouts ({100 * over.mean():.1f}%) needed more than the limit')
    if capped:
      print(f'The tolerance {tau} cannot be met within the limit, so the plan covers as much as it can. Raising the limit to {D} would allow up to 100%')
  return {'inventory': inventory, 'trips': trips, 'covered': covered,
          'N': N, 'D': D, 'units_covered': units_covered, 'units_total': units_total,
          'max_stock': max_stock, 'limit_reached': capped}

#Counts the checkouts and the most units needed at once for every month of every year, so you can see which months an item gets used and whether a busy month happened in every year
#The first and last month in the data may be incomplete
def demand_by_month(requests):
  if len(requests) == 0:
    return {}
  r = requests.copy()
  r['year'] = r['start'].dt.year
  r['month_number'] = r['start'].dt.month
  tables = {
      'checkouts': r.pivot_table(index='year', columns='month_number', values='qty', aggfunc='size', fill_value=0),
      'peak_units_needed': r.pivot_table(index='year', columns='month_number', values='d', aggfunc='max', fill_value=0),
      'units_requested': r.pivot_table(index='year', columns='month_number', values='qty', aggfunc='sum', fill_value=0),
  }
  for name, table in tables.items():
    table = table.reindex(columns=range(1, 13), fill_value=0)
    table.columns = MONTHS
    tables[name] = table.astype(int)
  return tables


#Monte Carlo test and Poisson histograms (they use the optimizer functions above)

#Runs a function while hiding what it prints (the optimizer prints a lot and the test calls it many times)
def quiet(func, *args, **kwargs):
  with contextlib.redirect_stdout(io.StringIO()):
    return func(*args, **kwargs)


#Counts how many units are out at each time in times, a unit is out if its checkout started at or before the time and it hasn't come back yet. qty makes an order of 5 chairs count as 5
def units_out_at(starts, ends, qty, times):
  starts = np.asarray(starts, dtype='datetime64[ns]')
  ends = np.asarray(ends, dtype='datetime64[ns]')
  qty = np.asarray(qty, dtype=float)
  times = np.asarray(times, dtype='datetime64[ns]')
  by_start = np.argsort(starts)
  by_end = np.argsort(ends)
  cum_started = np.concatenate([[0.0], np.cumsum(qty[by_start])])
  cum_ended = np.concatenate([[0.0], np.cumsum(qty[by_end])])
  started = cum_started[np.searchsorted(starts[by_start], times, side='right')]
  ended = cum_ended[np.searchsorted(ends[by_end], times, side='right')]
  return (started - ended).astype(int)


#Learns the Poisson model from the real requests: a rate for each calendar month (average number of requests in that month across the years we have), plus a pool of real orders (size, length, time of day) to copy from
#Requests held longer than open_loan_days are left out of the pool (they are probably returns nobody recorded) but still count towards the rates
def fit_event_model(requests, open_loan_days=60):
  r = requests.dropna(subset=['start']).copy()
  #The history starts at the item's first request (it may not have existed before then, or later if the waitlist window or ignore_before cut it) and ends at the end of the whole file (build_requests passes it along), so months at the end with no requests for this item still count as 0s instead of being skipped
  period_start, last = requests.attrs.get('data_start'), requests.attrs.get('data_end')
  first = r['start'].min() if period_start is None or pd.isna(period_start) else max(period_start, r['start'].min())
  last = r['start'].max() if last is None or pd.isna(last) else max(last, r['start'].max())
  counts = r['start'].dt.to_period('M').value_counts().sort_index()
  counts = counts.reindex(
      pd.period_range(first.to_period('M'), last.to_period('M'), freq='M'),
      fill_value=0,
  ).astype(int)
  #If the data stops before the end of the last month (or the item's first request comes after the beginning of its first month) that month is incomplete, so it's left out of the rates
  if last < last.to_period('M').end_time.normalize() - pd.Timedelta(days=3):
    counts = counts.iloc[:-1]
  #When the data period itself starts in the item's first month (for example ignore_before='2025-12-01'), that start decides whether the month is complete, not the date of the item's first request
  starts_at = first
  if period_start is not None and pd.notna(period_start) and period_start.to_period('M') == first.to_period('M'):
    starts_at = period_start
  if starts_at > first.to_period('M').start_time + pd.Timedelta(days=3):
    counts = counts.iloc[1:]
  by_month = counts.groupby(counts.index.month)
  rates = by_month.mean()
  rates = rates.reindex(range(1, 13)).fillna(0.0)

  #Index of dispersion: 1 means counts vary as much as a Poisson says they should, above 1 means they vary more
  fitted = counts.index.month.map(rates)
  dof = max(len(counts) - by_month.ngroups, 1)
  dispersion = float(((counts.to_numpy() - fitted.to_numpy()) ** 2).sum() / dof / max(rates.mean(), 1e-9))

  length = r['end'] - r['start']
  pool = r[length <= pd.Timedelta(days=open_loan_days)]
  templates = pd.DataFrame({
      'qty': pool['qty'].to_numpy(),
      'length': (pool['end'] - pool['start']).to_numpy(),
      'time_of_day': (pool['start'] - pool['start'].dt.normalize()).to_numpy(),
      'month': pool['start'].dt.month.to_numpy(),
  })
  return {
      'rates': rates,
      'templates': templates,
      'monthly_counts': counts,
      'dispersion': dispersion,
      'last_period': counts.index.max(),
  }


#Changes the monthly rates to account for growth. The seasonal shape stays the same (which months are busy) and only the yearly level changes
#growth=None uses the average year in the data, 'latest' uses the volume of the most recent 12 full months, 'auto' takes that volume times the growth seen between the 12 months before it and the latest 12 (limited to max_growth either way), and a number takes the latest 12 months times that number (1.1 = 10% more than the latest 12 months)
def apply_growth(model, growth, max_growth=2.0):
  rates = model['rates']
  counts = model['monthly_counts']
  base_total = float(rates.sum())
  latest = float(counts.iloc[-12:].sum()) if len(counts) >= 12 else base_total
  previous = float(counts.iloc[-24:-12].sum()) if len(counts) >= 24 else 0.0
  if growth is None:
    factor, level = 1.0, base_total
  elif isinstance(growth, str) and growth == 'latest':
    factor, level = 1.0, latest
  elif isinstance(growth, str) and growth == 'auto':
    factor = latest / previous if previous >= 20 else 1.0
    factor = min(max(factor, 1.0 / max_growth), max_growth)
    level = latest * factor
  else:
    factor = float(growth)
    level = latest * factor
  scaled = rates * (level / base_total) if base_total > 0 else rates
  shape = rates / base_total if base_total > 0 else rates
  return {**model, 'rates': scaled, 'shape': shape, 'level': level, 'growth_factor': factor,
          'base_total': base_total, 'latest_total': latest}


#Volume of every stretch of 12 months counting back from the latest full month, and the change from the stretch before, so a big jump (real growth, or older data that wasn't fully recorded) is easy to see
#A stretch with fewer than 12 months gets a full year estimate using the seasonal shape (which months are busy)
def growth_table(model):
  counts, rates = model['monthly_counts'], model['rates']
  total = float(rates.sum())
  last = counts.index.max()
  k_of = pd.Series([(last - p).n // 12 for p in counts.index], index=counts.index)
  rows = []
  for k in sorted(k_of.unique(), reverse=True):
    months = k_of.index[k_of == k]
    n = int(counts.loc[months].sum())
    share = float(sum(rates.get(m.month, 0.0) for m in months)) / total if total > 0 else 0.0
    rows.append({'period': f'{months.min()} to {months.max()}', 'months': len(months), 'requests': n,
                 'full_year_estimate': round(n / share, 1) if share > 0 else float('nan')})
  table = pd.DataFrame(rows)
  table['change_%'] = (table['full_year_estimate'].pct_change() * 100).round(1)
  return table


#Scales the real history up or down so every stretch of 12 months looks like a year at the simulated year's volume, which makes the stock plan and the simulated years comparable
#History is split into 12 month windows counting back from the latest full month. A window's yearly volume is its request count divided by the share of a normal year its months make up (so a partly recorded year is scaled up for the missing months, using the seasonal shape)
#Each window gets factor = simulated year volume / that window's yearly volume, limited to max_growth either way. Only the units other checkouts have out at the same time are scaled, the checkout's own size is left alone
#growth, max_growth and open_loan_days work as in monte_carlo_test. Returns the scaled requests and a table of the factors used
def scale_requests(requests, growth, max_growth=2.0, open_loan_days=60, model=None):
  if growth is None:
    return requests.copy(), pd.DataFrame(columns=['window', 'requests', 'yearly_volume', 'factor'])
  if model is None:
    model = apply_growth(fit_event_model(requests, open_loan_days), growth, max_growth)
  counts = model['monthly_counts']
  last = counts.index.max()
  window_of = lambda p: max((last - p).n // 12, 0)
  windows = pd.Series([window_of(p) for p in counts.index], index=counts.index)
  rows = []
  for k in sorted(windows.unique()):
    months = windows.index[windows == k]
    share = float(sum(model['shape'].get(m.month, 0.0) for m in months))
    volume = float(counts.loc[months].sum()) / share if share > 0 else model['level']
    factor = min(max(model['level'] / volume, 1.0 / max_growth), max_growth) if volume > 0 else 1.0
    rows.append({'window': f"{months.min()} to {months.max()}", 'k': int(k),
                 'requests': int(counts.loc[months].sum()),
                 'yearly_volume': round(volume, 1), 'factor': round(factor, 2)})
  table = pd.DataFrame(rows)
  factor_of = dict(zip(table['k'], table['factor']))
  k_of = requests['start'].dt.to_period('M').map(window_of)
  f = k_of.map(factor_of).astype(float).fillna(1.0).to_numpy()
  qty = requests['qty'].to_numpy()
  others = requests['d'].to_numpy() - qty
  scaled = requests.copy()
  scaled['d'] = (qty + np.ceil(others * f - 1e-9)).astype(int)
  return scaled, table.drop(columns='k')


#Draws a count from a Poisson, or from a negative binomial with the same mean when dispersion is above 1 (more variable than Poisson)
def draw_count(rate, dispersion, rng):
  if rate <= 0:
    return 0
  if dispersion is None or dispersion <= 1.0:
    return int(rng.poisson(rate))
  r = rate / (dispersion - 1.0)
  return int(rng.negative_binomial(r, r / (r + rate)))


#Simulates one stretch of months: every month gets a Poisson number of orders, each order copies a real order (same calendar month when there are enough) and lands on a random day
#One warm-up month is simulated first so the first real month starts with realistic things already out, then it's thrown away
def simulate_requests(model, start_period, months, rng, dispersion=None, warmup_months=1):
  periods = pd.period_range(start_period - warmup_months, periods=months + warmup_months, freq='M')
  templates = model['templates']
  parts = []
  for p in periods:
    n = draw_count(float(model['rates'].get(p.month, 0.0)), dispersion, rng)
    if n == 0 or templates.empty:
      continue
    pool = templates[templates['month'] == p.month]
    if len(pool) < 5:
      pool = templates
    pick = pool.iloc[rng.integers(0, len(pool), size=n)]
    day = rng.integers(0, p.days_in_month, size=n)
    start = (p.start_time + pd.to_timedelta(day, unit='D')
             + pd.to_timedelta(pick['time_of_day'].to_numpy()))
    parts.append(pd.DataFrame({
        'start': start,
        'end': start + pd.to_timedelta(pick['length'].to_numpy()),
        'qty': pick['qty'].to_numpy(),
    }))
  if not parts:
    return pd.DataFrame(columns=['start', 'qty', 'source', 'd', 'month', 'end'])
  ev = pd.concat(parts, ignore_index=True)
  ev['d'] = units_out_at(ev['start'], ev['end'], ev['qty'], ev['start'])
  ev['source'] = 'simulated'
  ev = ev[ev['start'] >= start_period.start_time].reset_index(drop=True)
  ev['month'] = ev['start'].dt.month
  return ev[['start', 'qty', 'source', 'd', 'month', 'end']]


#Share of requests whose units needed are covered by the monthly stock plan
#With weight_by_qty it's the share of units instead, an order only counts if all of its units are covered (14 of 15 chairs counts as 0, not 14)
def coverage_of_plan(inventory, requests, weight_by_qty=True):
  inventory = np.asarray(inventory)
  hit = requests['d'].to_numpy() <= inventory[requests['month'].to_numpy() - 1]
  if weight_by_qty:
    q = requests['qty'].to_numpy(dtype=float)
    return float((hit * q).sum() / q.sum()) if q.sum() > 0 else 0.0
  return float(hit.mean())


#Histogram of how many requests (orders) start in each interval with a Poisson curve fitted to the same average
#interval is 'h' (hour), 'D' (day) or 'W' (week), month (1-12) keeps only intervals in that month
def poisson_histogram(requests, interval='D', month=None, title=None, path='poisson_histogram.png'):
  starts = requests['start']
  idx = pd.date_range(starts.min().floor('D'), starts.max().ceil('D'), freq=interval)
  counts = (pd.Series(1, index=starts).resample(interval).sum()
            .reindex(idx, fill_value=0))
  if month:
    counts = counts[counts.index.month == month]
  lam = counts.mean()
  disp = counts.var() / lam if lam > 0 else float('nan')
  ks = np.arange(0, int(counts.max()) + 2)
  obs = np.bincount(counts.to_numpy().astype(int), minlength=len(ks)) / len(counts)

  fig, ax = plt.subplots(figsize=(9, 5))
  ax.bar(ks, obs[:len(ks)], width=0.9, alpha=0.6, label='Observed')
  ax.plot(ks, poisson.pmf(ks, lam), 'o-', color='crimson', ms=4,
          label=f'Poisson fit (mean = {lam:.2f})')
  label = {'h': 'hour', 'D': 'day', 'W': 'week'}.get(interval, interval)
  ax.set_title((title or 'Requests') + f' per {label}' + (f' (month {month})' if month else '') +
               f'\nvariance/mean = {disp:.2f}  (1.0 = perfectly Poisson)')
  ax.set_xlabel(f'Number of requests in one {label}')
  ax.set_ylabel('Fraction of intervals')
  ax.legend()
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return {'mean': float(lam), 'dispersion': float(disp), 'n_intervals': len(counts), 'saved': path}


#Zero-filled count of requests (checkouts) in every interval from the first request to the last, interval is 'h' (hour), 'D' (day) or 'W' (week)
def interval_counts(requests, interval='D'):
  starts = requests['start']
  idx = pd.date_range(starts.min().floor('D'), starts.max().ceil('D'), freq=interval)
  return pd.Series(1, index=starts).resample(interval).sum().reindex(idx, fill_value=0)


#Poisson histograms split by month, by year, or by both (a panel for every month of every year)
#by='month' pools every year for each calendar month, by='year' makes one panel per year, by='both' makes a grid with a row for each year and a column for each month (each panel then only has about 30 days in it, so it is noisy)
#Each panel shows how often 0, 1, 2... checkouts happened in one interval, with a Poisson curve fitted to that panel's average, and variance/mean (1.0 = perfectly Poisson)
#Returns a table with the average, the variance/mean and the number of checkouts for every panel
def poisson_by_period(requests, by='month', interval='D', title=None, path='poisson_by_period.png'):
  counts = interval_counts(requests, interval)
  years = sorted(set(counts.index.year))
  if by == 'month':
    groups = [(MONTHS[m - 1], counts[counts.index.month == m]) for m in range(1, 13)]
    nrows, ncols = 3, 4
  elif by == 'year':
    groups = [(str(y), counts[counts.index.year == y]) for y in years]
    nrows, ncols = 1, len(groups)
  elif by == 'both':
    groups = [(f'{MONTHS[m - 1]} {y}', counts[(counts.index.year == y) & (counts.index.month == m)])
              for y in years for m in range(1, 13)]
    nrows, ncols = len(years), 12
  else:
    raise ValueError("by must be 'month', 'year' or 'both'")

  top = int(counts.max()) + 1
  ks = np.arange(0, top + 1)
  rows = []
  fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols if by != 'both' else 1.9 * ncols, 2.6 * nrows),
                           sharex=True, sharey=True, squeeze=False)
  for ax, (name, c) in zip(axes.ravel(), groups):
    if len(c) == 0:
      ax.set_title(f'{name}\nno data', fontsize=8)
      continue
    lam = c.mean()
    disp = c.var() / lam if lam > 0 and len(c) > 1 else float('nan')
    obs = np.bincount(c.to_numpy().astype(int), minlength=len(ks))[:len(ks)] / len(c)
    ax.bar(ks, obs, width=0.9, alpha=0.6)
    ax.plot(ks, poisson.pmf(ks, lam), 'o-', color='crimson', ms=3, lw=1)
    ax.set_title(f'{name}\nmean {lam:.2f}, v/m {disp:.1f}', fontsize=8)
    rows.append({'panel': name, 'intervals': len(c), 'checkouts': int(c.sum()),
                 'mean_per_interval': round(float(lam), 3), 'variance_over_mean': round(float(disp), 2)})
  label = {'h': 'hour', 'D': 'day', 'W': 'week'}.get(interval, interval)
  fig.suptitle(f'{title or "Checkouts"} per {label}, by {by} (bars = observed, red = Poisson fit)', fontsize=11)
  fig.supxlabel(f'Number of checkouts in one {label}')
  fig.supylabel('Fraction of intervals', x=0.005)
  fig.tight_layout(rect=(0.02, 0.03, 1, 0.95))
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return pd.DataFrame(rows)


#Charts for someone who just wants to see when an item is used: checkouts per month and the most units needed at once, with a bar for every year
def plot_demand_by_month(requests, title=None, path='demand_by_month.png'):
  tables = demand_by_month(requests)
  fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
  for ax, key, label in ((axes[0], 'checkouts', 'Checkouts'),
                         (axes[1], 'peak_units_needed', 'Most units needed at once')):
    tables[key].T.plot(kind='bar', ax=ax, width=0.85)
    ax.set_ylabel(label)
    ax.legend(title='Year', fontsize=8)
  axes[0].set_title(f'{title or "Demand"} by month (the first and last month in the data may be incomplete)')
  axes[1].set_xticklabels(MONTHS, rotation=0)
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return tables


#Compares how many units are out at once (a snapshot every day at noon) in the real data against the simulated years
def units_out_histogram(requests, sims, title=None, path='units_out_real_vs_simulated.png'):
  real_days = pd.date_range(requests['start'].min().floor('D'), requests['start'].max().floor('D'), freq='D') + pd.Timedelta(hours=12)
  real = units_out_at(requests['start'], requests['end'], requests['qty'], real_days)
  top = int(real.max())
  sim_frames = []
  for ev in sims:
    if ev.empty:
      continue
    days = pd.date_range(ev['start'].min().floor('D'), ev['start'].max().floor('D'), freq='D') + pd.Timedelta(hours=12)
    sim_counts = units_out_at(ev['start'], ev['end'], ev['qty'], days)
    top = max(top, int(sim_counts.max()))
    sim_frames.append(sim_counts)
  ks = np.arange(0, top + 2)
  real_hist = np.bincount(real, minlength=len(ks))[:len(ks)] / len(real)
  sim_hist = np.mean([np.bincount(c, minlength=len(ks))[:len(ks)] / len(c) for c in sim_frames], axis=0)

  fig, ax = plt.subplots(figsize=(9, 5))
  sim_mean = float(np.mean(np.concatenate(sim_frames)))
  ax.bar(ks, real_hist, width=0.9, alpha=0.6, label=f'Real data ({len(real)} days, average {real.mean():.1f} out)')
  ax.plot(ks, sim_hist, '-', color='crimson', lw=2, label=f'Monte Carlo ({len(sim_frames)} simulated years, average {sim_mean:.1f} out)')
  #Units are whole numbers, so the axis only shows whole numbers
  ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
  ax.set_xlim(-1, max(int(real.max()), int(np.percentile(np.concatenate(sim_frames), 99.5))) + 3)
  ax.set_title((title or 'Units') + ' out at the same time')
  ax.set_xlabel('Units out at noon')
  ax.set_ylabel('Fraction of days')
  ax.legend()
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return path


#How much of each simulated year the plan built from the real data covers, one panel per tolerance
def plot_coverage(result, path):
  taus = list(result['plans'])
  fig, axes = plt.subplots(1, len(taus), figsize=(4.2 * len(taus), 4), sharey=True, squeeze=False)
  for ax, tau in zip(axes[0], taus):
    cov = np.array(result['coverage'][tau]) * 100
    ax.hist(cov, bins=np.arange(min(cov.min(), tau * 100) - 2, 102, 1.0), color='tab:blue', alpha=0.7)
    ax.axvline(tau * 100, color='crimson', ls='--', label=f'goal {tau * 100:.0f}%')
    ax.axvline(cov.mean(), color='black', label=f'mean {cov.mean():.1f}%')
    ax.set_title(f'Goal {tau * 100:.0f}%')
    ax.set_xlabel('% of requests covered in a test year')
    ax.legend(fontsize=8)
  axes[0][0].set_ylabel('Number of simulated years')
  fig.suptitle(f"Calibrated plan scored on {result['n_sims']} separate test years: {result['target']}")
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return path


#How much the recommended monthly stock moves when the model is re-solved on simulated years
def plot_stability(result, path):
  taus = [t for t in result['plans'] if result['resolved'][t]]
  if not taus:
    return None
  fig, axes = plt.subplots(1, len(taus), figsize=(4.4 * len(taus), 4), sharey=True, squeeze=False)
  for ax, tau in zip(axes[0], taus):
    stack = np.array(result['resolved'][tau])
    lo, med, hi = np.percentile(stack, [10, 50, 90], axis=0)
    x = np.arange(12)
    ax.fill_between(x, lo, hi, alpha=0.3, label='10th to 90th percentile')
    ax.plot(x, med, ':', color='tab:blue', label='median of simulated years')
    ax.plot(x, result['plans'][tau], 'o-', color='crimson', label='calibrated plan')
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS, rotation=60, fontsize=8)
    ax.set_title(f'Goal {tau * 100:.0f}%')
    ax.legend(fontsize=7)
  axes[0][0].set_ylabel('Recommended stock')
  fig.suptitle(f"Recommended stock re-solved on {stack.shape[0]} test years: {result['target']}")
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return path


#The fewest requests calibrating is attempted with, below this the monthly rates are too noisy to simulate from
MIN_REQUESTS_TO_CALIBRATE = 50
#Chart colors (training years are dashed orange with square markers, test years are solid blue with round markers so they never rely on color alone)
TRAIN_COLOR = '#c25b00'
TEST_COLOR = '#2a5db0'


#Finds the tolerance to ask the model for so that a fresh simulated year gets about each coverage goal on average
#Two separate sets of simulated years are used: the training years pick the tolerance for each goal and the test years (never used to pick anything) report how much a fresh year is really covered
#The plan is built on the real requests at tolerances from .2 below the lowest goal up to 1.0 (every tolerance is solved once and shared by all goals) and each plan is scored on every training and test year
#If even a tolerance of 1.0 isn't enough (the model never recommends more stock than the busiest moment seen) it adds headroom, the 1.0 plan scaled up in steps of headroom_step, until the highest goal is met on the training years or max_headroom is reached
def calibrate_plan(real, train_sims, test_sims, target, goals, trip_penalty=1.0, step=0.02,
                   headroom_step=0.1, max_headroom=2.0, weight_by_qty=False, max_stock=None):
  goals = sorted(goals)
  #Tolerances are tried from 0.2 below the lowest goal (not below 0.5), since for very regular items a fresh year can be covered better than the history the plan was fitted to
  taus = list(np.round(np.arange(max(goals[0] - 0.2, 0.5), 1.0 - 1e-9, step), 4)) + [1.0]
  rows, plans = [], []

  def cover(plan, sims):
    return np.array([coverage_of_plan(plan, s, weight_by_qty) for s in sims]) * 100

  def score(label_tau, headroom, plan):
    train, test = cover(plan, train_sims), cover(plan, test_sims)
    rows.append({'tolerance': label_tau, 'headroom': headroom,
                 'peak_stock': int(plan.max()), 'total_stock': int(plan.sum()),
                 'train_mean_%': round(train.mean(), 1),
                 'test_mean_%': round(test.mean(), 1),
                 'test_p5_%': round(np.percentile(test, 5), 1),
                 'test_p95_%': round(np.percentile(test, 95), 1)})
    plans.append(plan)

  full_plan = None
  for tau in taus:
    res = quiet(optimize_monthly_inventory, real, target, tau, trip_penalty, weight_by_qty, max_stock)
    if res is None:
      continue
    score(tau, 1.0, res['inventory'])
    if tau == 1.0:
      full_plan = res['inventory']
  if full_plan is not None and max(r['train_mean_%'] for r in rows) < goals[-1] * 100 - 1e-9:
    h = 1.0 + headroom_step
    while h <= max_headroom + 1e-9:
      plan = np.ceil(full_plan * h).astype(int)
      #Extra stock never goes above max_stock, once every month is at the limit there is nothing more to try
      if max_stock is not None:
        plan = np.minimum(plan, int(max_stock))
        if np.array_equal(plan, plans[-1]):
          break
      score(1.0, round(h, 2), plan)
      if rows[-1]['train_mean_%'] >= goals[-1] * 100 - 1e-9:
        break
      h += headroom_step
  table = pd.DataFrame(rows)
  chosen = {}
  for g in goals:
    met = table[table['train_mean_%'] >= g * 100 - 1e-9]
    idx = int(met.index[0]) if len(met) else int(table['train_mean_%'].idxmax())
    chosen[g] = {'index': idx, 'reached': bool(len(met))}
  return {'table': table, 'plans': plans, 'chosen': chosen, 'goals': goals}


#Mean coverage for every option tried in the calibration, on the training years (used to choose) and on the test years (the honest number), with the 5th to 95th percentile band of the test years
#The squares mark the option chosen for each goal and the dotted lines are the goals
def plot_calibration(cal, target, path):
  t = cal['table']
  x = np.arange(len(t))
  labels = [f"{r['tolerance']:.2f}" if r['headroom'] == 1.0 else f"1.00 +{(r['headroom'] - 1) * 100:.0f}%" for _, r in t.iterrows()]
  fig, ax = plt.subplots(figsize=(9, 5))
  ax.fill_between(x, t['test_p5_%'], t['test_p95_%'], color=TEST_COLOR, alpha=0.18, label='Test years: 5th to 95th percentile')
  ax.plot(x, t['train_mean_%'], '--', marker='s', ms=4, color=TRAIN_COLOR, lw=1.6, label='Training years: mean (used to choose)')
  ax.plot(x, t['test_mean_%'], '-', marker='o', ms=4, color=TEST_COLOR, lw=1.6, label='Test years: mean (not used to choose)')
  for g, c in cal['chosen'].items():
    ax.axhline(g * 100, color='gray', lw=0.8, ls=':')
    ax.text(x[0] - 0.3, g * 100 + 0.4, f'goal {g * 100:.0f}%', ha='left', va='bottom', fontsize=8, color='#555555')
    ax.plot(c['index'], t.loc[c['index'], 'test_mean_%'], 's', ms=11, mfc='none', mec='black')
  ax.set_xticks(x)
  ax.set_xticklabels(labels, rotation=45, ha='right')
  ax.set_xlabel('Tolerance asked of the model (then extra stock on top of the 1.00 plan)')
  ax.set_ylabel('% of requests covered in a simulated year')
  ax.set_title(f'Calibration: {target}')
  ax.legend(fontsize=8, loc='lower right')
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)
  return path


#Runs the calibration for inventory_optimizer: simulates the training and test years, calibrates every goal and scores the chosen plans on the test years
#Training and test years come from the same fitted model but use different random draws (seeded as [seed, 0] and [seed, 1]) so no test year has anything to do with choosing a plan
#dispersion: None is a plain Poisson, a number above 1 uses a negative binomial with that variance/mean, 'auto' uses the value estimated from the data
#n_resolve re-solves the model on that many of the test years at each chosen tolerance to see how much the recommended stock moves (slower)
def run_calibration(requests, model, label, goals, trip_penalty, n_train, n_test, n_resolve,
                    months, dispersion, growth, max_growth, open_loan_days, seed, weight_by_qty=False,
                    max_stock=None):
  model = apply_growth(model, growth, max_growth)
  plan_basis, scaling = scale_requests(requests, growth, max_growth, open_loan_days, model)
  if dispersion == 'auto':
    dispersion = max(model['dispersion'], 1.0)
  start_period = model['last_period'] + 1

  def simulate_many(n, rng):
    sims = []
    for _ in range(n):
      sim = simulate_requests(model, start_period, months, rng, dispersion)
      if not sim.empty:
        sims.append(sim)
    return sims

  train = simulate_many(n_train, np.random.default_rng([seed, 0]))
  test = simulate_many(n_test, np.random.default_rng([seed, 1]))
  if not train or not test:
    print('Calibration skipped: the simulation produced no requests.')
    return None
  cal = calibrate_plan(plan_basis, train, test, label, goals, trip_penalty, weight_by_qty=weight_by_qty,
                       max_stock=max_stock)

  results, coverage, resolved, plans = {}, {}, {}, {}
  for g in cal['goals']:
    choice = cal['chosen'][g]
    row = cal['table'].loc[choice['index']]
    plan = cal['plans'][choice['index']]
    results[g] = {
        'inventory': plan,
        'trips': int(sum(plan[k] != plan[(k + 1) % 12] for k in range(12))),
        'tolerance': float(row['tolerance']), 'headroom': float(row['headroom']),
        'train_coverage': float(row['train_mean_%']), 'test_coverage': float(row['test_mean_%']),
        'test_p5': float(row['test_p5_%']), 'test_p95': float(row['test_p95_%']),
        'reached': choice['reached'],
    }
    plans[g] = plan
    coverage[g] = [coverage_of_plan(plan, s, weight_by_qty) for s in test]
    resolved[g] = []
    if row['headroom'] == 1.0:
      for sim in test[:n_resolve]:
        res = quiet(optimize_monthly_inventory, sim, label, float(row['tolerance']), trip_penalty, weight_by_qty, max_stock)
        if res is not None:
          resolved[g].append(res['inventory'])
  return {'results': results, 'calibration': cal, 'coverage': coverage, 'resolved': resolved,
          'plans': plans, 'model': model, 'scaling': scaling, 'plan_requests': plan_basis,
          'dispersion_used': dispersion, 'train_sims': train, 'test_sims': test,
          'n_train': len(train), 'n_test': len(test), 'growth_setting': growth}


#The main function. Builds the requests once, then either solves the stock model at each tolerance on the real data (calibrate=False) or calibrates (calibrate=True)
#With calibrate=True the numbers in tolerances are treated as coverage goals (0.9 = cover about 90% of a fresh year on average) and the tolerance actually asked of the model is worked out for each one
#Training years choose the tolerance and separate test years report the coverage, so the reported coverage isn't flattered by the years used to choose
#max_stock (for example the number of units the library owns) is the most the plan can ever recommend, if a tolerance or goal can't be met within it the plan covers as much as it can and says so
#weight_by_qty=True counts coverage in units instead of checkouts, an order still only counts if all of its units are covered
#n_train and n_test are the number of simulated years in each set, growth and max_growth scale the yearly volume (None, 'latest', 'auto' or a number), dispersion is None, a number or 'auto', seed sets the random draws
#save_prefix (for example 'chairs') saves the charts and CSVs next to the script, leave it as None to save nothing
#Everything else (location, exclude, fleet_size, open_loan_days, ignore_before...) goes to build_requests. fleet_size is ignored when calibrating as the simulated years don't use it
#Returns a dictionary with the label, the requests, the demand tables, the results for each tolerance and (when calibrated) the calibration details
def inventory_optimizer(loans_csv, waitlist_csv, target, loans_match_by='name',
                        waitlist_match_by='name', tolerances=None,
                        trip_penalty=1.0, show_demand=True, calibrate=True,
                        n_train=100, n_test=100, n_resolve=0, months=12,
                        dispersion=None, growth=None, max_growth=2.0, seed=42,
                        save_prefix=None, weight_by_qty=True, max_stock=None, **kwargs):
  location = kwargs.get('location')
  label = target_label(target) if location is None else f'{target_label(target)} @ {location}'
  open_loan_days = kwargs.get('open_loan_days', 60)
  #A big banner at the start and end of every run so separate runs are easy to tell apart
  print('\n' * 4 + '#' * 80 + '\n' + '#' * 80)
  print(f'#  {label}' + ('   (calibrated)' if calibrate else ''))
  print('#' * 80 + '\n' + '#' * 80 + '\n')
  #With no tolerances given, calibrated runs use the goals 0.8, 0.9 and 0.95 and plain runs use the tolerances 0.8, 0.9, 0.95 and 1.0 (1.0 is a check that every request in the data can be covered)
  if tolerances is None:
    tolerances = (0.8, 0.9, 0.95) if calibrate else (0.8, 0.9, 0.95, 1.0)
  #Goals above 95% are left out when calibrating, a fresh year can't be fully covered without very large stock
  if calibrate:
    too_high = [g for g in tolerances if g > 0.95]
    tolerances = tuple(g for g in tolerances if g <= 0.95)
    if too_high:
      print(f'Goals above 95% are left out when calibrating: {too_high}')
    if not tolerances:
      raise ValueError('calibrate=True needs at least one goal of 0.95 or less')
  if calibrate and kwargs.get('fleet_size') is not None:
    print('Warning: fleet_size is ignored when calibrate=True (the simulated years have no fleet floor)')
    kwargs = {**kwargs, 'fleet_size': None}

  requests = build_requests(
      loans_csv, waitlist_csv, target, loans_match_by, waitlist_match_by,
      **kwargs
  )
  out = {'label': label, 'requests': requests, 'demand': {}, 'results': {}}
  if len(requests) == 0:
    print(f"No requests found for '{label}'.")
    print('\n' + '#' * 80 + f'\n#  End of {label}\n' + '#' * 80 + '\n' * 4)
    return out
  out['demand'] = demand_by_month(requests)

  #Prints how many requests each year had and the change from the year before, so a drastic jump is seen before trusting the plan
  model = fit_event_model(requests, open_loan_days)
  out['growth'] = growth_table(model)
  print(f'\nYearly volume for {label} (12 month periods counting back from the latest full month, shorter periods are estimated to a full year):')
  print(out['growth'].to_string(index=False))
  change = out['growth']['change_%'].iloc[-1] if len(out['growth']) > 1 else float('nan')
  if pd.notna(change) and abs(change) >= 25:
    print(f'Note: the latest year changed by {change:+.0f}% from the year before. If that is real growth consider growth=\'latest\' when calibrating, if older data was not fully recorded consider ignore_before')
  if calibrate:
    if len(requests) < MIN_REQUESTS_TO_CALIBRATE or len(model['monthly_counts']) < 12:
      print(f'Calibration skipped: {len(requests)} requests over {len(model["monthly_counts"])} months is too little data to simulate from '
            f'(needs at least {MIN_REQUESTS_TO_CALIBRATE} requests and 12 months). Showing the plain results instead.')
      calibrate = False

  cal_out = None
  if calibrate:
    cal_out = run_calibration(requests, model, label, tolerances, trip_penalty, n_train, n_test,
                              n_resolve, months, dispersion, growth, max_growth, open_loan_days, seed, weight_by_qty,
                              max_stock)
    if cal_out is None:
      calibrate = False
  if not calibrate:
    out['results'] = {
        tau: optimize_monthly_inventory(requests, label, tau, trip_penalty, weight_by_qty, max_stock)
        for tau in tolerances
    }
  else:
    out.update(cal_out)
    m = cal_out['model']
    print('\n' + '=' * 60)
    print(f'Calibrated plans for {label}: chosen on {cal_out["n_train"]} training years, scored on {cal_out["n_test"]} separate test years')
    print(f"Simulated year: about {m['level']:.0f} requests (average year in the data {m['base_total']:.0f}, latest 12 months {m['latest_total']:.0f}, growth factor {m['growth_factor']:.2f})")
    if growth is not None:
      print('History scaled to the simulated year before building the plans:')
      print(cal_out['scaling'].to_string(index=False))
    print(f"Variance/mean of monthly request counts: {m['dispersion']:.2f} (1.0 = Poisson)")
    print('Average requests per month (Poisson rates):',
          ', '.join(f'{mn}={v:.1f}' for mn, v in zip(MONTHS, m['rates'])))
    print('\nOptions tried (training years choose, test years report):')
    print(cal_out['calibration']['table'].to_string(index=False))
    for g, r in out['results'].items():
      how = (f"tolerance {r['tolerance']:.2f}" if r['headroom'] == 1.0
             else f"tolerance 1.00 with {(r['headroom'] - 1) * 100:.0f}% extra stock")
      print('\n' + '-' * 60)
      print(f"Goal: cover {g * 100:.0f}% of a fresh year -> ask for {how}" + ('' if r['reached'] else ('  (goal NOT reached within max_stock, best option shown)' if max_stock is not None else '  (goal NOT reached, best option shown)')))
      print('Recommended inventory:', ', '.join(f'{mn}={v}' for mn, v in zip(MONTHS, r['inventory'])))
      print(f"Total trips: {r['trips']}")
      print(f"Coverage of simulated years" + (' (units)' if weight_by_qty else '') + f": training {r['train_coverage']:.1f}%, test {r['test_coverage']:.1f}% (test 5th to 95th percentile {r['test_p5']:.1f}% to {r['test_p95']:.1f}%)")

  #After the recommendations it prints how much each item was used in every month of every year (turn off with show_demand=False)
  if show_demand:
    tables = out['demand']
    print(f'\nDemand for {label}, the first and last month in the data may be incomplete')
    print('Checkouts per month:')
    print(tables['checkouts'].to_string())
    print('\nMost units needed at once in each month:')
    print(tables['peak_units_needed'].to_string())

  if save_prefix:
    files = {
        'demand_by_month': (plot_demand_by_month(requests, label, f'{save_prefix}_demand_by_month.png'), f'{save_prefix}_demand_by_month.png')[1],
        'poisson_per_day': poisson_histogram(requests, 'D', title=label, path=f'{save_prefix}_poisson_per_day.png')['saved'],
        'poisson_per_week': poisson_histogram(requests, 'W', title=label, path=f'{save_prefix}_poisson_per_week.png')['saved'],
    }
    poisson_by_period(requests, 'month', 'D', label, f'{save_prefix}_poisson_by_month.png')
    files['poisson_by_month'] = f'{save_prefix}_poisson_by_month.png'
    for name, table in out['demand'].items():
      table.to_csv(f'{save_prefix}_demand_{name}.csv')
    if calibrate:
      files['units_out'] = units_out_histogram(requests, cal_out['test_sims'][:30], title=label, path=f'{save_prefix}_units_out.png')
      result = {'target': label, 'n_sims': cal_out['n_test'], 'plans': cal_out['plans'],
                'coverage': cal_out['coverage'], 'resolved': cal_out['resolved']}
      files['coverage'] = plot_coverage(result, f'{save_prefix}_coverage_test_years.png')
      files['stability'] = plot_stability(result, f'{save_prefix}_stability.png')
      files['calibration'] = plot_calibration(cal_out['calibration'], label, f'{save_prefix}_calibration.png')
      cal_out['calibration']['table'].to_csv(f'{save_prefix}_calibration.csv', index=False)
    out['files'] = files
  print('\n' + '#' * 80 + f'\n#  End of {label}\n' + '#' * 80 + '\n' * 4)
  return out


#Runs inventory_optimizer for every item at every location and puts the results in one table (one row per item, location and goal), saved as a CSV
#items is a dictionary: each item's name maps to the settings for that item, using the same argument names as inventory_optimizer (target, loans_match_by, exclude...)
#Any setting can differ by location by giving a dictionary keyed by location instead, for example 'target': {'STL': 'Chair, Folding, Metal (STL)', 'NESTL': ['Chair, Folding, Metal', 'Chair, Folding']}
#'waitlist': False in an item's settings runs it without the waitlist file (for items nobody can join a waitlist for)
#fleet gives the units owned, as a dictionary of dictionaries: {'Folding chairs': {'STL': 34, 'NESTL': 40}}. It fills the fleet and gap columns, and with fleet_as_limit=True it is also used as max_stock
#Everything else (tolerances, calibrate, growth, trip_penalty...) applies to every item unless an item sets it itself
def inventory_summary(loans_csv, waitlist_csv, items, locations=('STL', 'NESTL'), fleet=None,
                      fleet_as_limit=False, save_csv='inventory_summary.csv', **settings):
  fleet = fleet or {}
  rows = []
  for item, item_settings in items.items():
    for loc in locations:
      #A setting given as a dictionary keyed by location takes that location's value
      chosen = {k: (v.get(loc) if isinstance(v, dict) else v) for k, v in {**settings, **item_settings}.items()}
      if chosen.get('target') is None:
        continue
      use_waitlist = chosen.pop('waitlist', True)
      owned = fleet.get(item, {}).get(loc)
      if fleet_as_limit and owned is not None and chosen.get('max_stock') is None:
        chosen['max_stock'] = owned
      target = chosen.pop('target')
      result = quiet(inventory_optimizer, loans_csv, waitlist_csv if use_waitlist else None, target,
                     location=loc, show_demand=False, **chosen)
      calibrated = 'calibration' in result
      growth = result.get('growth')
      change = growth['change_%'].iloc[-1] if growth is not None and len(growth) > 1 else float('nan')
      print(f"{item} @ {loc}: {len(result['requests'])} requests" + (', calibrated' if calibrated else ', plain'))
      if not result['results']:
        rows.append({'item': item, 'location': loc, 'note': 'no requests found'})
        continue
      for goal, r in result['results'].items():
        if r is None:
          rows.append({'item': item, 'location': loc, 'goal': goal, 'note': 'solver failed'})
          continue
        plan = [int(v) for v in r['inventory']]
        row = {'item': item, 'location': loc, 'calibrated': calibrated,
               'goal' if calibrated else 'tolerance': goal}
        if calibrated:
          row.update({'tolerance_asked': r['tolerance'], 'extra_stock_%': round((r['headroom'] - 1) * 100),
                      'coverage_%': r['test_coverage'], 'coverage_p5_%': r['test_p5'], 'coverage_p95_%': r['test_p95'],
                      'goal_reached': r['reached']})
        else:
          units = r['units_total'] if chosen.get('weight_by_qty', True) else r['N']
          hit = r['units_covered'] if chosen.get('weight_by_qty', True) else r['covered']
          row.update({'coverage_%': round(100 * hit / max(units, 1), 1), 'goal_reached': not r['limit_reached']})
        row.update(dict(zip(MONTHS, plan)))
        row.update({'peak': max(plan), 'trips': r['trips'], 'fleet': owned,
                    'gap': max(plan) - owned if owned is not None else None,
                    'requests': len(result['requests']), 'latest_year_change_%': change})
        rows.append(row)
  table = pd.DataFrame(rows)
  if save_csv:
    table.to_csv(save_csv, index=False)
    print(f'Saved {save_csv}')
  return table


#Command line use: python inventory_optimizer.py --loans loans.csv --waitlist waitlist.csv --target "Chair, Folding, Metal" --location STL (add --no-calibrate for the quick plain run)
def read_fleet_size(text):
  return 'auto' if text == 'auto' else int(text)


def read_growth(text):
  return text if text in ('latest', 'auto') else float(text)


def main():
  p = argparse.ArgumentParser(description='Monthly stock optimizer for a tool lending library')
  p.add_argument('--loans', required=True)
  p.add_argument('--waitlist', default=None)
  p.add_argument('--target', nargs='+', required=True)
  p.add_argument('--loans-match-by', default='name')
  p.add_argument('--waitlist-match-by', default='name')
  p.add_argument('--location', default=None)
  p.add_argument('--exclude', nargs='*', default=[])
  p.add_argument('--match-window-days', type=int, default=14)
  p.add_argument('--min-wait-hours', type=float, default=48.0)
  p.add_argument('--fleet-size', type=read_fleet_size, default=None)
  p.add_argument('--duration-days', type=float, default=3.0)
  p.add_argument('--waitlist-timezone', default=TIMEZONE)
  p.add_argument('--no-infer', action='store_true')
  p.add_argument('--min-monthly-holds', type=int, default=10)
  p.add_argument('--trip-penalty', type=float, default=1.0)
  p.add_argument('--no-restrict', action='store_true')
  p.add_argument('--open-loan-days', type=int, default=60)
  p.add_argument('--ignore-before', default=None)
  p.add_argument('--tolerances', nargs='+', type=float, default=None)
  p.add_argument('--no-demand', action='store_true')
  #--calibrate is on by default, --no-calibrate turns it off for the quick plain run
  p.add_argument('--calibrate', action=argparse.BooleanOptionalAction, default=True)
  p.add_argument('--n-train', type=int, default=100)
  p.add_argument('--n-test', type=int, default=100)
  p.add_argument('--growth', type=read_growth, default=None)
  p.add_argument('--seed', type=int, default=42)
  p.add_argument('--save-prefix', default=None)
  #--weight-by-qty is on by default, --no-weight-by-qty counts checkouts instead of units
  p.add_argument('--weight-by-qty', action=argparse.BooleanOptionalAction, default=True)
  p.add_argument('--max-stock', type=int, default=None)
  a = p.parse_args()
  inventory_optimizer(
      a.loans, a.waitlist, a.target if len(a.target) > 1 else a.target[0],
      a.loans_match_by, a.waitlist_match_by, tuple(a.tolerances) if a.tolerances else None, a.trip_penalty,
      show_demand=not a.no_demand, calibrate=a.calibrate, n_train=a.n_train,
      n_test=a.n_test, growth=a.growth, seed=a.seed, save_prefix=a.save_prefix,
      weight_by_qty=a.weight_by_qty, max_stock=a.max_stock,
      match_window_days=a.match_window_days, min_wait_hours=a.min_wait_hours,
      min_monthly_holds=a.min_monthly_holds, restrict_to_waitlist_window=not a.no_restrict,
      infer_missing_loans=not a.no_infer, fallback_duration_days=a.duration_days,
      fleet_size=a.fleet_size, waitlist_timezone=a.waitlist_timezone,
      location=a.location, exclude=a.exclude, open_loan_days=a.open_loan_days,
      ignore_before=a.ignore_before,
  )


if __name__ == '__main__':
  main()