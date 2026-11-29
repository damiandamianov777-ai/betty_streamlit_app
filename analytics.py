"""Calculations used by the Streamlit app (no Streamlit code in this file)."""
from math import comb

import numpy as np
import pandas as pd

COINS = 10_000  # Betty Coins per $1
WHEEL_COLUMNS = ["date", "playerid", "reference_type", "status", "bettycoinreward"]
REVENUE_COLUMNS = ["date", "playerid", "status", "playerrevenue"]
DAYS = list(range(7))  # days spun Monday to Saturday

# Sunday Wheel design
MULT = np.array([0.4, 1, 2, 4, 6, 10, 14, 20, 100, 400])
PROB = np.array([0.0300, 0.1300, 0.1430, 0.1500, 0.1520, 0.1500, 0.1410, 0.0936, 0.0100, 0.0004])
SEGMENTS = [f"{m:g}x" for m in MULT]
DEFAULT_M = (0.25, 0.4, 0.6, 0.8, 1.1, 1.5, 2.2)
DEFAULT_TARGET = 0.02

# Grid game
NEED = np.array([3, 4, 7])      # squares, triangles, stars needed
PRIZE = np.array([1, 5, 25])    # dollars
TARGETS = {"A": 0.5, "B": 2, "C": 5, "D": 7, "E": 10}
WHEEL_PLAYERS_BY_DAYS = {1: 10910, 2: 6620, 3: 6118, 4: 7210, 5: 9609, 6: 10975, 7: 12656}
SAMPLE_REVENUE = 9_186_719


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def read_table(source, filename):
    """Read a CSV, ODS or Excel file from a path or an uploaded file."""
    if filename.lower().endswith(".csv"):
        return pd.read_csv(source)
    try:
        return pd.read_excel(source, engine="calamine")
    except ImportError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(source)


def clean(df, required, label):
    """Check the columns and types, and turn the date column into real dates."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} file is missing column(s): {', '.join(missing)}")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        text = df["date"].astype(str)
        df["date"] = pd.to_datetime(text, dayfirst=text.str.contains("/").any())
    value = "bettycoinreward" if "bettycoinreward" in required else "playerrevenue"
    if not pd.api.types.is_numeric_dtype(df[value]):
        raise ValueError(f"{label}: '{value}' must contain numbers only")
    if df["playerid"].isna().any() or df["date"].isna().any():
        raise ValueError(f"{label}: 'playerid' and 'date' cannot be blank")
    if "bettycoinreward" in required and df["status"].isna().any():
        raise ValueError(f"{label}: 'status' cannot be blank")
    return df


def check_table(rows):
    """rows of (measure, claimed, calculated) -> table with a Match column."""
    out = pd.DataFrame(rows, columns=["Measure", "Claimed", "Calculated"])
    out["Match"] = out["Claimed"] == out["Calculated"]
    return out


def add_week_fields(wheel):
    w = wheel.copy()
    w["weekday"] = w["date"].dt.dayofweek  # Monday = 0 ... Sunday = 6
    w["rank"] = w["status"].str.split(" - ").str[0].astype(int)
    return w


def week_start(dates):
    return (dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")).dt.normalize()


# ---------------------------------------------------------------------------
# 1. Data confirmation
# ---------------------------------------------------------------------------
def summary_checks(wheel, revenue):
    return check_table([
        ("Rows - Wheel Spins", "299,788", f"{len(wheel):,}"),
        ("Rows - Player Revenue", "331,408", f"{len(revenue):,}"),
        ("Players - Wheel Spins", "64,098", f"{wheel['playerid'].nunique():,}"),
        ("Players - Player Revenue", "77,189", f"{revenue['playerid'].nunique():,}"),
        ("Fields - Wheel Spins", ", ".join(WHEEL_COLUMNS), ", ".join(wheel.columns)),
        ("Fields - Player Revenue", ", ".join(REVENUE_COLUMNS), ", ".join(revenue.columns)),
    ])


def quality_checks(wheel, revenue):
    player_day = wheel.groupby(["playerid", "date"]).agg(
        spins=("status", "size"), statuses=("status", "nunique"))
    two = player_day["spins"] == 2
    multi = (wheel.groupby("playerid")["status"].nunique() > 1).sum()
    player_rev = revenue.groupby("playerid")["playerrevenue"].sum().sort_values(ascending=False)
    top_n = int(len(player_rev) * 0.01)
    spin_days = wheel[["playerid", "date"]].drop_duplicates()
    rev_days = revenue[["playerid", "date"]].drop_duplicates()
    merged = spin_days.merge(rev_days, on=["playerid", "date"], how="left", indicator=True)
    return check_table([
        ("Player-days with two spins (%)", "9.5%", f"{two.mean():.1%}"),
        ("...of which show two statuses", "1,312", f"{(two & (player_day['statuses'] == 2)).sum():,}"),
        ("Spinners with more than one status", "8,300", f"{multi:,}"),
        ("Negative revenue rows", "10.4%", f"{(revenue['playerrevenue'] < 0).mean():.1%}"),
        ("Zero revenue rows", "36.9%", f"{(revenue['playerrevenue'] == 0).mean():.1%}"),
        ("Top 1% share of net revenue", "53%",
         f"{player_rev.head(top_n).sum() / player_rev.sum():.0%}"),
        ("Revenue rows with no status", "4,426", f"{revenue['status'].isna().sum():,}"),
        ("Spin player-days with no revenue", "3,480", f"{(merged['_merge'] == 'left_only').sum():,}"),
    ])


def behaviour(wheel, revenue):
    w = add_week_fields(wheel)
    days_spun = w[w["weekday"] <= 5].groupby("playerid")["date"].nunique()
    sunday = set(w.loc[w["weekday"] == 6, "playerid"])
    weekly = revenue.groupby("playerid")["playerrevenue"].sum()
    players = pd.DataFrame({"days_spun": days_spun})
    players["spun_sunday"] = players.index.isin(sunday)
    players["weekly_revenue"] = weekly.reindex(players.index).fillna(0)
    table = players.groupby("days_spun").agg(
        players=("spun_sunday", "size"), sunday_share=("spun_sunday", "mean"),
        avg_revenue=("weekly_revenue", "mean"), median_revenue=("weekly_revenue", "median"))
    sunday_only = len(sunday - set(days_spun.index))
    claimed = ["11,125 | 18% | $41", "7,110 | 36% | $90", "7,467 | 52% | $95",
               "10,094 | 67% | $163", "12,310 | 77% | $165", "14,161 | 89% | $234"]
    got = {r.Index: f"{r.players:,} | {r.sunday_share:.0%} | ${r.avg_revenue:,.0f}"
           for r in table.itertuples()}
    rows = [(f"{d} day(s): players | Sunday share | avg revenue", c, got.get(d, "-"))
            for d, c in enumerate(claimed, start=1)]
    rows += [("Sunday spinners", "39,193", f"{len(sunday):,}"),
             ("No spin Monday to Saturday", "1,831", f"{sunday_only:,}")]
    return table, check_table(rows)


# ---------------------------------------------------------------------------
# 2. Wheel revenue proof
# ---------------------------------------------------------------------------
def revenue_proof(wheel, revenue):
    w = add_week_fields(wheel)
    values = revenue["playerrevenue"]
    out = {
        "coins": int(w["bettycoinreward"].sum()),
        "net": values.sum(),
        "positive": values[values > 0].sum(),
        "negative": values[values < 0].sum(),
        "sunday_players": w.loc[w["weekday"] == 6, "playerid"].nunique(),
    }
    out["awarded"] = out["coins"] / COINS
    out["share"] = out["awarded"] / out["net"]
    out["budget"] = DEFAULT_TARGET * out["net"]
    out["avg_spin"] = out["budget"] / out["sunday_players"] if out["sunday_players"] else np.nan
    out["total_share"] = (out["awarded"] + out["budget"]) / out["net"]
    out["checks"] = check_table([
        ("Awarded", "$235,612", f"${out['awarded']:,.0f}"),
        ("Awarded as % of revenue", "2.56%", f"{out['share']:.2%}"),
        ("Net revenue", "$9,186,719", f"${out['net']:,.0f}"),
        ("2% of net revenue", "$183,734", f"${out['budget']:,.0f}"),
        ("Sunday players", "39,193", f"{out['sunday_players']:,}"),
        ("Average per Sunday spin", "$4.69", f"${out['avg_spin']:,.2f}"),
        ("Daily + Sunday wheel cost", "4.56%", f"{out['total_share']:.2%}"),
    ])
    daily = pd.DataFrame({
        "spins": w.groupby("date").size(),
        "awarded_usd": w.groupby("date")["bettycoinreward"].sum() / COINS,
        "net_revenue": revenue.groupby("date")["playerrevenue"].sum(),
    })
    daily["awarded_share_pct"] = 100 * daily["awarded_usd"] / daily["net_revenue"]
    daily.index = daily.index.strftime("%Y-%m-%d")
    out["daily"] = daily
    return out


def status_order(statuses):
    """Sort '1 - Member' ... '99 - Vip' by the number before ' - ' (others last)."""
    def rank(s):
        head = str(s).split(" - ")[0]
        return int(head) if head.isdigit() else 10_000
    return sorted(pd.unique(pd.Series(statuses).dropna()), key=rank)


def daily_spins_rewards(wheel, revenue):
    """N: daily spins / rewards and players per status per day.

    Each spin counts under the status it was spun with. 'players' counts unique player IDs,
    so the Total row/column counts a player once even if they spun under two statuses.
    Returns a dict of tables."""
    rev = revenue.assign(status=revenue["status"].fillna("Unknown"))
    order = status_order(wheel["status"])

    spins = wheel.groupby(["date", "status"]).agg(
        players=("playerid", "nunique"), spins=("playerid", "size"),
        coins=("bettycoinreward", "sum"))
    money = rev.groupby(["date", "status"]).agg(
        revenue_players=("playerid", "nunique"), net_revenue=("playerrevenue", "sum"))
    d = spins.join(money, how="left").fillna(0).reset_index()
    d[["players", "spins", "coins", "revenue_players"]] = d[
        ["players", "spins", "coins", "revenue_players"]].astype(int)
    d["rewards_usd"] = d["coins"] / COINS
    d["spins_per_player"] = d["spins"] / d["players"]
    d["rewards_usd_per_player"] = d["rewards_usd"] / d["players"]
    d["spinner_share_pct"] = 100 * d["players"] / d["revenue_players"].where(d["revenue_players"] > 0)
    d["rewards_pct_of_revenue"] = 100 * d["rewards_usd"] / d["net_revenue"].where(d["net_revenue"] > 0)
    d["status"] = pd.Categorical(d["status"], categories=order, ordered=True)
    d = d.sort_values(["date", "status"]).reset_index(drop=True)
    d.insert(1, "weekday", d["date"].dt.day_name())
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    d["status"] = d["status"].astype(str)
    d = d.round({"rewards_usd": 2, "net_revenue": 2, "spins_per_player": 3,
                 "rewards_usd_per_player": 4, "spinner_share_pct": 1, "rewards_pct_of_revenue": 2})

    def pivot(name, column, how):
        p = wheel.pivot_table(index="status", columns="date", values=column, aggfunc=how)
        p = p.reindex(order).fillna(0)
        p.columns = pd.to_datetime(p.columns).strftime("%Y-%m-%d %a")
        if name == "players":
            p["Total"] = wheel.groupby("status")["playerid"].nunique().reindex(order)
            p.loc["Total"] = wheel.groupby("date")["playerid"].nunique().tolist() + [wheel["playerid"].nunique()]
            return p.astype(int)
        if name == "rewards_usd":
            p = p / COINS
        p["Total"] = p.sum(axis=1)
        p.loc["Total"] = p.sum()
        return p.round(2) if name == "rewards_usd" else p.astype(int)

    totals = wheel.groupby("date").agg(players=("playerid", "nunique"), spins=("playerid", "size"),
                                       coins=("bettycoinreward", "sum"))
    totals["rewards_usd"] = totals["coins"] / COINS
    totals["net_revenue"] = revenue.groupby("date")["playerrevenue"].sum()
    totals["revenue_players"] = revenue.groupby("date")["playerid"].nunique()
    totals["spins_per_player"] = totals["spins"] / totals["players"]
    totals["rewards_usd_per_player"] = totals["rewards_usd"] / totals["players"]
    totals["rewards_pct_of_revenue"] = 100 * totals["rewards_usd"] / totals["net_revenue"]
    totals = totals.reset_index()
    totals.insert(1, "weekday", totals["date"].dt.day_name())
    totals["date"] = totals["date"].dt.strftime("%Y-%m-%d")
    totals = totals.round({"rewards_usd": 2, "net_revenue": 2, "spins_per_player": 3,
                           "rewards_usd_per_player": 4, "rewards_pct_of_revenue": 2})

    return {
        "daily_by_status": d,
        "players": pivot("players", "playerid", "nunique"),
        "spins": pivot("spins", "playerid", "size"),
        "rewards_usd": pivot("rewards_usd", "bettycoinreward", "sum"),
        "daily_totals": totals,
    }


def daily_wheel_structure(wheel):
    w = add_week_fields(wheel)
    order = w.drop_duplicates("status").sort_values("rank")["status"].tolist()
    prizes, freq = [], []
    for status in order:
        values = w.loc[w["status"] == status, "bettycoinreward"]
        counts = values.value_counts().sort_index()
        prizes.append({"status": status, "spins": len(values), "segments_seen": len(counts),
                       "prizes_in_coins": ", ".join(f"{v:,}" for v in counts.index),
                       "average_usd": round(values.mean() / COINS, 3)})
    ranked = w.groupby("status")["bettycoinreward"].rank(method="dense")
    freq = ranked.value_counts(normalize=True).sort_index()
    freq = pd.DataFrame({"prize_rank": freq.index.astype(int), "observed_pct": (100 * freq.values).round(3)})
    return pd.DataFrame(prizes), freq


# ---------------------------------------------------------------------------
# 3. Sunday Wheel
# ---------------------------------------------------------------------------
def tidy(x):
    """Round to 3 significant figures, in steps of at least 5 coins (never below 5)."""
    step = np.maximum(5, 10.0 ** (np.floor(np.log10(x)) - 2))
    return np.maximum(5, np.round(x / step) * step).astype(int)


class SundayWheel:
    """Builds the 70 wheels from one week of data."""

    def __init__(self, wheel, revenue, target=DEFAULT_TARGET, multipliers=DEFAULT_M):
        w = add_week_fields(wheel)
        self.target = target
        self.M = np.array(multipliers, dtype=float)
        self.statuses = w.drop_duplicates("status").sort_values("rank")["status"].tolist()
        self.R = revenue["playerrevenue"].sum()
        if self.R <= 0:
            raise ValueError("Net revenue for this week is not positive, so no budget can be set.")
        self.budget = target * self.R
        self.days_spun = w[w["weekday"] <= 5].groupby("playerid")["date"].nunique()
        sunday = w[w["weekday"] == 6]
        if sunday.empty:
            raise ValueError("The selected week has no Sunday spins.")
        self.players = self._player_table(sunday.sort_values("rank"))
        self.N = self.count_cells(self.players)
        everyone = w.sort_values(["date", "rank"])
        self.everyone = self._player_table(everyone)
        self.base = w.groupby("status")["bettycoinreward"].apply(
            lambda s: np.sort(s.unique())[min(1, s.nunique() - 1)]).reindex(self.statuses)
        self.daily_ev = w.groupby("status")["bettycoinreward"].mean().reindex(self.statuses) / COINS
        self.weights = np.outer(self.base.to_numpy(), self.M)
        self.c = self.solve_c(self.N, self.R)
        self.EV = self._frame(self.c * self.weights)
        self.prizes = self.fit_prizes(self.N, self.R)
        self.EV_final = self.ev_table(self.prizes)
        self.cost_cells = self.N * self.EV_final
        self.cost = self.cost_cells.to_numpy().sum()

    def _frame(self, values):
        return pd.DataFrame(values, index=self.statuses, columns=DAYS)

    def _player_table(self, rows):
        p = rows.drop_duplicates("playerid", keep="last").set_index("playerid")[["status"]]
        p["k"] = self.days_spun.reindex(p.index).fillna(0).clip(upper=6).astype(int)
        return p

    def count_cells(self, players):
        return pd.crosstab(players["status"], players["k"]).reindex(
            index=self.statuses, columns=DAYS, fill_value=0)

    def solve_c(self, N, revenue_total):
        return self.target * revenue_total / (np.asarray(N) * self.weights).sum()

    def build_prizes(self, ev_dollars):
        base = np.asarray(ev_dollars) * COINS / (PROB @ MULT)
        return tidy(base[:, :, None] * MULT)

    def ev_table(self, prizes):
        return self._frame(prizes @ PROB / COINS)

    def fit_prizes(self, N, revenue_total):
        """Fine-tune the scale (within 0.5%) so the ROUNDED cost is as close to target as possible."""
        n = np.asarray(N)
        ev0 = self.solve_c(n, revenue_total) * self.weights

        def gap(f):
            cost = (n * (self.build_prizes(ev0 * f) @ PROB / COINS)).sum()
            return abs(cost - self.target * revenue_total)

        best = min(np.linspace(0.995, 1.005, 1001), key=gap)
        return self.build_prizes(ev0 * best)

    def monotonic(self):
        return {
            "Every segment wins something": bool((self.prizes > 0).all()),
            "Higher status never pays less": bool((np.diff(self.prizes, axis=0) >= 0).all()),
            "More days never pays less": bool((np.diff(self.prizes, axis=1) >= 0).all()),
        }

    def prize_table(self):
        rows = [[s, k, *self.prizes[i, k], round(self.EV_final.loc[s, k], 4), self.N.loc[s, k]]
                for i, s in enumerate(self.statuses) for k in DAYS]
        return pd.DataFrame(rows, columns=["status", "days_spun", *SEGMENTS, "ev_usd", "players"])

    def simulate_luck(self, weeks=10_000, seed=42):
        rng = np.random.default_rng(seed)
        n_flat = self.N.to_numpy().reshape(-1)
        prize_flat = self.prizes.reshape(len(n_flat), 10) / COINS
        total, jackpots = np.zeros(weeks), np.zeros(weeks)
        for cell, n in enumerate(n_flat):
            hits = rng.multinomial(n, PROB, size=weeks)
            total += hits @ prize_flat[cell]
            jackpots += hits[:, -1]
        return total, jackpots

    def stress_tests(self):
        N, R = self.N, self.R
        N_all = self.count_cells(self.everyone)
        N_plus = self.count_cells(self.players.assign(k=(self.players["k"] + 1).clip(upper=6)))
        scenarios = {
            "Base case": (N, R), "Turnout -20%": (N * 0.8, R), "Turnout +20%": (N * 1.2, R),
            "Every weekly spinner attends": (N_all, R), "One extra day played": (N_plus, R),
            "Revenue -10%": (N, R * 0.9), "Revenue -20%": (N, R * 0.8),
            "Revenue -30%": (N, R * 0.7), "All attend and revenue -20%": (N_all, R * 0.8),
        }
        rows = []
        for name, (n, rev) in scenarios.items():
            fixed = (n * self.EV_final).to_numpy().sum()
            reset = (n * self.ev_table(self.fit_prizes(n, rev))).to_numpy().sum()
            rows.append([name, round(n.to_numpy().sum()), round(rev), round(fixed),
                         f"{fixed / rev:.2%}", f"{reset / rev:.2%}"])
        return pd.DataFrame(rows, columns=["scenario", "players", "revenue", "cost_fixed_prizes",
                                           "share_fixed", "share_if_c_reset"])

    def experience(self):
        median_seg = int(np.searchsorted(PROB.cumsum(), 0.5))
        rows = []
        for i, s in enumerate(self.statuses):
            for k in DAYS:
                p = self.prizes[i, k]
                rows.append([s, k, p[0], p[median_seg], p[-1], round(self.EV_final.loc[s, k], 2),
                             round(self.EV_final.loc[s, k] / self.daily_ev[s], 1)])
        return pd.DataFrame(rows, columns=["status", "days_spun", "min_coins", "median_coins",
                                           "top_coins", "ev_usd", "x_observed_daily_wheel"])

    def player_view(self, status, k):
        i = self.statuses.index(status)
        view = pd.DataFrame({"segment": SEGMENTS, "chance_pct": (PROB * 100).round(2),
                             f"coins_with_{k}_days": self.prizes[i, k]})
        uplift = None
        if k < 6:
            view[f"coins_with_{k + 1}_days"] = self.prizes[i, k + 1]
            uplift = self.EV_final.loc[status, k + 1] / self.EV_final.loc[status, k] - 1
        return view, uplift

    def test_real_weeks(self, wheel, revenue):
        w = add_week_fields(wheel)
        wheel_week, revenue_week = week_start(w["date"]), week_start(revenue["date"])
        rows, skipped, unknown = [], [], 0
        for start, wk in w.groupby(wheel_week):
            rev = revenue[revenue_week == start]
            if wk["date"].nunique() < 7 or rev["date"].nunique() < 7:
                skipped.append(f"{start:%d %b %Y}")
                continue
            p = (wk[wk["weekday"] == 6].sort_values("rank")
                 .drop_duplicates("playerid", keep="last").set_index("playerid")[["status"]])
            p["k"] = (wk[wk["weekday"] <= 5].groupby("playerid")["date"].nunique()
                      .reindex(p.index).fillna(0).astype(int))
            unknown += int((~p["status"].isin(self.statuses)).sum())
            total = rev["playerrevenue"].sum()
            cost = (self.count_cells(p) * self.EV_final).to_numpy().sum()
            rows.append([f"{start:%d %b %Y}", len(p), round(total), round(cost), f"{cost / total:.4%}"])
        return pd.DataFrame(rows, columns=["week_starting", "sunday_players", "revenue",
                                           "expected_cost", "share"]), skipped, unknown

    def resampled_weeks(self, wheel, revenue, weeks=10_000, seed=2026):
        """Redraw players (with replacement) from the design week, then spin the wheels."""
        ids = np.union1d(wheel["playerid"].unique(), revenue["playerid"].unique())
        player_rev = revenue.groupby("playerid")["playerrevenue"].sum().reindex(ids).fillna(0).to_numpy()
        n_cells = len(self.statuses) * 7
        cell = self.players["status"].map(self.statuses.index) * 7 + self.players["k"]
        player_cell = cell.reindex(ids).fillna(n_cells).astype(int).to_numpy()
        prize_flat = self.prizes.reshape(n_cells, 10) / COINS
        ev_flat = self.EV_final.to_numpy().reshape(-1)
        rng = np.random.default_rng(seed)
        rev, cost, expected = np.zeros(weeks), np.zeros(weeks), np.zeros(weeks)
        for w in range(weeks):
            pick = rng.integers(0, len(ids), len(ids))
            counts = np.bincount(player_cell[pick], minlength=n_cells + 1)[:n_cells]
            hits = rng.multinomial(counts, PROB)
            rev[w] = player_rev[pick].sum()
            cost[w] = (hits * prize_flat).sum()
            expected[w] = counts @ ev_flat
        return rev, cost, expected

    def reset_comparison(self, rev, cost, expected):
        factor = (trailing_mean(rev) / self.R) / (trailing_mean(expected) / self.cost)
        fixed = cost[4:] / rev[4:]
        reset = cost[4:] * factor / rev[4:]
        return pd.DataFrame({"fixed prizes": describe(fixed), "reset weekly": describe(reset)})

    def trend_what_if(self, weekly_fall=0.02, weeks=12):
        path = self.R * np.concatenate([np.ones(4), (1 - weekly_fall) ** np.arange(1, weeks + 1)])
        now = path[4:]
        table = pd.DataFrame({"week": range(1, weeks + 1), "revenue": now.round(),
                              "fixed_share": self.cost / now,
                              "reset_share": self.cost * (trailing_mean(path) / self.R) / now})
        fixed_total = self.cost * weeks / now.sum()
        reset_total = (table["reset_share"] * now).sum() / now.sum()
        return table, fixed_total, reset_total


def trailing_mean(x, n=4):
    """Mean of the n values before each position, from position n onwards."""
    c = np.concatenate([[0], np.cumsum(x)])
    return (c[n:-1] - c[:-n - 1]) / n


def describe(share):
    q = np.percentile(share, [1, 5, 50, 95, 99])
    return {"lowest": share.min(), "p1": q[0], "p5": q[1], "median": q[2], "p95": q[3],
            "p99": q[4], "highest": share.max()}


# ---------------------------------------------------------------------------
# 4. Grid game
# ---------------------------------------------------------------------------
def p_at_least(K, n, t):
    return sum(comb(K, x) * comb(50 - K, n - x) for x in range(t, min(K, n) + 1)) / comb(50, n)


def expected_value(counts, days=7):
    return sum(int(prize) * p_at_least(K, 4 * days, int(t)) for K, t, prize in zip(counts, NEED, PRIZE))


def search_all_sets():
    """EV and early win chances for every possible 50-symbol set."""
    choose = np.array([[float(comb(n, k)) for k in range(51)] for n in range(51)])
    mixes = np.array([(s, t, z, 50 - s - t - z)
                      for s in range(51) for t in range(51 - s) for z in range(51 - s - t)])
    S, T, Z, O = mixes.T
    table = pd.DataFrame(mixes, columns=["squares", "triangles", "stars", "circles"])

    def tail(K, t, n=28):
        return sum(choose[K, x] * choose[50 - K, n - x] for x in range(t, n + 1)) / choose[50, n]

    table["p_square"], table["p_triangle"], table["p_star"] = tail(S, 3), tail(T, 4), tail(Z, 7)
    table["ev"] = table[["p_square", "p_triangle", "p_star"]].to_numpy() @ PRIZE
    for d in (1, 3, 7):
        n, none = 4 * d, 0
        for x in range(3):
            for y in range(4):
                for z in range(7):
                    if n - x - y - z >= 0:
                        none = none + choose[S, x] * choose[T, y] * choose[Z, z] * choose[O, n - x - y - z]
        table[f"win_by_day{d}"] = 1 - none / choose[50, n]
    return table


def shortlist(search, target, day1_cap=0.04):
    tol = 0.10 if target < 1 else 0.025
    q = search[(search["ev"] - target).abs() <= target * tol]
    for col, need in zip(["squares", "triangles", "stars"], NEED):
        q = q[(q[col] == 0) | (q[col] >= need)]
    if target >= 1:
        q = q[(q[["squares", "triangles", "stars"]].to_numpy() >= NEED).all(axis=1)]
        q = q[(q["p_square"] >= q["p_triangle"]) & (q["p_triangle"] >= q["p_star"])]
    q = q[q["win_by_day1"] <= day1_cap]
    return q.sort_values("win_by_day3", ascending=False)


def sensitivity_table(search, caps=(0.03, 0.04, 0.05)):
    out = {}
    for cap in caps:
        column = {}
        for name, target in TARGETS.items():
            q = shortlist(search, target, cap)
            column[name] = "-" if q.empty else " / ".join(
                str(int(v)) for v in q.iloc[0][["squares", "triangles", "stars"]])
        out[f"day-1 limit {cap:.0%}"] = column
    return pd.DataFrame(out)


def worked_example(K, n=28, need=3):
    total = comb(50, n)
    ways = {x: comb(K, x) * comb(50 - K, n - x) for x in range(need, min(K, n) + 1)}
    rows = [[x, f"C({K},{x}) x C({50 - K},{n - x})", f"{v:,}", f"{v / total:.4%}"] for x, v in ways.items()]
    table = pd.DataFrame(rows, columns=["squares_found", "formula", "ways", "chance"])
    return table, sum(ways.values()) / total


def states(c, n):
    """Every possible (squares, triangles, stars) found after n picks, with its probability."""
    s, t, z = c
    o = 50 - s - t - z
    total = comb(50, n)
    for x in range(min(s, n) + 1):
        for y in range(min(t, n - x) + 1):
            for w in range(min(z, n - x - y) + 1):
                rest = n - x - y - w
                if rest <= o:
                    yield (x, y, w), comb(s, x) * comb(t, y) * comb(z, w) * comb(o, rest) / total


def working_table(sets):
    rows = []
    for name, c in sets.items():
        for symbol, K, t, prize in zip(["Square", "Triangle", "Star"], c, NEED, PRIZE):
            p = p_at_least(K, 28, int(t))
            rows.append([name, symbol, K, f"{t} to win", f"${prize}", f"{p:.4%}", round(prize * p, 4)])
        rows.append([name, "Circle", 50 - sum(c), "-", "$0", "-", 0.0])
        rows.append([name, "TOTAL", 50, "", "", "", round(expected_value(c), 4)])
    return pd.DataFrame(rows, columns=["set", "symbol", "in_grid", "need", "prize", "chance",
                                       "ev_contribution"])


def daily_hooks(c):
    """Per day: chance a prize can still be won, and chance a new prize is completed."""
    can_still, new_prize = [], []
    for d in range(1, 8):
        n = 4 * (d - 1)
        alive = lands = 0.0
        for found, p in states(c, n):
            open_tiers = [i for i in range(3) if found[i] < NEED[i] <= c[i] and NEED[i] - found[i] <= 28 - n]
            if not open_tiers:
                continue
            alive += p
            left = [c[i] - found[i] for i in range(3)]
            circles = 50 - n - sum(left)
            miss = 0
            for a in range(min(left[0], 4) + 1):
                for b in range(min(left[1], 4 - a) + 1):
                    for e in range(min(left[2], 4 - a - b) + 1):
                        r = 4 - a - b - e
                        if r <= circles and all((a, b, e)[i] < NEED[i] - found[i] for i in open_tiers):
                            miss += comb(left[0], a) * comb(left[1], b) * comb(left[2], e) * comb(circles, r)
            lands += p * (1 - miss / comb(50 - n, 4))
        can_still.append(alive)
        new_prize.append(lands)
    return can_still, new_prize


def grid_experience(sets):
    days = pd.Index(range(1, 8), name="day")
    payout, win_by, still, new, summary = {}, {}, {}, {}, []
    for name, c in sets.items():
        totals, near = {}, 0.0
        for found, p in states(c, 28):
            paid = int(((np.array(found) >= NEED) * PRIZE).sum())
            totals[paid] = totals.get(paid, 0) + p
            if any(c[i] >= NEED[i] and found[i] == NEED[i] - 1 for i in range(3)):
                near += p
        payout[name] = totals
        win_by[name] = [1 - sum(p for f, p in states(c, 4 * d) if not (np.array(f) >= NEED).any())
                        for d in range(1, 8)]
        still[name], new[name] = daily_hooks(c)
        ev, p25 = expected_value(c), p_at_least(c[2], 28, 7)
        summary.append([name, f"{c[0]} / {c[1]} / {c[2]} / {50 - sum(c)}", round(ev, 2),
                        f"{win_by[name][2]:.1%}", f"{win_by[name][6]:.1%}", f"{near:.1%}",
                        f"{p25:.1%}", f"{25 * p25 / ev:.0%}" if ev else "-"])
    dist = pd.DataFrame(payout).fillna(0).sort_index()
    dist.index = [f"${v}" for v in dist.index]
    win_by = pd.DataFrame(win_by, index=days)
    return {
        "summary": pd.DataFrame(summary, columns=["set", "sq/tri/star/circle", "ev_7_days", "win_by_day3",
                                                  "win_by_day7", "missed_by_one", "star_chance",
                                                  "ev_from_star"]),
        "payout": dist * 100,
        "win_by_day": win_by * 100,
        "first_win": win_by.diff().fillna(win_by) * 100,
        "can_still": pd.DataFrame(still, index=days) * 100,
        "new_prize": pd.DataFrame(new, index=days) * 100,
    }


def bonus_table(sets):
    return pd.DataFrame({name: [expected_value(c, d) for d in range(1, 8)] for name, c in sets.items()},
                        index=pd.Index(range(1, 8), name="days_played"))


def sample_week(c, seed=7):
    """One random grid played for seven days: daily log and a 5 x 10 picture."""
    rng = np.random.default_rng(seed)
    grid = rng.permutation(["S"] * c[0] + ["T"] * c[1] + ["*"] * c[2] + ["o"] * (50 - sum(c)))
    order = rng.permutation(50)
    won, log = set(), []
    for d in range(1, 8):
        opened = grid[order[:4 * d]]
        found = [int((opened == k).sum()) for k in ["S", "T", "*"]]
        new = [f"${PRIZE[i]}" for i in range(3) if found[i] >= NEED[i] and i not in won]
        won |= {i for i in range(3) if found[i] >= NEED[i]}
        log.append([d, f"{found[0]}/3", f"{found[1]}/4", f"{found[2]}/7", ", ".join(new)])
    log = pd.DataFrame(log, columns=["day", "squares", "triangles", "stars", "new_win"])
    cells = [None] * 50
    for pos, cell in enumerate(order[:28]):
        cells[cell] = (str(grid[cell]), pos // 4 + 1)
    return log, cells


def simulate_grid(sets, sims=500_000, seed=2026, chunk=100_000):
    rng = np.random.default_rng(seed)
    rows = []
    for name, c in sets.items():
        grid = np.repeat(np.array([0, 1, 2, 3], dtype=np.int8), [*c, 50 - sum(c)])
        total, total_sq, done = np.zeros(7), np.zeros(7), 0
        while done < sims:
            size = min(chunk, sims - done)
            weeks = rng.permuted(np.tile(grid, (size, 1)), axis=1)[:, :28]
            pay = np.zeros((size, 7))
            for i in range(3):
                found = np.cumsum(weeks == i, axis=1, dtype=np.int16)[:, 3::4]
                pay += (found >= NEED[i]) * PRIZE[i]
            total += pay.sum(axis=0)
            total_sq += (pay ** 2).sum(axis=0)
            done += size
        mean = total / sims
        se = np.sqrt(np.maximum(total_sq / sims - mean ** 2, 0) / sims)
        exact = np.array([expected_value(c, d) for d in range(1, 8)])
        rows.append([name, round(exact[-1], 4), round(mean[-1], 4), round(4 * se[-1], 4),
                     bool(np.all(np.abs(mean - exact) <= 4 * se + 0.001))])
    return pd.DataFrame(rows, columns=["set", "exact_ev_7d", "simulated_ev_7d", "allowed_error",
                                       "all_days_agree"])
