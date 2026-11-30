"""Betty rewards economy: Streamlit app.  Run with:  python -m streamlit run app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analytics as an

st.set_page_config(page_title="Betty Rewards Economy", layout="wide")

DEFAULT_FOLDER = str(Path(__file__).parent)
PAGES = ["1. Data confirmation", "2. Wheel revenue proof", "3. Sunday Wheel test", "4. Grid game"]
FILE_STEMS = {"wheel": ["Wheel of Spins", "Wheel_of_Spins"], "revenue": ["Player Revenue", "Player_Revenue"]}
GITHUB_FILES = {
    "wheel": ("Wheel of Spins.csv", "https://raw.githubusercontent.com/damiandamianov777-ai/betty_streamlit_app/main/Wheel%20of%20Spins.csv"),
    "revenue": ("Player Revenue.csv", "https://raw.githubusercontent.com/damiandamianov777-ai/betty_streamlit_app/main/Player%20Revenue.csv"),
}


# ---------------------------------------------------------------------------
# Cached work. Arguments starting with "_" are not hashed; "key" identifies the data.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading file...")
def load_path(path, modified, kind):
    columns = an.WHEEL_COLUMNS if kind == "wheel" else an.REVENUE_COLUMNS
    return an.clean(an.read_table(path, Path(path).name), columns, kind.title())


@st.cache_data(show_spinner="Reading file from GitHub...", ttl=3600)
def load_github(url, filename, kind):
    columns = an.WHEEL_COLUMNS if kind == "wheel" else an.REVENUE_COLUMNS
    return an.clean(an.read_table(url, filename), columns, kind.title())


@st.cache_data(show_spinner="Reading file...")
def load_upload(file, kind):
    columns = an.WHEEL_COLUMNS if kind == "wheel" else an.REVENUE_COLUMNS
    file.seek(0)
    return an.clean(an.read_table(file, file.name), columns, kind.title())


@st.cache_data(show_spinner="Checking the data...")
def cached_confirmation(key, _wheel, _revenue):
    return (an.summary_checks(_wheel, _revenue), an.quality_checks(_wheel, _revenue),
            *an.behaviour(_wheel, _revenue))


@st.cache_data(show_spinner="Building daily spins and rewards...")
def cached_daily_spins(key, _wheel, _revenue):
    return an.daily_spins_rewards(_wheel, _revenue)


@st.cache_data(show_spinner="Proving revenue figures...")
def cached_proof(key, _wheel, _revenue):
    return an.revenue_proof(_wheel, _revenue), an.daily_wheel_structure(_wheel)


@st.cache_resource(show_spinner="Building the 70 wheels...", max_entries=5)
def cached_model(key, week, target, multipliers, _wheel, _revenue):
    return an.SundayWheel(_wheel, _revenue, target, multipliers)


@st.cache_data(show_spinner="Running stress tests...")
def cached_stress(model_key, _model):
    return _model.stress_tests()


@st.cache_data(show_spinner="Simulating wheel spins...")
def cached_luck(model_key, weeks, _model):
    return _model.simulate_luck(weeks)


@st.cache_data(show_spinner="Simulating weeks (this can take a little while)...")
def cached_resample(model_key, weeks, _model, _wheel, _revenue):
    return _model.resampled_weeks(_wheel, _revenue, weeks)


@st.cache_data(show_spinner="Searching every symbol set...")
def cached_search():
    return an.search_all_sets()


@st.cache_data(show_spinner="Calculating player experience...")
def cached_experience(sets):
    return an.grid_experience(dict(sets))


@st.cache_data(show_spinner="Simulating grid weeks...")
def cached_grid_sim(sets, sims):
    return an.simulate_grid(dict(sets), sims)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def table(df, index=False):
    st.dataframe(df, hide_index=not index)


def show_checks(df, title):
    st.subheader(title)
    passed, total = int(df["Match"].sum()), len(df)
    if passed == total:
        st.success(f"{passed} of {total} checks passed")
    else:
        st.error(f"{passed} of {total} checks passed. The claimed values describe the week of 21-27 July 2025.")
    table(df.drop(columns="Claimed", errors="ignore"))


DAILY_KPIS = {
    "Players": "players",
    "Spins": "spins",
    "Rewards ($)": "rewards_usd",
    "Net revenue ($)": "net_revenue",
    "Revenue players": "revenue_players",
    "Spins per player": "spins_per_player",
    "Reward ($) per player": "rewards_usd_per_player",
    "Rewards (% of revenue)": "rewards_pct_of_revenue",
    "Betty Coins awarded": "coins",
}


def daily_kpi_charts(totals):
    """One line chart per selected KPI: the KPIs have very different scales, so they
    don't share an axis (a shared axis flattens the small ones into a line at zero)."""
    chosen = st.multiselect("KPIs to display", list(DAILY_KPIS),
                            default=["Players", "Spins", "Rewards ($)", "Rewards (% of revenue)"],
                            key="daily_totals_kpis")
    if not chosen:
        st.info("Select at least one KPI to display the daily time series.")
    data = totals.assign(date=pd.to_datetime(totals["date"]))
    cols = st.columns(2)
    for i, label in enumerate(chosen):
        column = DAILY_KPIS[label]
        chart = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%a %d %b", tickCount="day")),
            # y fitted to the data (not from zero) so day-to-day changes are visible
            y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(zero=False, nice=True)),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%a %d %b %Y"),
                     alt.Tooltip(f"{column}:Q", title=label, format=",.4~f")],
        ).properties(height=240)
        with cols[i % 2]:
            st.markdown(f"**{label}**")
            st.altair_chart(chart, use_container_width=True)
    with st.expander("Show table"):
        table(totals)


STATUS_KPIS = {**{k: v for k, v in DAILY_KPIS.items()}, "Spinner share of revenue players (%)": "spinner_share_pct"}


def status_kpi_charts(detail):
    """Day x status detail as time series: one chart per selected KPI, one line per status.
    Statuses share an axis within a chart (same units); KPIs never share one."""
    statuses = an.status_order(detail["status"])
    left, right = st.columns([2, 3])
    chosen = left.multiselect("KPIs to display", list(STATUS_KPIS), default=["Players"],
                              key="status_kpis")
    picked = right.multiselect("Statuses", statuses, default=statuses, key="status_filter")
    if not chosen or not picked:
        st.info("Select at least one KPI and one status to display the time series.")
    data = detail[detail["status"].isin(picked)].copy()
    data["date"] = pd.to_datetime(data["date"])
    # colour follows the status (fixed domain), so filtering never repaints the others
    colour = alt.Color("status:N", title="Status",
                       scale=alt.Scale(domain=statuses, scheme="tableau10"),
                       sort=statuses, legend=alt.Legend(orient="right"))
    for label in chosen:
        column = STATUS_KPIS[label]
        hover = alt.selection_point(fields=["status"], on="pointerover", clear="pointerout")
        chart = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=50), strokeWidth=2).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%a %d %b", tickCount="day")),
            y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(zero=False, nice=True)),
            color=colour,
            opacity=alt.condition(hover, alt.value(1), alt.value(0.25)),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%a %d %b %Y"),
                     alt.Tooltip("status:N", title="Status"),
                     alt.Tooltip(f"{column}:Q", title=label, format=",.4~f")],
        ).add_params(hover).properties(height=320)
        st.markdown(f"**{label} by status**")
        st.altair_chart(chart, use_container_width=True)
    with st.expander("Show table"):
        table(data.assign(date=data["date"].dt.strftime("%Y-%m-%d")))


def percent(df, digits=3):
    return df.apply(lambda col: col.map(lambda v: f"{v:.{digits}%}"))


def find_default(folder, kind):
    for base in (Path(folder), Path(__file__).parent):
        for stem in FILE_STEMS[kind]:
            for ext in (".csv", ".ods", ".xlsx"):
                path = base / f"{stem}{ext}"
                if path.is_file():
                    return path
    return None


def load_data():
    """Sidebar controls. Returns (wheel, revenue, key) or None."""
    st.sidebar.header("Data")
    uploads = {
        "wheel": st.sidebar.file_uploader("Wheel Spins file", type=["csv", "ods", "xlsx"]),
        "revenue": st.sidebar.file_uploader("Player Revenue file", type=["csv", "ods", "xlsx"]),
    }
    folder = st.sidebar.text_input("Local fallback folder (used if GitHub is unavailable)", DEFAULT_FOLDER)
    frames, key = {}, []
    try:
        for kind, upload in uploads.items():
            if upload is not None:
                frames[kind] = load_upload(upload, kind)
                key.append((upload.name, upload.size, getattr(upload, "file_id", "")))
            else:
                filename, url = GITHUB_FILES[kind]
                try:
                    frames[kind] = load_github(url, filename, kind)
                    key.append(("github", url))
                except Exception as github_error:
                    path = find_default(folder, kind)
                    if path is None:
                        raise FileNotFoundError(
                            f"{filename} could not be loaded from GitHub. Add it to the repository or upload it in the sidebar."
                        ) from github_error
                    modified = path.stat().st_mtime
                    frames[kind] = load_path(str(path), modified, kind)
                    key.append((str(path), modified))
            st.sidebar.caption(f"{kind.title()}: {len(frames[kind]):,} rows loaded")
    except Exception as error:  # show any file problem to the user
        st.sidebar.error(f"Could not read the data: {error}")
        return None
    return frames["wheel"], frames["revenue"], str(key)


# ---------------------------------------------------------------------------
# Page 1
# ---------------------------------------------------------------------------
def page_confirmation(wheel, revenue, key):
    st.title("Data confirmation")
    summary, quality, behaviour_table, behaviour_checks = cached_confirmation(key, wheel, revenue)

    cols = st.columns(4)
    cols[0].metric("Wheel spins", f"{len(wheel):,}")
    cols[1].metric("Revenue rows", f"{len(revenue):,}")
    cols[2].metric("Wheel players", f"{wheel['playerid'].nunique():,}")
    cols[3].metric("Revenue players", f"{revenue['playerid'].nunique():,}")
    st.caption(f"Wheel dates {wheel['date'].min():%d %b %Y} to {wheel['date'].max():%d %b %Y}. "
               f"Revenue dates {revenue['date'].min():%d %b %Y} to {revenue['date'].max():%d %b %Y}.")

    tab1, tab2, tab3, tab4 = st.tabs(["Summary", "Quality checks", "Player behaviour", "Preview"])
    with tab1:
        show_checks(summary, "Rows, players and fields")
        st.subheader("Missing values and duplicates")
        info = pd.DataFrame([
            [name, int(df.isna().sum().sum()), int(df.duplicated().sum())]
            for name, df in (("Wheel Spins", wheel), ("Player Revenue", revenue))],
            columns=["file", "missing_values", "exact_duplicate_rows"])
        table(info)
    with tab2:
        show_checks(quality, "Quality checks to resolve before modelling")
        st.subheader("Suggested handling")
        table(pd.DataFrame([
            ["Two spins in a day", "Count it as one day played"],
            ["Status differs or changes", "Use status at the Sunday spin, highest if there are two"],
            ["Negative and zero revenue", "Keep them: the budget uses net revenue"],
            ["Concentrated revenue", "Keep high-value players and stress test their revenue"],
            ["Missing status", "Keep the revenue in the total"],
            ["Spin with no revenue row", "Keep the spin and treat that day's revenue as zero"],
        ], columns=["issue", "handling"]))
    with tab3:
        shown = behaviour_table.copy()
        shown["players"] = shown["players"].map("{:,}".format)
        shown["sunday_share"] = shown["sunday_share"].map("{:.0%}".format)
        shown["avg_revenue"] = shown["avg_revenue"].map("${:,.0f}".format)
        shown["median_revenue"] = shown["median_revenue"].map("${:,.2f}".format)
        table(shown, index=True)
        left, right = st.columns(2)
        left.caption("Share who also spun on Sunday (%)")
        left.bar_chart(behaviour_table["sunday_share"] * 100)
        right.caption("Average weekly net revenue per player")
        right.bar_chart(behaviour_table["avg_revenue"])
        st.info("This is an association from the data. Status affects it, so it does not show that spinning causes spend.")
        show_checks(behaviour_checks, "Claimed vs calculated")
    with tab4:
        st.write("Wheel Spins")
        table(wheel.head(50))
        st.write("Player Revenue")
        table(revenue.head(50))

        st.subheader("N: Daily spins / rewards, players per status per day")
        st.caption("Each spin counts under the status it was spun with. Totals count each player once, "
                   "so they can be lower than the sum of the statuses. Rewards use 10,000 Betty Coins = $1. "
                   "Rewards as % of revenue is blank where net revenue was zero or negative.")
        daily = cached_daily_spins(key, wheel, revenue)
        views = st.tabs(["Players", "Spins", "Rewards ($)", "Daily totals", "Day x status detail"])
        with views[0]:
            table(daily["players"], index=True)
        with views[1]:
            table(daily["spins"], index=True)
        with views[2]:
            table(daily["rewards_usd"], index=True)
        with views[3]:
            daily_kpi_charts(daily["daily_totals"])
        with views[4]:
            status_kpi_charts(daily["daily_by_status"])
        st.download_button("Download day x status detail (CSV)",
                           daily["daily_by_status"].to_csv(index=False),
                           "daily_spins_rewards_by_status.csv", "text/csv")


# ---------------------------------------------------------------------------
# Page 2
# ---------------------------------------------------------------------------
def page_revenue(wheel, revenue, key):
    st.title("Wheel revenue proof")
    proof, (structure, frequency) = cached_proof(key, wheel, revenue)
    st.markdown("Assumptions: **10,000 Betty Coins = \\$1**, revenue is in US dollars, "
                "and revenue is **net** (negative rows included).")
    cols = st.columns(4)
    cols[0].metric("Net revenue", f"${proof['net']:,.0f}")
    cols[1].metric("Daily Wheel awarded", f"${proof['awarded']:,.0f}")
    cols[2].metric("Awarded / revenue", f"{proof['share']:.2%}")
    cols[3].metric("2% Sunday budget", f"${proof['budget']:,.0f}")

    show_checks(proof["checks"], "Claimed vs calculated")

    st.subheader("Working")
    table(pd.DataFrame([
        ["Total Betty Coins", f"{proof['coins']:,}"],
        ["Awarded = coins / 10,000", f"${proof['awarded']:,.2f}"],
        ["Positive revenue", f"${proof['positive']:,.2f}"],
        ["Negative revenue", f"-${abs(proof['negative']):,.2f}"],
        ["Net revenue", f"${proof['net']:,.2f}"],
        ["Awarded / net revenue", f"{proof['share']:.4%}"],
        ["2% of net revenue", f"${proof['budget']:,.2f}"],
        ["Sunday players", f"{proof['sunday_players']:,}"],
        ["Average per Sunday spin", f"${proof['avg_spin']:,.2f}"],
    ], columns=["step", "value"]))

    st.subheader("Daily cross-check")
    daily = proof["daily"]
    table(daily.round(2), index=True)
    ok = (daily["spins"].sum() == len(wheel)
          and np.isclose(daily["awarded_usd"].sum(), proof["awarded"])
          and np.isclose(daily["net_revenue"].sum(), proof["net"]))
    if ok:
        st.success("Daily figures add back to the totals")
    else:
        st.error("Daily figures do not add back to the totals")
    st.caption("Daily Wheel cost as a share of revenue (%)")
    st.bar_chart(daily["awarded_share_pct"])

    with st.expander("Daily Wheel structure (observed)"):
        table(structure)
        table(frequency)
        st.caption("Frequencies are estimates from observed spins, not official odds.")


# ---------------------------------------------------------------------------
# Page 3
# ---------------------------------------------------------------------------
def page_sunday(wheel, revenue, key):
    st.title("Sunday Wheel test")
    st.latex(r"EV(s,k)=c\,B(s)\,M(k),\qquad c=\frac{target\times R}{\sum_{s,k}N(s,k)\,B(s)\,M(k)}")

    wheel_weeks = an.week_start(wheel["date"])
    revenue_weeks = an.week_start(revenue["date"])
    weeks = [pd.Timestamp(d) for d in sorted(wheel_weeks.unique())]
    week = weeks[0]
    if len(weeks) > 1:
        week = st.selectbox("Week used to build the prizes", weeks, format_func=lambda d: f"{d:%d %b %Y}")
    design_wheel = wheel[wheel_weeks == week]
    design_revenue = revenue[revenue_weeks == week]

    with st.expander("Design settings (defaults reproduce the submission)"):
        target = st.slider("Target share of weekly revenue (%)", 0.5, 5.0, 2.0, 0.1) / 100
        st.write("Day multipliers M(k), for k = days spun Monday to Saturday")
        cols = st.columns(7)
        multipliers = tuple(
            cols[k].number_input(f"k = {k}", 0.05, 20.0, float(an.DEFAULT_M[k]), 0.05) for k in an.DAYS)
    if any(b <= a for a, b in zip(multipliers, multipliers[1:])):
        st.warning("The multipliers should rise with each day, as the brief requires.")

    try:
        model = cached_model(key, str(week), target, multipliers, design_wheel, design_revenue)
    except ValueError as error:
        st.error(str(error))
        return
    model_key = f"{key}|{week}|{target}|{multipliers}"

    cols = st.columns(4)
    cols[0].metric("Budget", f"${model.budget:,.0f}")
    cols[1].metric("Expected cost", f"${model.cost:,.0f}")
    cols[2].metric("Share of revenue", f"{model.cost / model.R:.4%}")
    cols[3].metric("Sunday players", f"{int(model.N.to_numpy().sum()):,}")

    tabs = st.tabs(["Design", "Prize tables", "Cost proof", "Spin simulation", "Stress tests",
                    "Player experience", "Across weeks"])

    with tabs[0]:
        st.markdown(
            "- One Sunday spin per player who used the Daily Wheel on Sunday, on top of the Daily Wheel.\n"
            "- k counts distinct days, so a second spin on the same day does not count.\n"
            "- B(s) is the 1x prize of each status's Daily Wheel.\n"
            "- If a player shows two statuses on Sunday, the higher one applies.\n"
            "- Segment odds are rounded from observed Daily Wheel results. They are a design choice.")
        st.subheader("Players N(s, k)")
        table(model.N.rename(columns=str), index=True)
        st.subheader("Status base B(s), Betty Coins")
        table(model.base.rename("base_coins").to_frame(), index=True)
        st.subheader(f"EV per spin before rounding (c = {model.c:.10f})")
        table(model.EV.round(2).rename(columns=str), index=True)
        st.subheader("EV per spin after rounding")
        table(model.EV_final.round(2).rename(columns=str), index=True)
        st.caption("EV by days spun, one line per status")
        st.line_chart(model.EV_final.T)

    with tabs[1]:
        for label, passed in model.monotonic().items():
            if passed:
                st.success(label)
            else:
                st.error(f"Failed: {label}")
        prizes = model.prize_table()
        choice = st.selectbox("Status", ["All"] + model.statuses)
        table(prizes if choice == "All" else prizes[prizes["status"] == choice])
        st.download_button("Download all prize tables (CSV)", prizes.to_csv(index=False),
                           "sunday_wheel_prizes.csv", "text/csv")

    with tabs[2]:
        st.markdown("Exact expected cost = players x EV, summed over every status and day level.")
        proof = model.cost_cells.rename(columns=str)
        proof["Total"] = proof.sum(axis=1)
        proof.loc["Total"] = proof.sum()
        table(proof.round(0), index=True)
        st.write(f"Sum of all cells: **\\${model.cost:,.2f}**")
        st.write(f"Target budget: **\\${model.budget:,.2f}**")
        if abs(model.cost / model.R - model.target) < 0.00005:
            st.success(f"Meets the target: {model.cost / model.R:.4%} of revenue")
        else:
            st.error(f"Misses the target: {model.cost / model.R:.4%} of revenue")

    with tabs[3]:
        st.write("Wheel luck only: players and revenue are held fixed.")
        n_weeks = st.select_slider("Simulated weeks", [1000, 5000, 10000, 20000], 10000)
        total, jackpots = cached_luck(model_key, n_weeks, model)
        share = total / model.R
        stats = pd.Series({
            "Expected cost (exact)": model.cost, "Simulated mean": total.mean(),
            "Standard deviation": total.std(), "5th percentile": np.percentile(total, 5),
            "Median": np.median(total), "95th percentile": np.percentile(total, 95),
            "Lowest week": total.min(), "Highest week": total.max()})
        shown = pd.DataFrame({"cost": stats.map("${:,.0f}".format),
                              "share_of_revenue": (stats / model.R).map("{:.3%}".format)})
        table(shown, index=True)
        within = ((share >= model.target - 0.001) & (share <= model.target + 0.001)).mean()
        st.write(f"Weeks within 0.1 points of target: **{within:.1%}**")
        st.write(f"Jackpots per week: average {jackpots.mean():.1f}, "
                 f"range {jackpots.min():.0f} to {jackpots.max():.0f}")
        counts, edges = np.histogram(100 * share, bins=25)
        hist = pd.DataFrame({"share_pct": ((edges[:-1] + edges[1:]) / 2).round(3), "weeks": counts})
        st.bar_chart(hist, x="share_pct", y="weeks")

    with tabs[4]:
        st.write("Prizes stay fixed while turnout, behaviour or revenue change. "
                 "The last column assumes a perfect forecast when c is reset.")
        table(cached_stress(model_key, model))

    with tabs[5]:
        st.markdown("The wheel upgrades after each day played, every segment wins, "
                    "and there is a rare 400x jackpot.")
        left, right = st.columns(2)
        status = left.selectbox("Player status", model.statuses, index=min(6, len(model.statuses) - 1))
        k = right.slider("Days spun Monday to Saturday", 0, 6, 3)
        view, uplift = model.player_view(status, k)
        if uplift is None:
            st.info("This wheel is fully upgraded.")
        else:
            st.info(f"Playing one more day makes this wheel worth {uplift:.0%} more on average.")
        table(view)
        i = model.statuses.index(status)
        prize = model.prizes[i, k] / an.COINS
        cols = st.columns(4)
        cols[0].metric("Minimum", f"${prize[0]:,.2f}")
        cols[1].metric("Median", f"${prize[int(np.searchsorted(an.PROB.cumsum(), 0.5))]:,.2f}")
        cols[2].metric("Average", f"${model.EV_final.loc[status, k]:,.2f}")
        cols[3].metric("Top prize", f"${prize[-1]:,.2f}")
        st.subheader("Odds (same for every wheel)")
        table(pd.DataFrame({"segment": an.SEGMENTS, "chance_pct": (an.PROB * 100).round(2),
                            "one_in": np.round(1 / an.PROB, 1)}))
        st.subheader("All wheels")
        experience = model.experience()
        table(experience)
        st.download_button("Download experience table (CSV)", experience.to_csv(index=False),
                           "sunday_wheel_experience.csv", "text/csv")

    with tabs[6]:
        st.subheader("A. Every real week in the data")
        real, skipped, unknown = model.test_real_weeks(wheel, revenue)
        table(real)
        if unknown:
            st.warning(f"{unknown:,} Sunday players have a status not seen in the design week, "
                       "so their cost is not included.")
        if skipped:
            st.warning("Skipped incomplete weeks: " + ", ".join(skipped))
        if len(real) < 2:
            st.warning("Only one real week is available. It was used to build the prizes, "
                       "so it is not an independent test.")
        st.subheader("B. Simulated weeks")
        st.write("Players are redrawn, with replacement, from the design week. These are not real weeks, "
                 "and the results centre near the target by design.")
        if st.checkbox("Run 10,000 simulated weeks"):
            rev, cost, expected = cached_resample(model_key, 10_000, model, design_wheel, design_revenue)
            share = cost / rev
            table(percent(pd.DataFrame({"cost_share_of_revenue": an.describe(share)})), index=True)
            st.write(f"Total cost / total revenue: **{cost.sum() / rev.sum():.4%}**")
            for width in (0.001, 0.002, 0.0025):
                lo, hi = model.target - width, model.target + width
                st.write(f"Weeks between {lo:.2%} and {hi:.2%}: {((share >= lo) & (share <= hi)).mean():.1%}")
            st.subheader("C1. Fixed prizes vs weekly reset (previous four weeks)")
            table(percent(model.reset_comparison(rev, cost, expected)), index=True)
        st.subheader("C2. What if revenue keeps falling?")
        fall = st.slider("Assumed weekly revenue fall (%)", 0.0, 5.0, 2.0, 0.5) / 100
        trend, fixed_total, reset_total = model.trend_what_if(fall)
        cols = st.columns(2)
        cols[0].metric("12-week share, fixed prizes", f"{fixed_total:.3%}")
        cols[1].metric("12-week share, weekly reset", f"{reset_total:.3%}")
        st.line_chart((trend.set_index("week")[["fixed_share", "reset_share"]] * 100))
        shown = trend.copy()
        for col in ("fixed_share", "reset_share"):
            shown[col] = shown[col].map("{:.2%}".format)
        table(shown)


# ---------------------------------------------------------------------------
# Page 4
# ---------------------------------------------------------------------------
def draw_grid(cells):
    icons = {"S": "&#9632;", "T": "&#9650;", "*": "&#9733;", "o": "&#9679;"}
    colours = {"S": "#2563eb", "T": "#d97706", "*": "#ca8a04", "o": "#9ca3af"}
    boxes = []
    for cell in cells:
        if cell is None:
            inner = "<span style='opacity:.35'>?</span>"
        else:
            symbol, day = cell
            inner = (f"<span style='font-size:24px;color:{colours[symbol]}'>{icons[symbol]}</span>"
                     f"<br><small>day {day}</small>")
        boxes.append("<div style='border:1px solid #8886;border-radius:6px;height:62px;display:flex;"
                     f"align-items:center;justify-content:center;text-align:center'><div>{inner}</div></div>")
    st.markdown("<div style='display:grid;grid-template-columns:repeat(10,1fr);gap:4px;max-width:720px'>"
                + "".join(boxes) + "</div>", unsafe_allow_html=True)


def page_grid():
    st.title("Grid game")
    st.markdown("A 5 x 10 grid, 4 picks a day. 3 squares win \\$1, 4 triangles \\$5, 7 stars \\$25. "
                "**Assumed:** each prize pays once a week, missed picks are lost, and the grid resets on Monday.")
    search = cached_search()
    cap = st.sidebar.slider("Grid game: highest day-1 win chance (%)", 2.0, 8.0, 4.0, 0.5) / 100

    chosen, lists = {}, {}
    for name, target in an.TARGETS.items():
        q = an.shortlist(search, target, cap)
        if q.empty:
            st.error(f"No set meets the rules for set {name}. Raise the day-1 limit.")
            return
        lists[name] = q
        chosen[name] = tuple(int(v) for v in q.iloc[0][["squares", "triangles", "stars"]])
    sets = tuple(chosen.items())
    experience = cached_experience(sets)

    st.subheader("The five pay tables")
    table(experience["summary"])

    tabs = st.tabs(["Method and selection", "Working", "Bonus: days played", "Experience",
                    "Sample week", "Simulation check", "Cost", "Try your own"])

    with tabs[0]:
        st.latex(r"P(X\ge t)=\sum_{x=t}^{\min(K,n)}\frac{\binom{K}{x}\binom{50-K}{n-x}}{\binom{50}{n}},"
                 r"\qquad n=4d")
        st.latex(r"EV(d)=1\cdot P(X_{sq}\ge3)+5\cdot P(X_{tri}\ge4)+25\cdot P(X_{star}\ge7)")
        winnable = search[(search["squares"] >= 3) & (search["triangles"] >= 4) & (search["stars"] >= 7)]
        st.write(f"Sets tested: **{len(search):,}**. Lowest EV with all three prizes winnable: "
                 f"**\\${winnable['ev'].min():.3f}**")
        st.markdown(
            "1. EV within 2.5% of target (10% for the \\$0.50 set).\n"
            "2. A symbol is either winnable or absent.\n"
            "3. Above \\$0.50: all prizes winnable, squares likeliest, then triangles, then stars.\n"
            "4. Day-1 win chance no higher than the limit in the sidebar.\n"
            "5. Among those, the highest chance of a win by day 3.")
        st.subheader("How much does the day-1 limit matter?")
        table(an.sensitivity_table(search), index=True)
        name = st.selectbox("Qualifying sets for", list(an.TARGETS))
        table(lists[name].head(10).round(4))
        st.subheader("Other options near the lowest target")
        rows = []
        for c in [(3, 0, 7), (4, 0, 0), (3, 4, 0), (0, 4, 0), (5, 0, 0)]:
            match = search[(search["squares"] == c[0]) & (search["triangles"] == c[1])
                           & (search["stars"] == c[2])].iloc[0]
            rows.append([*c, 50 - sum(c), round(match["ev"], 3), f"{match['win_by_day7']:.1%}"])
        table(pd.DataFrame(rows, columns=["squares", "triangles", "stars", "circles", "ev", "any_win_by_day7"]))

    with tabs[1]:
        table(an.working_table(chosen))
        st.caption("Chance is for a full week of 28 picks. EV contribution = prize x chance.")
        st.subheader("Worked example: the square prize in set B")
        example, chance = an.worked_example(chosen["B"][0])
        table(example)
        st.write(f"Total chance of at least 3 squares: **{chance:.4%}**, "
                 f"so the square prize adds \\${chance:.4f} to the EV.")

    with tabs[2]:
        bonus = an.bonus_table(chosen)
        shown = bonus.apply(lambda col: col.map(lambda v: "<$0.01" if v < 0.01 else f"${v:,.2f}"))
        table(shown, index=True)
        st.line_chart(bonus)
        st.caption("Share of full-week EV earned (%)")
        table((bonus / bonus.loc[7] * 100).round(1), index=True)

    with tabs[3]:
        st.write("Chance (%) of at least one prize by the end of each day")
        st.line_chart(experience["win_by_day"])
        for title, item, digits in [
                ("Chance (%) of at least one prize by the end of each day", "win_by_day", 1),
                ("Chance (%) the first prize lands on each day", "first_win", 1),
                ("Chance (%) a new prize is completed on each day", "new_prize", 1),
                ("Chance (%) a prize can still be won when the player opens the game", "can_still", 1),
                ("Chance (%) of each total payout after seven days", "payout", 2)]:
            st.subheader(title)
            table(experience[item].round(digits), index=True)
        if abs(cap - 0.04) < 1e-9:
            st.subheader("What each pay table feels like")
            table(pd.DataFrame([
                ["A", "Long shot: most full weeks pay nothing; two prizes only", "Very slow start"],
                ["B", "Suspense: often one symbol short", "Slow start"],
                ["C", "Steady: first wins mostly on days 3 to 5", "Star prize is rare"],
                ["D", "Generous and dependable early wins", "Less new to win late in the week"],
                ["E", "Early small win, then a real chase for the star prize", "Payouts vary widely"],
            ], columns=["set", "experience", "retention_risk"]))
            st.info("Suggested first live test: sets C and E against a no-game control group. "
                    "Probabilities alone cannot show a change in retention.")

    with tabs[4]:
        left, right = st.columns(2)
        name = left.selectbox("Set", list(chosen), index=2)
        seed = right.number_input("Random grid number", 0, 100000, 7)
        day = st.slider("Show the grid up to day", 1, 7, 7)
        log, cells = an.sample_week(chosen[name], int(seed))
        draw_grid([c if c is not None and c[1] <= day else None for c in cells])
        table(log.head(day))
        st.caption("Illustration only: one random grid and pick order.")

    with tabs[5]:
        sims = st.select_slider("Simulated weeks per set", [100_000, 200_000, 500_000], 500_000)
        if st.button("Run simulation"):
            result = cached_grid_sim(sets, sims)
            table(result)
            if result["all_days_agree"].all():
                st.success("Simulation agrees with the exact values for every set and day")
            else:
                st.error("At least one set differs by more than the allowed sampling error")

    with tabs[6]:
        st.write("Borrows days played from the Daily Wheel week of 21-27 July 2025. It assumes the same "
                 "players all play, and all see one set. Higher retention would raise the cost.")
        players = pd.Series(an.WHEEL_PLAYERS_BY_DAYS)
        cost = an.bonus_table(chosen).mul(players, axis=0).sum()
        table(pd.DataFrame({"weekly_cost": cost.map("${:,.0f}".format),
                            "share_of_revenue": (cost / an.SAMPLE_REVENUE).map("{:.2%}".format)}), index=True)

    with tabs[7]:
        cols = st.columns(3)
        s = int(cols[0].number_input("Squares", 0, 50, 8))
        t = int(cols[1].number_input("Triangles", 0, 50, 8))
        z = int(cols[2].number_input("Stars", 0, 50, 7))
        if s + t + z > 50:
            st.error("The three symbols cannot exceed 50.")
        else:
            st.write(f"Circles: {50 - s - t - z}")
            st.metric("Expected value over 7 days", f"${an.expected_value((s, t, z)):,.4f}")
            table(an.bonus_table({"EV": (s, t, z)}).round(4), index=True)


# ---------------------------------------------------------------------------
def main():
    st.sidebar.title("Betty Rewards Economy")
    page = st.sidebar.radio("Page", PAGES)
    if page == PAGES[3]:
        page_grid()
        return
    data = load_data()
    if data is None:
        st.title(page[3:])
        st.info("Upload the Wheel Spins and Player Revenue files in the sidebar, "
                "or enter the folder that contains them.")
        return
    {PAGES[0]: page_confirmation, PAGES[1]: page_revenue, PAGES[2]: page_sunday}[page](*data)


main()
