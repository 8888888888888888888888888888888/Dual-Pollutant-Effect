#!/usr/bin/env python3
"""Interactive Streamlit UI for the clean-air policy modeling study.

The UI deliberately reads the same CSV artifacts used by the paper.  It does
not synthesize linear policy paths in the frontend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed" / "analysis_dataset.csv"
TABLES = ROOT / "tables"

POLLUTANTS = ["PM2.5", "O3"]
POLLUTANT_TITLE = {"PM2.5": "PM₂.₅", "O3": "O₃"}
POLICY_START = {"PM2.5": 2013, "O3": 2017}
POLICY_COL = {"PM2.5": "政策_PM", "O3": "政策_O3"}
POST_COL = {"PM2.5": "政策后年数_PM", "O3": "政策后年数_O3"}
COLOR = {"PM2.5": "#2166AC", "O3": "#D6604D"}


st.set_page_config(
    page_title="中国清洁空气政策的双污染物效应评估",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {display: none;}
    .block-container {padding-top: 1.4rem; max-width: 1180px;}
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 12px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(path: Path, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=list(parse_dates))


@st.cache_data(show_spinner=False)
def load_sources() -> dict[str, pd.DataFrame]:
    df = read_csv(DATA, ("日期",)).sort_values("日期")
    annual = (
        df.groupby("年份")[["PM2.5", "O3", "temperature", "windspeed", "humidity", "precipitation"]]
        .mean()
        .reset_index()
        if not df.empty
        else pd.DataFrame()
    )
    monthly = (
        df.groupby("月份")[["PM2.5", "O3"]].agg(["mean", "std"]).reset_index()
        if not df.empty
        else pd.DataFrame()
    )
    if not monthly.empty:
        monthly.columns = ["月份", "PM25均值", "PM25标准差", "O3均值", "O3标准差"]
    return {
        "df": df,
        "annual": annual,
        "monthly": monthly,
        "its": read_csv(TABLES / "表_ITS政策效应估计.csv"),
        "dml": read_csv(TABLES / "表_DML政策平均处理效应.csv"),
        "tvc": read_csv(TABLES / "表_时变政策效应年度均值.csv"),
        "cf": read_csv(TABLES / "表_反事实情景年度预测.csv"),
        "model_perf": read_csv(TABLES / "表_对照模型预测性能.csv"),
        "ablation": read_csv(TABLES / "表_消融研究结果.csv"),
        "robust": read_csv(TABLES / "表_稳健性检验结果.csv"),
        "corr": read_csv(TABLES / "表_PM25_O3相关性分析.csv"),
        "health": read_csv(TABLES / "表_健康影响估算.csv"),
        "key_numbers": read_csv(TABLES / "表_核心数字汇总.csv"),
        "shap_pm": read_csv(TABLES / "表_PM2.5_SHAP重要性.csv"),
        "shap_o3": read_csv(TABLES / "表_O3_SHAP重要性.csv"),
    }


S = load_sources()
df = S["df"]


def fmt_num(value: float | int | None, digits: int = 3, unit: str = "") -> str:
    if value is None or pd.isna(value):
        return "NA"
    sign = "+" if float(value) > 0 else ""
    return f"{sign}{float(value):.{digits}f}{unit}"


def sign_label(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "缺失"
    if float(value) > 1e-9:
        return "正向"
    if float(value) < -1e-9:
        return "负向"
    return "零"


def metric_value(table: pd.DataFrame, pollutant: str, column: str, term_col: str, term: str) -> float | None:
    if table.empty:
        return None
    hit = table[(table["污染物"] == pollutant) & (table[term_col] == term)]
    if "模型" in hit.columns:
        controlled = hit[hit["模型"] == "控制气象"]
        if not controlled.empty:
            hit = controlled
    return None if hit.empty else float(hit.iloc[0][column])


def cf_wide(pollutant: str) -> pd.DataFrame:
    cf = S["cf"]
    if cf.empty:
        return pd.DataFrame()
    sub = cf[cf["污染物"] == pollutant]
    return sub.pivot_table(index="年份", columns="情景", values="预测浓度", aggfunc="mean").reset_index()


def cf_effect(pollutant: str) -> pd.DataFrame:
    wide = cf_wide(pollutant)
    if wide.empty or not {"实际情景", "无政策情景"}.issubset(wide.columns):
        return pd.DataFrame()
    wide = wide.copy()
    wide["实际-无政策"] = wide["实际情景"] - wide["无政策情景"]
    if pollutant == "PM2.5":
        wide["政策净收益"] = wide["无政策情景"] - wide["实际情景"]
    else:
        wide["政策净代价"] = wide["实际情景"] - wide["无政策情景"]
    return wide


def scenario_summary(years: tuple[int, int]) -> pd.DataFrame:
    cf = S["cf"]
    if cf.empty:
        return pd.DataFrame()
    rows = []
    for scenario in sorted(set(cf["情景"]) - {"无政策情景"}):
        vals = {}
        for pollutant in POLLUTANTS:
            sub = cf[(cf["污染物"] == pollutant) & (cf["年份"].between(*years))]
            base = sub[sub["情景"] == "无政策情景"][["年份", "预测浓度"]].rename(columns={"预测浓度": "无政策"})
            sc = sub[sub["情景"] == scenario][["年份", "预测浓度"]].rename(columns={"预测浓度": scenario})
            merged = sc.merge(base, on="年份", how="inner")
            if merged.empty:
                vals[pollutant] = np.nan
            elif pollutant == "PM2.5":
                vals[pollutant] = (merged["无政策"] - merged[scenario]).mean()
            else:
                vals[pollutant] = (merged[scenario] - merged["无政策"]).mean()
        cost = abs(vals.get("O3", np.nan))
        benefit = vals.get("PM2.5", np.nan)
        rows.append(
            {
                "情景": scenario,
                "PM2.5年均收益": benefit,
                "O3年均代价": vals.get("O3", np.nan),
                "净协同收益": benefit - cost if pd.notna(benefit) and pd.notna(cost) else np.nan,
                "协同损益比": benefit / cost if pd.notna(benefit) and cost > 1e-9 else np.nan,
            }
        )
    return pd.DataFrame(rows)


if df.empty:
    st.error(f"没有找到数据文件：{DATA}")
    st.stop()

min_year, max_year = int(df["年份"].min()), int(df["年份"].max())
scenario_names = sorted(S["cf"]["情景"].dropna().unique().tolist()) if not S["cf"].empty else []

st.title("中国清洁空气政策的双污染物效应评估")

tabs = st.tabs(["政策效应", "反事实模拟"])

with tabs[0]:
    controls = st.container(border=True)
    with controls:
        col_a, col_b = st.columns([1, 2])
        pollutant = col_a.segmented_control(
            "污染物",
            POLLUTANTS,
            default="PM2.5",
            format_func=lambda x: POLLUTANT_TITLE[x],
            key="policy_pollutant_inline_v2",
        )
        years = col_b.slider(
            "年份范围",
            min_year,
            max_year,
            (POLICY_START[pollutant], max_year),
            key=f"policy_years_inline_v2_{pollutant}",
        )

    title = POLLUTANT_TITLE[pollutant]
    tvc = S["tvc"]
    if tvc.empty:
        st.warning("未找到 TVC-ITS 年度效应表。")
    else:
        sub = tvc[(tvc["污染物"] == pollutant) & (tvc["年份"].between(*years))].sort_values("年份")
        its_trend = metric_value(S["its"], pollutant, "估计值", "变量", POST_COL[pollutant])
        dml_eff = metric_value(S["dml"], pollutant, "DML平均处理效应", "处理变量", POST_COL[pollutant])
        latest_tvc = None if sub.empty else float(sub.iloc[-1]["时变政策效应"])
        cf_latest = cf_effect(pollutant)
        cf_latest_val = None
        if not cf_latest.empty:
            cf_latest = cf_latest[cf_latest["年份"].between(*years)]
            if not cf_latest.empty:
                cf_latest_val = float(cf_latest.iloc[-1]["实际-无政策"])

        c1, c2, c3 = st.columns(3)
        c1.metric(f"{title} TVC最新效应", fmt_num(latest_tvc, 2), "TVC-ITS年度均值")
        c2.metric("ITS / DML方向", f"{sign_label(its_trend)} / {sign_label(dml_eff)}", f"ITS {fmt_num(its_trend, 2, '/年')}，DML {fmt_num(dml_eff, 2, '/年')}")
        c3.metric("反事实最新差", fmt_num(cf_latest_val, 2), "实际-无政策")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sub["年份"],
                y=sub["时变政策效应"],
                mode="lines+markers",
                name=f"{title} TVC-ITS年度效应",
                line=dict(color=COLOR[pollutant], width=4),
                marker=dict(size=8),
            )
        )
        if cf_latest is not None and not cf_latest.empty:
            fig.add_trace(
                go.Scatter(
                    x=cf_latest["年份"],
                    y=cf_latest["实际-无政策"],
                    mode="lines+markers",
                    name="XGBoost反事实差",
                    line=dict(color="#111827", dash="dot", width=3),
                    marker=dict(size=7),
                )
            )
        fig.add_hline(y=0, line_dash="dot", line_color="#111827")
        fig.add_vline(x=POLICY_START[pollutant], line_dash="dash", line_color=COLOR[pollutant])
        fig.update_layout(
            title=f"{title} 政策效应动态轨迹",
            xaxis_title="年份",
            yaxis_title="政策效应（μg/m³，实际-无政策）",
            legend=dict(orientation="h"),
            hovermode="x unified",
            height=560,
            margin=dict(l=20, r=20, t=60, b=40),
        )
        st.plotly_chart(fig, width="stretch")

with tabs[1]:
    controls = st.container(border=True)
    with controls:
        col_a, col_b, col_c = st.columns([1, 2, 2])
        pollutant = col_a.segmented_control(
            "污染物",
            POLLUTANTS,
            default="PM2.5",
            format_func=lambda x: POLLUTANT_TITLE[x],
            key="cf_pollutant_inline_v2",
        )
        years = col_b.slider(
            "年份范围",
            min_year,
            max_year,
            (POLICY_START[pollutant], max_year),
            key=f"cf_years_inline_v2_{pollutant}",
        )
        scenario_order = [s for s in ["实际情景", "政策提前情景", "政策强化情景"] if s in scenario_names]
        scenario_choice = col_c.selectbox("政策情景", scenario_order, key="cf_scenario_select_v6")

    title = POLLUTANT_TITLE[pollutant]
    cf = S["cf"]
    if cf.empty:
        st.warning("未找到反事实年度预测表。")
    elif not scenario_order or "无政策情景" not in scenario_names:
        st.warning("反事实情景表不完整。")
    else:
        summary = scenario_summary(years)
        focus_row = summary[summary["情景"] == scenario_choice] if not summary.empty else pd.DataFrame()
        if not focus_row.empty:
            r = focus_row.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("PM2.5年均收益", fmt_num(r["PM2.5年均收益"], 3))
            c2.metric("O3年均代价", fmt_num(r["O3年均代价"], 3))
            c3.metric("协同损益比", fmt_num(r["协同损益比"], 3))

        base = cf[(cf["污染物"] == pollutant) & (cf["情景"] == "无政策情景")][["年份", "预测浓度"]].rename(columns={"预测浓度": "无政策情景"})
        yaxis_title = "政策净收益（μg/m³）" if pollutant == "PM2.5" else "政策净代价（μg/m³）"
        chosen = cf[(cf["污染物"] == pollutant) & (cf["情景"] == scenario_choice)][["年份", "预测浓度"]].rename(columns={"预测浓度": scenario_choice})
        focus = chosen.merge(base, on="年份", how="inner")
        focus = focus[focus["年份"].between(*years)] if not focus.empty else focus
        if not focus.empty:
            if pollutant == "PM2.5":
                focus["年度差异"] = focus["无政策情景"] - focus[scenario_choice]
                bar_color = "#2166AC"
            else:
                focus["年度差异"] = focus[scenario_choice] - focus["无政策情景"]
                bar_color = "#D6604D"

            fig = make_subplots(
                rows=1,
                cols=2,
                column_widths=[0.56, 0.44],
                subplot_titles=(f"{scenario_choice} 与无政策预测浓度", f"{scenario_choice} 年度差异"),
                horizontal_spacing=0.09,
            )
            fig.add_trace(
                go.Scatter(
                    x=focus["年份"],
                    y=focus["无政策情景"],
                    mode="lines+markers",
                    name="无政策情景",
                    line=dict(color="#64748B", dash="dash", width=3),
                    marker=dict(size=7),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=focus["年份"],
                    y=focus[scenario_choice],
                    mode="lines+markers",
                    name=scenario_choice,
                    line=dict(color=bar_color, width=4),
                    marker=dict(size=8),
                    fill="tonexty",
                    fillcolor="rgba(33,102,172,0.12)" if pollutant == "PM2.5" else "rgba(214,96,77,0.12)",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Bar(
                    x=focus["年份"],
                    y=focus["年度差异"],
                    name=yaxis_title.replace("（μg/m³）", ""),
                    marker_color=bar_color,
                ),
                row=1,
                col=2,
            )
            fig.add_hline(y=0, line_dash="dot", line_color="#111827", row=1, col=2)
            fig.update_xaxes(title_text="年份", row=1, col=1)
            fig.update_xaxes(title_text="年份", row=1, col=2)
            fig.update_yaxes(title_text="预测浓度（μg/m³）", row=1, col=1)
            fig.update_yaxes(title_text=yaxis_title, row=1, col=2)
            fig.update_layout(height=560, hovermode="x unified", legend=dict(orientation="h"), margin=dict(l=20, r=20, t=60, b=40))
            st.plotly_chart(fig, width="stretch")

        if not summary.empty:
            summary_plot = summary[summary["情景"].isin(scenario_order)].copy()
            summary_plot["情景"] = pd.Categorical(summary_plot["情景"], categories=scenario_order, ordered=True)
            summary_plot = summary_plot.sort_values("情景")
            fig2 = go.Figure()
            marker_lines = [4 if s == scenario_choice else 0 for s in summary_plot["情景"]]
            fig2.add_trace(
                go.Bar(
                    x=summary_plot["情景"],
                    y=summary_plot["PM2.5年均收益"],
                    name="PM2.5年均收益",
                    marker=dict(color="#2166AC", line=dict(color="#111827", width=marker_lines)),
                )
            )
            fig2.add_trace(
                go.Bar(
                    x=summary_plot["情景"],
                    y=summary_plot["O3年均代价"],
                    name="O3年均代价",
                    marker=dict(color="#D6604D", line=dict(color="#111827", width=marker_lines)),
                )
            )
            fig2.update_layout(
                title="政策情景收益与代价比较",
                height=360,
                barmode="group",
                yaxis_title="年均差异（μg/m³）",
                legend=dict(orientation="h"),
                margin=dict(l=20, r=20, t=60, b=40),
            )
            st.plotly_chart(fig2, width="stretch")
