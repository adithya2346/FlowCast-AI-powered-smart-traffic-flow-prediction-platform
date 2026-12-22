"""FlowCast dashboard - Plotly figure builders (Phase 13).

Every chart in the dashboard is built here from plain data frames / lists so the
figure logic is unit-testable without a running Streamlit server. The builders
are deliberately "dumb": they plot what they are given and never read the
filesystem or fabricate values.

House style (dark theme, congestion colour scale, hover behaviour) comes from
:mod:`dashboard.utils.theme`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.utils import theme

# Ensure the shared template exists before any builder is called, so the figures
# also work outside a Streamlit run (e.g. in the headless unit tests).
theme.register_plotly_template()

# Colour scale used by the congestion heatmap (Free-flow -> Severe).
_SEVERITY_SCALE = [
    [0.00, theme.CONGESTION_COLORS["Free-flow"]],
    [0.34, theme.CONGESTION_COLORS["Moderate"]],
    [0.67, theme.CONGESTION_COLORS["Heavy"]],
    [1.00, theme.CONGESTION_COLORS["Severe"]],
]


def _style(fig: go.Figure, title: str = "", *, height: int = 380, legend: bool = False) -> go.Figure:
    """Apply the shared FlowCast layout to a figure."""
    fig.update_layout(
        title=title or None,
        template="flowcast",
        height=height,
        showlegend=legend,
        margin=dict(l=50, r=24, t=52 if title else 24, b=44),
    )
    return fig


# ---------------------------------------------------------------------------
# Timelines / profiles
# ---------------------------------------------------------------------------
def volume_timeline(df: pd.DataFrame, *, label: str = "", title: str = "Traffic volume") -> go.Figure:
    """Observed traffic-volume line over time."""
    fig = px.line(df, x="timestamp", y="traffic_volume", color_discrete_sequence=[theme.ACCENT])
    fig.update_traces(line=dict(width=1.4), name=label or "volume")
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="vehicles / 30 min")
    return _style(fig, title)


def speed_timeline(df: pd.DataFrame, *, title: str = "Average speed") -> go.Figure:
    """Observed average-speed line over time."""
    fig = px.line(df, x="timestamp", y="avg_speed", color_discrete_sequence=[theme.INFO])
    fig.update_traces(line=dict(width=1.4), name="speed")
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="km/h")
    return _style(fig, title)


def profile_bar(profile: pd.DataFrame, *, x: str, y: str = "value",
                title: str = "Profile", x_title: str = "", y_title: str = "") -> go.Figure:
    """Generic bar chart for hourly / day-of-week profiles."""
    fig = px.bar(profile, x=x, y=y, color_discrete_sequence=[theme.ACCENT])
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _style(fig, title)


def congestion_share_bar(share: pd.DataFrame, *, title: str = "Congestion mix") -> go.Figure:
    """Ordered bar of congestion-level share with severity colours."""
    order = list(theme.CONGESTION_ORDER)
    share = share.copy()
    share["congestion_level"] = pd.Categorical(
        share["congestion_level"], categories=order, ordered=True
    )
    share = share.sort_values("congestion_level")
    fig = px.bar(
        share, x="congestion_level", y="share",
        color="congestion_level", color_discrete_map=theme.CONGESTION_COLORS,
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="share of windows", tickformat=".0%")
    return _style(fig, title)


def road_bar(summary: pd.DataFrame, *, metric: str, title: str = "",
             label_col: str = "road_id", top: Optional[int] = None,
             color: Optional[str] = None) -> go.Figure:
    """Horizontal bar comparing road segments on one metric."""
    data = summary.copy()
    if top:
        data = data.nlargest(top, metric)
    data = data.sort_values(metric)
    fig = px.bar(
        data, x=metric, y=label_col, orientation="h",
        color_discrete_sequence=[color or theme.ACCENT],
    )
    fig.update_yaxes(title_text="", categoryorder="total ascending")
    fig.update_xaxes(title_text=metric.replace("_", " "))
    return _style(fig, title, height=max(320, 26 * len(data)))


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
def congestion_heatmap(matrix: pd.DataFrame, *, title: str = "Congestion by road and time",
                       z_title: str = "severity") -> go.Figure:
    """Road x time-bucket heatmap of numeric congestion severity (0-3)."""
    z = matrix.to_numpy(dtype=float)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[str(c) for c in matrix.columns],
            y=[str(i) for i in matrix.index],
            colorscale=_SEVERITY_SCALE,
            zmin=0.0, zmax=3.0,
            colorbar=dict(title=z_title, tickvals=[0, 1, 2, 3],
                          ticktext=list(theme.CONGESTION_ORDER)),
            hovertemplate="road %{y}<br>bucket %{x}<br>severity %{z:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="", autorange="reversed")
    return _style(fig, title, height=max(420, 24 * max(len(matrix.index), 1)))


def confusion_heatmap(cm: Sequence[Sequence[int]], labels: Sequence[str],
                      *, title: str = "Confusion matrix") -> go.Figure:
    """Annotated confusion-matrix heatmap."""
    z = [list(row) for row in cm]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=list(labels), y=list(labels),
            colorscale=[[0.0, theme.PANEL_ALT], [1.0, theme.ACCENT]],
            showscale=False,
            text=z, texttemplate="%{text}",
            hovertemplate="actual %{y}<br>predicted %{x}<br>%{z}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="predicted", side="bottom")
    fig.update_yaxes(title_text="actual", autorange="reversed")
    return _style(fig, title, height=420, legend=False)


# ---------------------------------------------------------------------------
# Forecasts / confidence
# ---------------------------------------------------------------------------
def forecast_fan(minutes: Sequence[int], values: Sequence[float], *,
                 lower: Optional[Sequence[float]] = None,
                 upper: Optional[Sequence[float]] = None,
                 title: str = "Forecast", y_title: str = "") -> go.Figure:
    """Forecast line across horizons with an optional confidence band."""
    fig = go.Figure()
    if lower is not None and upper is not None:
        fig.add_trace(go.Scatter(
            x=list(minutes) + list(minutes)[::-1],
            y=list(upper) + list(lower)[::-1],
            fill="toself", fillcolor="rgba(34, 211, 238, 0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="90% interval", hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=list(minutes), y=list(values), mode="lines+markers",
        line=dict(color=theme.ACCENT, width=2.4), marker=dict(size=8),
        name="forecast",
    ))
    fig.update_xaxes(title_text="minutes ahead", tickvals=list(minutes))
    fig.update_yaxes(title_text=y_title)
    return _style(fig, title, legend=True)


def horizon_lines(minutes: Sequence[int], series: Dict[str, Sequence[float]], *,
                  title: str = "Multi-horizon forecast", y_title: str = "") -> go.Figure:
    """One line per series across the forecast horizons (e.g. volume/speed)."""
    fig = go.Figure()
    for name, values in series.items():
        fig.add_trace(go.Scatter(
            x=list(minutes), y=list(values), mode="lines+markers", name=name,
            line=dict(width=2), marker=dict(size=7),
        ))
    fig.update_xaxes(title_text="minutes ahead", tickvals=list(minutes))
    fig.update_yaxes(title_text=y_title)
    return _style(fig, title, legend=True)


def confidence_band(df: pd.DataFrame, *, x: str, y: str, lower: str, upper: str,
                    title: str = "Prediction confidence") -> go.Figure:
    """Observed value with a shaded lower/upper confidence band."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([df[x], df[x][::-1]]),
        y=pd.concat([df[upper], df[lower][::-1]]),
        fill="toself", fillcolor="rgba(76, 154, 255, 0.18)",
        line=dict(color="rgba(0,0,0,0)"), name="band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(x=df[x], y=df[y], mode="lines+markers",
                             line=dict(color=theme.ACCENT, width=2.2), name="value"))
    fig.update_xaxes(title_text="")
    return _style(fig, title, legend=True)


# ---------------------------------------------------------------------------
# Model analytics
# ---------------------------------------------------------------------------
def model_bar(models: Sequence[str], values: Sequence[float], *,
              title: str = "", y_title: str = "", best: Optional[str] = None) -> go.Figure:
    """Bar chart comparing models on one metric (best bar highlighted)."""
    colors = [theme.SUCCESS if best and m == best else theme.ACCENT for m in models]
    fig = go.Figure(go.Bar(x=list(models), y=list(values), marker_color=colors))
    fig.update_yaxes(title_text=y_title)
    fig.update_xaxes(title_text="")
    return _style(fig, title)


def importance_bar(pairs: Sequence[Sequence], *, title: str = "Feature importance",
                   top: int = 20, value_title: str = "importance") -> go.Figure:
    """Horizontal bar of the top-N feature importances (most important on top)."""
    data = list(pairs)[:top][::-1]
    names = [str(k) for k, _ in data]
    vals = [float(v) for _, v in data]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color=vals, colorscale=[[0, theme.PANEL_ALT], [1, theme.ACCENT]]),
    ))
    fig.update_xaxes(title_text=value_title)
    fig.update_yaxes(title_text="")
    return _style(fig, title, height=max(320, 24 * max(len(names), 1)))


def pred_vs_actual(y_true: Sequence[float], y_pred: Sequence[float], *,
                   title: str = "Predicted vs actual", x_title: str = "actual",
                   y_title: str = "predicted") -> go.Figure:
    """Scatter of predictions against actual values with a y=x reference line."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(y_true), y=list(y_pred), mode="markers",
                             marker=dict(size=5, color=theme.ACCENT, opacity=0.5), name="samples"))
    if len(y_true):
        lo, hi = float(min(y_true)), float(max(y_true))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 line=dict(color=theme.WARNING, dash="dash"), name="y = x"))
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _style(fig, title, legend=True)


def residual_hist(residuals: Sequence[float], *, title: str = "Residual distribution") -> go.Figure:
    """Histogram of prediction residuals with a zero reference line."""
    fig = px.histogram(pd.DataFrame({"residual": list(residuals)}), x="residual",
                       nbins=60, color_discrete_sequence=[theme.INFO])
    fig.add_vline(x=0.0, line=dict(color=theme.WARNING, dash="dash"))
    fig.update_xaxes(title_text="residual (predicted - actual)")
    fig.update_yaxes(title_text="count")
    return _style(fig, title)


def timing_bar(models: Sequence[str], train_seconds: Sequence[float],
               inference_ms_per_1k: Sequence[float], *, title: str = "Cost comparison") -> go.Figure:
    """Dual-axis bar: training seconds and inference ms/1k per model."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(models), y=list(train_seconds), name="train (s)",
                         marker_color=theme.ACCENT))
    fig.add_trace(go.Bar(x=list(models), y=list(inference_ms_per_1k), name="inference (ms/1k)",
                         marker_color=theme.WARNING, yaxis="y2"))
    fig.update_layout(
        yaxis=dict(title="train seconds"),
        yaxis2=dict(title="inference ms / 1k", overlaying="y", side="right", showgrid=False),
        barmode="group",
    )
    return _style(fig, title, legend=True)


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def weather_box(df: pd.DataFrame, *, category: str, metric: str,
                title: str = "Weather vs traffic") -> go.Figure:
    """Box plot of a traffic metric across weather categories."""
    fig = px.box(df, x=category, y=metric, color=category,
                 color_discrete_sequence=list(theme.CATEGORICAL))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="")
    return _style(fig, title)


def weather_scatter(df: pd.DataFrame, *, x: str, y: str, color: Optional[str] = None,
                    title: str = "") -> go.Figure:
    """Scatter of a weather variable against a traffic metric (optional colour)."""
    fig = px.scatter(df, x=x, y=y, color=color, opacity=0.4,
                     color_discrete_sequence=list(theme.CATEGORICAL))
    fig.update_xaxes(title_text=x.replace("_", " "))
    fig.update_yaxes(title_text=y.replace("_", " "))
    return _style(fig, title, legend=color is not None)
