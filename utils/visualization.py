"""Reusable charts for the AutoValue insights and model pages."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


TEAL = "#087f78"
TEAL_BRIGHT = "#16b8a6"
NAVY = "#102237"
GRID = "#e7edf2"
PALETTE = [TEAL_BRIGHT, NAVY, "#45a4a0", "#8abeb8", "#66869a"]


def _dashboard_style(chart):
    chart.update_layout(
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "color": NAVY, "size": 12},
        title={"font": {"size": 17, "color": NAVY}, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 22, "r": 22, "t": 58, "b": 24},
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right"},
        hoverlabel={"bgcolor": NAVY, "font_color": "white"},
    )
    chart.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, automargin=True)
    chart.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, automargin=True)
    return chart


def price_distribution(data: pd.DataFrame):
    chart = px.histogram(
        data,
        x="price_inr",
        nbins=35,
        title="How listing prices are distributed",
        labels={"price_inr": "Resale price (INR)"},
        color_discrete_sequence=[TEAL_BRIGHT],
    )
    chart.update_traces(
        marker={"line": {"color": "white", "width": 1}},
        hovertemplate="Price: ₹%{x:,.0f}<br>Listings: %{y}<extra></extra>",
    )
    chart.update_xaxes(tickprefix="₹", tickformat="~s")
    chart.update_yaxes(title="Number of listings")
    return _dashboard_style(chart)


def price_by_year(data: pd.DataFrame):
    x_feature = "year" if "year" in data else "age"
    x_label = "Manufacturing year" if x_feature == "year" else "Vehicle age (years)"
    chart = px.scatter(
        data,
        x=x_feature,
        y="price_inr",
        color="brand" if "brand" in data else None,
        hover_data=["km_driven"] if "km_driven" in data else None,
        title=f"Price versus {'manufacturing year' if x_feature == 'year' else 'vehicle age'}",
        labels={x_feature: x_label, "price_inr": "Resale price (INR)"},
        color_discrete_sequence=PALETTE,
    )
    chart.update_traces(marker={"size": 7, "opacity": 0.72}, hovertemplate=None)
    chart.update_yaxes(tickprefix="₹", tickformat="~s")
    return _dashboard_style(chart)


def price_by_distance(data: pd.DataFrame):
    chart = px.scatter(
        data,
        x="km_driven",
        y="price_inr",
        color="brand" if "brand" in data else None,
        title="Price versus kilometres driven",
        labels={"km_driven": "Kilometres driven", "price_inr": "Resale price (INR)"},
        color_discrete_sequence=PALETTE,
    )
    chart.update_traces(marker={"size": 7, "opacity": 0.72}, hovertemplate=None)
    chart.update_yaxes(tickprefix="₹", tickformat="~s")
    return _dashboard_style(chart)


def brand_average(data: pd.DataFrame):
    averages = data.groupby("brand", dropna=True)["price_inr"].mean().nlargest(15).reset_index()
    chart = px.bar(
        averages.sort_values("price_inr"),
        x="price_inr",
        y="brand",
        orientation="h",
        title="Brands with the highest average resale prices",
        labels={"brand": "Brand", "price_inr": "Average price (INR)"},
        color_discrete_sequence=[TEAL],
    )
    chart.update_traces(
        hovertemplate="%{y}<br>Average price: ₹%{x:,.0f}<extra></extra>",
        marker={"cornerradius": 5},
    )
    chart.update_xaxes(tickprefix="₹", tickformat="~s")
    chart.update_yaxes(title=None)
    return _dashboard_style(chart)


def fuel_price(data: pd.DataFrame):
    summary = data.groupby("fuel", dropna=True)["price_inr"].median().reset_index()
    chart = px.bar(
        summary,
        x="fuel",
        y="price_inr",
        title="Median resale price by fuel type",
        labels={"fuel": "Fuel type", "price_inr": "Median price (INR)"},
        color="fuel",
        color_discrete_sequence=PALETTE,
    )
    chart.update_traces(hovertemplate="%{x}<br>Median price: ₹%{y:,.0f}<extra></extra>")
    chart.update_yaxes(tickprefix="₹", tickformat="~s")
    return _dashboard_style(chart)


def correlation_heatmap(data: pd.DataFrame):
    numeric = data.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.heatmap(
        numeric.corr(),
        annot=True,
        cmap=sns.light_palette(TEAL, as_cmap=True),
        fmt=".2f",
        linewidths=0.5,
        linecolor="white",
        ax=axis,
    )
    axis.set_title("Numeric feature correlations", color=NAVY, pad=14, weight="bold")
    figure.tight_layout()
    return figure


def actual_vs_predicted(actual, predicted):
    frame = pd.DataFrame({"Actual price (INR)": actual, "Predicted price (INR)": predicted})
    chart = px.scatter(
        frame,
        x="Actual price (INR)",
        y="Predicted price (INR)",
        title="Actual versus predicted prices",
        color_discrete_sequence=[TEAL_BRIGHT],
    )
    chart.update_traces(marker={"size": 8, "opacity": 0.7})
    chart.update_xaxes(tickprefix="₹", tickformat="~s")
    chart.update_yaxes(tickprefix="₹", tickformat="~s")
    if not frame.empty:
        lower = min(frame.min())
        upper = max(frame.max())
        chart.add_shape(
            type="line",
            x0=lower,
            y0=lower,
            x1=upper,
            y1=upper,
            line={"color": NAVY, "dash": "dash", "width": 1.5},
        )
    return _dashboard_style(chart)


def importance_chart(names: list[str], values: list[float]):
    importance = pd.DataFrame({"Feature": names, "Importance": values})
    importance = importance.sort_values("Importance").tail(20)
    importance["Feature"] = importance["Feature"].str.replace(
        r"^(numeric|categorical)__", "", regex=True
    )
    chart = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Most influential model features",
        color_discrete_sequence=[TEAL],
    )
    chart.update_traces(hovertemplate="%{y}<br>Importance: %{x:.3f}<extra></extra>")
    chart.update_yaxes(title=None)
    return _dashboard_style(chart)
