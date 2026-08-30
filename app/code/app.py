import os
import pickle
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State

# Load the saved model bundle 
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model", "car-price.model")
bundle = pickle.load(open(MODEL_PATH, "rb"))

model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
train_medians = bundle["train_medians"]
train_mode_owner = bundle["train_mode_owner"]
train_modes_cat = bundle["train_modes_cat"]
continuous_cols = bundle["continuous_cols"]
ordinal_cols = bundle["ordinal_cols"]
categorical_cols = bundle["categorical_cols"]

# Pull the categorical dropdown options straight out of the fitted OneHotEncoder
CAT_OPTIONS = dict(zip(categorical_cols, encoder.categories_))

OWNER_LABELS = {
    1: "First Owner",
    2: "Second Owner",
    3: "Third Owner",
    4: "Fourth & Above Owner",
}


# App layout

import os
import pickle
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State

# Load the saved model bundle (saved with pickle in the notebook, so load with pickle here too)
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model", "car-price.model")
bundle = pickle.load(open(MODEL_PATH, "rb"))

model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
train_medians = bundle["train_medians"]
train_mode_owner = bundle["train_mode_owner"]
train_modes_cat = bundle["train_modes_cat"]
continuous_cols = bundle["continuous_cols"]
ordinal_cols = bundle["ordinal_cols"]
categorical_cols = bundle["categorical_cols"]

# Pull the categorical dropdown options straight out of the fitted OneHotEncoder
CAT_OPTIONS = dict(zip(categorical_cols, encoder.categories_))

OWNER_LABELS = {
    1: "First Owner",
    2: "Second Owner",
    3: "Third Owner",
    4: "Fourth & Above Owner",
}


# App layout

app = Dash(__name__)
app.title = "Car Price Predictor"
server = app.server  


COLORS = {
    "bg": "#14171F",
    "panel": "#1E2330",
    "border": "#2E3446",
    "text": "#EDEEF2",
    "muted": "#8B93A7",
    "accent": "#F2A93B",
}


def numeric_field(id_, label, placeholder=""):
    return html.Div(
        [
            html.Label(label, style={"fontSize": "13px", "color": COLORS["muted"]}),
            dcc.Input(
                id=id_, type="number", placeholder=placeholder,
                style={
                    "width": "100%", "marginTop": "4px", "padding": "8px",
                    "backgroundColor": COLORS["bg"], "color": COLORS["text"],
                    "border": f"1px solid {COLORS['border']}", "borderRadius": "6px",
                },
            ),
        ],
        style={"marginBottom": "14px"},
    )


def dropdown_field(id_, label, options, allow_blank=True):
    opts = [o if isinstance(o, dict) else {"label": str(o), "value": o} for o in options]
    if allow_blank:
        opts = [{"label": "skip / add", "value": ""}] + opts
    return html.Div(
        [
            html.Label(label, style={"fontSize": "13px", "color": COLORS["muted"]}),
            dcc.Dropdown(
                id=id_, options=opts, value="" if allow_blank else None,
                style={"marginTop": "4px", "color": "#111"},
            ),
        ],
        style={"marginBottom": "14px"},
    )


def section(title, fields):
    
    return html.Div(
        [
            html.H4(title, style={
                "color": COLORS["accent"], "fontSize": "14px", "letterSpacing": "1px",
                "textTransform": "uppercase", "marginBottom": "12px",
            }),
            html.Div(
                fields,
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(auto-fit, minmax(180px, 1fr))",
                    "columnGap": "16px",
                },
            ),
        ],
        style={
            "backgroundColor": COLORS["panel"], "border": f"1px solid {COLORS['border']}",
            "borderRadius": "10px", "padding": "18px 20px", "marginBottom": "16px",
        },
    )


app.layout = html.Div(
    [
        html.Div(
            [
                html.H1("Car Price Predictor", style={
                    "color": COLORS["text"], "marginBottom": "4px", "fontSize": "28px",
                }),
                html.P(
                    "Add the details you're sure about.Skip anything you don't know,"
                    "we'll estimate it for you.",
                    style={"color": COLORS["muted"], "marginTop": "0"},
                ),
            ],
            style={"marginBottom": "24px"},
        ),

        section("Basic details", [
            dropdown_field("brand", "Brand", CAT_OPTIONS["brand"]),
            numeric_field("year", "Year", "e.g. 2018"),
            numeric_field("km_driven", "Kilometers driven", "e.g. 40000"),
        ]),

        section("Listing details", [
            dropdown_field("fuel", "Fuel type", CAT_OPTIONS["fuel"]),
            dropdown_field("seller_type", "Seller type", CAT_OPTIONS["seller_type"]),
            dropdown_field("transmission", "Transmission", CAT_OPTIONS["transmission"]),
            dropdown_field(
                "owner", "Ownership",
                [{"label": lbl, "value": val} for val, lbl in OWNER_LABELS.items()],
            ),
        ]),

        section("Performance Details", [
            numeric_field("mileage", "Mileage (kmpl)", "e.g. 21.5"),
            numeric_field("engine", "Engine (CC)", "e.g. 1248"),
            numeric_field("max_power", "Max power (bhp)", "e.g. 88"),
            numeric_field("seats", "Seats", "e.g. 5"),
        ]),

        html.Button(
            "Predict price", id="predict-btn", n_clicks=0,
            style={
                "width": "100%", "padding": "12px", "fontSize": "16px", "fontWeight": "bold",
                "backgroundColor": COLORS["accent"], "color": "#14171F",
                "border": "none", "borderRadius": "8px", "cursor": "pointer",
            },
        ),
        html.P(
            "Actual selling price may vary,this is just a estimation.",
            style={"color": COLORS["muted"], "fontSize": "12px", "marginTop": "8px"},
        ),

        html.Div(
            html.Div(
                "Your estimate will appear here",
                id="prediction-output",
                style={
                    "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
                    "fontSize": "22px", "color": COLORS["muted"], "letterSpacing": "1px",
                },
            ),
            style={
                "backgroundColor": "#0B0D12", "border": f"1px solid {COLORS['border']}",
                "borderRadius": "8px", "padding": "20px", "textAlign": "center",
                "marginTop": "20px",
            },
        ),
    ],
    style={
        "fontFamily": "-apple-system, Segoe UI, Roboto, Arial, sans-serif",
        "backgroundColor": COLORS["bg"], "minHeight": "100vh",
        "padding": "40px", "maxWidth": "720px", "margin": "0 auto",
    },
)


# build a 1-row DataFrame from the form, predict, undo the log transform

@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    State("year", "value"),
    State("km_driven", "value"),
    State("fuel", "value"),
    State("seller_type", "value"),
    State("transmission", "value"),
    State("owner", "value"),
    State("mileage", "value"),
    State("engine", "value"),
    State("max_power", "value"),
    State("seats", "value"),
    State("brand", "value"),
    prevent_initial_call=True,
)
def predict(n_clicks, year, km_driven, fuel, seller_type, transmission,
            owner, mileage, engine, max_power, seats, brand):

    def blank_to_nan(v):
        # dcc.Input/Dropdown send None or "" when a field is left empty
        return np.nan if v in (None, "") else v

    row = pd.DataFrame([{
        "year": blank_to_nan(year),
        "km_driven": blank_to_nan(km_driven),
        "fuel": blank_to_nan(fuel),
        "seller_type": blank_to_nan(seller_type),
        "transmission": blank_to_nan(transmission),
        "owner": blank_to_nan(owner),
        "mileage": blank_to_nan(mileage),
        "engine": blank_to_nan(engine),
        "max_power": blank_to_nan(max_power),
        "seats": blank_to_nan(seats),
        "brand": blank_to_nan(brand),
    }])

    # fill missing values, scale, one-hot encode
    row[continuous_cols] = row[continuous_cols].fillna(train_medians)
    row[ordinal_cols] = row[ordinal_cols].fillna(train_mode_owner)
    row[categorical_cols] = row[categorical_cols].fillna(train_modes_cat)

    row[continuous_cols] = scaler.transform(row[continuous_cols])

    cat_encoded = encoder.transform(row[categorical_cols])
    cat_df = pd.DataFrame(
        cat_encoded,
        columns=encoder.get_feature_names_out(categorical_cols),
        index=row.index,
    )
    final_df = pd.concat([row[continuous_cols + ordinal_cols], cat_df], axis=1)

    pred_log = model.predict(final_df)[0]
    pred_price = np.exp(pred_log)  # undo the log transform

    return html.Div(
        f"₹ {pred_price:,.0f}",
        style={
            "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
            "fontSize": "32px", "fontWeight": "bold", "color": "#F2A93B",
            "letterSpacing": "2px",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=8050)