import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default (ranges match the training data)
FIELDS = [
    ("Square_Footage", "Area (sq ft)", 503, 4999, 1, 2500),
    ("Lot_Size", "Lot size (acres)", 0.5, 5, 0.01, 2.5),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Garage_Size", "Garage (cars)", 0, 2, 1, 1),
    ("Year_Built", "Year built", 1950, 2022, 1, 2000),
    ("Neighborhood_Quality", "Neighbourhood quality (1–10)", 1, 10, 1, 5),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House price estimator</title>
  <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700&display=swap" rel="stylesheet">
  <style>
* { box-sizing: border-box; margin: 0; }
body { font-family: "Bricolage Grotesque", system-ui, sans-serif; background: #dfe8e3; color: #17322b; min-height: 100vh; display: grid; place-items: center; padding: 24px; }
main { width: min(960px, 100%); display: grid; grid-template-columns: 3fr 2fr; background: #fff; border-radius: 20px; overflow: hidden; }
.form-side { padding: 40px; }
h1 { font-size: 2.2rem; line-height: 1.1; margin-bottom: 8px; }
form { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 28px; align-items: end; }
label { display: grid; gap: 6px; font-size: .9rem; }
input { width: 100%; font: inherit; font-size: 1rem; padding: 11px 12px; border: 1px solid #9bb0a8; border-radius: 8px; color: inherit; }
button { grid-column: 1 / -1; font: inherit; font-weight: 700; padding: 14px; border: 0; border-radius: 8px; background: #17322b; color: #fff; cursor: pointer; }
button:hover { background: #24503f; }
input:focus-visible, button:focus-visible { outline: 3px solid #e0a526; outline-offset: 2px; }
aside { background: #17322b; color: #fff; padding: 40px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; gap: 12px; }
svg { width: 100%; max-width: 260px; fill: none; stroke: #e0a526; stroke-width: 2.5; stroke-linejoin: round; }
strong { font-size: clamp(2rem, 5vw, 3rem); }
@media (max-width: 720px) { main { grid-template-columns: 1fr; } .form-side, aside { padding: 24px; } }
@media (max-width: 420px) { form { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <section class="form-side">
      <h1>What is this house worth?</h1>
      <p>Enter the details to get an estimate from a linear regression model.</p>
      <form method="post" action="/#result">
        {% for name, label, low, high, step, default in fields %}
        <label>{{ label }}
          <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ values[name] }}" required>
        </label>
        {% endfor %}
        <button type="submit">Estimate price</button>
      </form>
    </section>
    <aside id="result" aria-live="polite">
      <svg viewBox="0 0 200 130" aria-hidden="true">
        <path d="M10 120H190M35 120V60L90 20L145 60V120M145 80H180V120M75 120V85H105V120M48 70H66V88H48zM114 70H132V88H114z"/>
      </svg>
      {% if error %}<p role="alert">{{ error }}</p>
      {% elif price %}<p>Estimated price</p><strong>{{ price }}</strong>
      {% else %}<p>Your estimate will appear here.</p>{% endif %}
    </aside>
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    values = {f[0]: f[5] for f in FIELDS}
    price = error = None
    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            row = {}
            for name, label, low, high, step, _ in FIELDS:
                number = float(request.form[name])
                if not low <= number <= high or (step == 1 and not number.is_integer()):
                    kind = "a whole number" if step == 1 else "a number"
                    raise ValueError(f"{label}: enter {kind} from {low} to {high}.")
                row[name] = number
            result = model.predict(pd.DataFrame([row])[list(model.feature_names_in_)])[0]
            price = f"${result:,.0f}"
        except KeyError:
            error = "Fill in every field."
        except ValueError as e:
            error = str(e) if ":" in str(e) else "Use numbers only."
    return render_template_string(PAGE, fields=FIELDS, values=values, price=price, error=error)


if __name__ == "__main__":
    app.run()
