from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────
artifacts   = joblib.load('car_model.pkl')
rf          = artifacts['model']
features    = artifacts['features']
thr         = artifacts['thresholds']   # q33, q66, q85
BRAND_MEANS = artifacts['brand_means']  # من الداتا الحقيقية


def price_to_category(price):
    if   price < thr['q33']: return 'Economy'
    elif price < thr['q66']: return 'Family'
    elif price < thr['q85']: return 'Sport'
    else:                     return 'Luxury'


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    try:
        data = request.get_json() if request.method == 'POST' else request.args

        # ── Validation (all 11 features required) ────────────────────────
        required = ['Brand', 'Fuel_Type', 'Power', 'Engine', 'Transmission',
                    'Year', 'Kilometers_Driven', 'Seats', 'Owner_Type']
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # ── Brand → float (من brand_means المحفوظة من التدريب) ────────────
        brand_name = data['Brand']
        brand_val  = BRAND_MEANS.get(brand_name)
        if brand_val is None:
            return jsonify({
                "error": f"Unknown brand: {brand_name}",
                "available_brands": list(BRAND_MEANS.keys())
            }), 400

        # ── Fuel Type → dummies ───────────────────────────────────────────
        fuel = data['Fuel_Type']
        fuel_electric = 1 if fuel == 'Electric' else 0
        fuel_lpg      = 1 if fuel == 'LPG'      else 0
        fuel_petrol   = 1 if fuel == 'Petrol'   else 0
        # Diesel & CNG = all zeros (drop_first=True)

        # ── Transmission → int (Manual=1, Automatic=0) ────────────────────
        transmission_raw = data['Transmission']
        if isinstance(transmission_raw, str):
            transmission_val = 1 if transmission_raw.strip().lower() == 'manual' else 0
        else:
            transmission_val = int(transmission_raw)

        # ── Owner_Type → int ──────────────────────────────────────────────
        owner_raw = data['Owner_Type']
        if isinstance(owner_raw, str):
            owner_map = {'First': 4, 'Second': 3, 'Third': 2, 'Fourth & Above': 1}
            owner_val = owner_map.get(owner_raw, 4)
        else:
            owner_val = int(owner_raw)

        # ── Build row (exact feature order from training — all 11) ────────
        row_data = {
            'Brand'              : brand_val,
            'Year'               : float(data['Year']),
            'Kilometers_Driven'  : float(data['Kilometers_Driven']),
            'Engine'             : float(data['Engine']),
            'Power'              : float(data['Power']),
            'Seats'              : float(data['Seats']),
            'Transmission'       : transmission_val,
            'Owner_Type'         : owner_val,
            'Fuel_Type_Electric' : fuel_electric,
            'Fuel_Type_LPG'      : fuel_lpg,
            'Fuel_Type_Petrol'   : fuel_petrol,
        }

        row = pd.DataFrame([row_data])[features]

        # ── Predict ───────────────────────────────────────────────────────
        price    = rf.predict(row)[0]
        car_type = price_to_category(price)

        return jsonify({
            "predicted_price": round(float(price), 2),
            "car_type"        : car_type,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
