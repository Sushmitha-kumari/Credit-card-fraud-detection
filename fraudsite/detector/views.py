from django.shortcuts import render
import os
import pandas as pd
import joblib
from datetime import datetime

# This folder contains manage.py
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RF_MODEL_PATH = os.path.join(PROJECT_DIR, "saved_models", "rf_model.pkl")
TOP_RISKY_PATH = os.path.join(PROJECT_DIR, "saved_models", "top_risky_samples.csv")

model = joblib.load(RF_MODEL_PATH)

FEATURE_COLUMNS = [
    "cvv",
    "same_billing_shipping",
    "ip_risk_score",
    "browser_Chrome",
    "browser_Edge",
    "browser_Firefox",
    "browser_Safari",
    "device_type_Desktop",
    "device_type_Mobile",
    "device_type_Tablet",
    "time_of_day_Afternoon",
    "time_of_day_Evening",
    "time_of_day_Morning",
    "time_of_day_Night",
    "expiry_year",
]




def risk_bucket(prob: float):
    if prob < 0.20:
        return ("LOW", "low")
    elif prob < 0.50:
        return ("MEDIUM", "medium")
    elif prob < 0.80:
        return ("HIGH", "high")
    else:
        return ("VERY HIGH", "veryhigh")

def one_hot_browser(browser: str):
    return {
        "browser_Chrome": 1 if browser == "Chrome" else 0,
        "browser_Edge": 1 if browser == "Edge" else 0,
        "browser_Firefox": 1 if browser == "Firefox" else 0,
        "browser_Safari": 1 if browser == "Safari" else 0,
    }

def one_hot_device(device: str):
    return {
        "device_type_Desktop": 1 if device == "Desktop" else 0,
        "device_type_Mobile": 1 if device == "Mobile" else 0,
        "device_type_Tablet": 1 if device == "Tablet" else 0,
    }

def one_hot_time(time_of_day: str):
    return {
        "time_of_day_Morning": 1 if time_of_day == "Morning" else 0,
        "time_of_day_Afternoon": 1 if time_of_day == "Afternoon" else 0,
        "time_of_day_Evening": 1 if time_of_day == "Evening" else 0,
        "time_of_day_Night": 1 if time_of_day == "Night" else 0,
    }




def home(request):
    context = {}

    if "recent" not in request.session:
        request.session["recent"] = []

    # Top risky table (optional)
    if os.path.exists(TOP_RISKY_PATH):
        top_df = pd.read_csv(TOP_RISKY_PATH).sort_values("fraud_probability", ascending=False).head(10)
        top_df["confidence_pct"] = (top_df["fraud_probability"] * 100).round(2)
        context["top_risky"] = top_df.to_dict("records")
    else:
        context["top_risky"] = []

    if request.method == "POST":
        try:
            cvv = int(request.POST.get("cvv"))
            same_billing_shipping = int(request.POST.get("same_billing_shipping"))
            ip_risk_score = float(request.POST.get("ip_risk_score"))
            

            browser = request.POST.get("browser")
            device_type = request.POST.get("device_type")
            time_of_day = request.POST.get("time_of_day")
            expiry_year = int(request.POST.get("expiry_year") or 0)

            row = {
                "cvv": cvv,
                "same_billing_shipping": same_billing_shipping,
                "ip_risk_score": ip_risk_score,
            }
            row.update(one_hot_browser(browser))
            row.update(one_hot_device(device_type))
            row.update(one_hot_time(time_of_day))
            row["expiry_year"] = expiry_year

            df = pd.DataFrame([row], columns=FEATURE_COLUMNS)


            prob = float(model.predict_proba(df)[0, 1])
            confidence = round(prob * 100, 2)

            label, css = risk_bucket(prob)
            result_text = "FRAUD ⚠️" if prob >= 0.5 else "NOT FRAUD ✅"

            context.update({
                "result": result_text,
                "confidence": confidence,
                "risk_label": label,
                "risk_css": css,
                "input_summary": {
                    "cvv": cvv,
                    "same_billing_shipping": same_billing_shipping,
                    "ip_risk_score": ip_risk_score,
                    "browser": browser,
                    "device_type": device_type,
                    "time_of_day": time_of_day,
                }
            })

            recent = request.session["recent"]
            recent.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "confidence": confidence,
                "risk": label,
                "css": css,
                "result": result_text,
                "ip_risk_score": ip_risk_score,
                "device_type": device_type,
                "browser": browser,
                "time_of_day": time_of_day
            })
            request.session["recent"] = recent[-10:]
            request.session.modified = True

        except Exception as e:
            context["error"] = f"Error: {e}"

    # Always available (prevents template crash)
    if "input_summary" not in context:
        context["input_summary"] = {
            "cvv": "-",
            "same_billing_shipping": "-",
            "ip_risk_score": "-",
            "expiry_year": "-",
            "browser": "-",
            "device_type": "-",
            "time_of_day": "-"
        }

    context["recent"] = request.session.get("recent", [])[::-1]
    return render(request, "detector/home.html", context)
