import logging
from pathlib import Path
from urllib.parse import quote



import joblib
import pandas as pd
import streamlit as st



import accounts



logger = logging.getLogger(__name__)




st.set_page_config(
    page_title="Smart Agri-Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "Smart Agri-Intelligence\n\n"
            "A web-based crop recommendation research prototype "
            "for Mukono, Luweero and Wakiso.\n\n"
            "Uses simulated data. No live sensor or weather connection."
        )
    },
)




WEBSITE_DIR = Path(__file__).resolve().parent
ROOT = WEBSITE_DIR.parent
IMAGES_DIR = WEBSITE_DIR / "images"
MODEL_PATH = ROOT / "models" / "crop_model_balanced.pkl"



DISTRICTS = ["Mukono", "Luweero", "Wakiso"]



SEASONS = [
    "First rains (Mar-May)",
    "Second rains (Sep-Nov)",
]



SOILS = [
    "Sandy",
    "Sandy loam",
    "Loamy",
    "Clay loam",
]



DRAINAGE = {
    "No, it drains": 3,
    "Sometimes": 2,
    "Yes, for long": 1,
}




# Embedded decorative SVG illustrations.
ILLUSTRATIONS = {
    "farmer": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 150 110">
            <ellipse cx="75" cy="97" rx="67" ry="7"
                    fill="#85AD76" fill-opacity=".35"/>
            <path d="M10 97H140" stroke="#7B945A" stroke-width="4"/>
            <circle cx="65" cy="27" r="10" fill="#B97B50"/>
            <path d="M48 23H83M56 21L59 11H72L77 21"
                 stroke="#CDA953" stroke-width="6"
                 fill="none" stroke-linejoin="round"/>
            <path d="M62 40L83 57L72 72L54 59Z" fill="#5B9271"/>
            <path d="M60 65L49 94M73 69L83 94"
                 stroke="#54708C" stroke-width="9"
                 stroke-linecap="round"/>
            <path d="M78 48L96 60L109 52"
                 stroke="#B97B50" stroke-width="7"
                 fill="none" stroke-linecap="round"/>
            <path d="M107 43L123 92"
                 stroke="#AA8155" stroke-width="5"/>
            <path d="M121 92H137"
                 stroke="#8A9BA6" stroke-width="6"/>
            <path d="M21 95V72
                    M21 82Q6 80 9 69Q21 68 21 82
                    M21 88Q37 85 34 75Q21 76 21 88"
                 fill="#7BA85A" stroke="#5E914B" stroke-width="2"/>
        </svg>
    """,
    "technical": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 150 110">
            <g transform="translate(65 53)" fill="#7BA8CE">
                <rect x="-9" y="-45" width="18" height="90" rx="4"/>
                <rect x="-45" y="-9" width="90" height="18" rx="4"/>
                <rect x="-9" y="-45" width="18" height="90"
                      rx="4" transform="rotate(45)"/>
                <rect x="-9" y="-45" width="18" height="90"
                      rx="4" transform="rotate(-45)"/>
                <circle r="35"/>
                <circle r="24" fill="#26445F"/>
                <path d="M-15 6A17 17 0 0 1 15 6"
                      fill="none" stroke="#B8D7E9" stroke-width="4"/>
                <path d="M0 7L10 -10"
                      stroke="#EAC773" stroke-width="4"
                      stroke-linecap="round"/>
                <circle cy="7" r="4" fill="#EAC773"/>
            </g>
            <path d="M113 70H137V96H113Z" fill="#96B9CE"/>
            <path d="M119 64V54M131 64V47M117 81H133M117 88H128"
                  stroke="#5E8DAF" stroke-width="3"/>
        </svg>
    """,
    "input": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#77A16D" stroke-width="2.5">
            <rect x="9" y="7" width="23" height="29" rx="4"/>
            <rect x="15" y="4" width="11" height="7"
                  rx="2" fill="#77A16D"/>
            <path d="M15 18H26M15 24H26M15 30H22"/>
        </svg>
    """,
    "analysis": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#7BA8CE" stroke-width="3"
             stroke-linecap="round">
            <path d="M7 5V34H35M14 27V21M22 27V14M30 27V8"/>
        </svg>
    """,
    "consult": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#C5A055" stroke-width="2.5"
             stroke-linejoin="round">
            <path d="M5 6H29V23H15L8 29V23H5Z"/>
            <path d="M17 27H27L33 33V27H36V14H33"/>
            <path d="M11 12H23M11 17H20"/>
        </svg>
    """,
    "seedling": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#7CAB6B" stroke-width="2.5"
             stroke-linecap="round" stroke-linejoin="round">
            <path d="M20 35V18
                    M20 25C9 25 6 18 6 10C16 10 20 16 20 25Z
                    M20 19C20 9 25 5 35 5C35 15 29 19 20 19Z
                    M9 36H31"/>
        </svg>
    """,
    "rain": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#7DA8C6" stroke-width="2.5"
             stroke-linecap="round">
            <path d="M10 24C1 24 2 12 11 12
                    C14 2 29 4 30 14C39 14 39 24 31 24Z
                    M12 29L10 34M21 29L19 34M30 29L28 34"/>
        </svg>
    """,
    "temperature": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#C18D69" stroke-width="2.5"
             stroke-linecap="round">
            <path d="M16 24V9A5 5 0 0 1 26 9
                    V24A9 9 0 1 1 16 24Z"/>
            <path d="M21 14V29"/>
            <circle cx="21" cy="30" r="3" fill="#C18D69"/>
        </svg>
    """,
    "ph": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#BC9D58" stroke-width="2.5"
             stroke-linejoin="round">
            <path d="M14 5H26M17 5V17L7 32
                    Q5 36 10 36H30Q35 36 33 32L23 17V5
                    M12 27H28"/>
        </svg>
    """,
    "humidity": """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"
             fill="none" stroke="#AA90C2" stroke-width="2.5"
             stroke-linecap="round">
            <path d="M20 4C16 12 7 19 7 26
                    A13 13 0 0 0 33 26C33 19 24 12 20 4Z"/>
            <path d="M13 26Q13 32 19 32"/>
        </svg>
    """,
}




BASE_CSS = """
<style>
[data-testid="stToolbar"] a[href*="github.com"] {
    display: none !important;
}

[data-testid="stToolbar"] button[aria-label*="Deploy" i],
[data-testid="stToolbar"] button[aria-label*="Edit" i],
[data-testid="stToolbar"] button[aria-label*="Share" i],
[data-testid="stToolbar"] button[aria-label*="Star" i],
[data-testid="stToolbar"] button[aria-label*="Favorite" i],
[data-testid="stToolbar"] button[title*="Deploy" i],
[data-testid="stToolbar"] button[title*="Edit" i],
[data-testid="stToolbar"] button[title*="Share" i],
[data-testid="stToolbar"] button[title*="Star" i],
[data-testid="stToolbar"] button[title*="Favorite" i] {
    display: none !important;
}

.block-container {
    padding-top: 0.8rem;
    padding-bottom: 1.5rem;
}



.st-key-home_hero,
.st-key-page_banner {
    background:
        radial-gradient(
            circle at top right,
            rgba(233, 199, 114, 0.22),
            transparent 45%
        ),
        #173F32;
    border: 1px solid #3D7358;
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 24px;
}



.st-key-home_hero h1,
.st-key-home_hero h2,
.st-key-home_hero h3,
.st-key-home_hero p,
.st-key-page_banner h1,
.st-key-page_banner h2,
.st-key-page_banner h3,
.st-key-page_banner p {
    color: #F4F8EF;
}



.st-key-farmer_intro,
.st-key-technical_intro,
.st-key-step_one,
.st-key-step_two,
.st-key-step_three,
.st-key-coverage,
.st-key-metric_rain,
.st-key-metric_temp,
.st-key-metric_ph,
.st-key-metric_humidity {
    border: 1px solid color-mix(
        in srgb, var(--text-color) 18%, transparent
    );
    border-radius: 17px;
    padding: 22px;
}



.st-key-farmer_intro,
.st-key-step_one,
.st-key-metric_rain {
    background: color-mix(
        in srgb, #64A15C 15%, var(--background-color)
    );
    border-top: 4px solid #65A261;
}



.st-key-technical_intro,
.st-key-step_two,
.st-key-metric_temp {
    background: color-mix(
        in srgb, #568FC2 15%, var(--background-color)
    );
    border-top: 4px solid #6598CA;
}



.st-key-step_three,
.st-key-metric_ph {
    background: color-mix(
        in srgb, #CCA44E 15%, var(--background-color)
    );
    border-top: 4px solid #CBA651;
}



.st-key-metric_humidity {
    background: color-mix(
        in srgb, #9C79BD 15%, var(--background-color)
    );
    border-top: 4px solid #A488C3;
}



.st-key-mode_panel,
.st-key-input_panel,
.st-key-score_panel,
.st-key-about_scope {
    background: var(--secondary-background-color);
    border: 1px solid color-mix(
        in srgb, var(--text-color) 18%, transparent
    );
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 20px;
}



.st-key-result_panel {
    background: color-mix(
        in srgb, #69A35F 19%, var(--background-color)
    );
    border: 1px solid #6B9864;
    border-left: 6px solid #65A261;
    border-radius: 17px;
    padding: 25px;
    margin-bottom: 20px;
}



.st-key-project_note {
    background: color-mix(
        in srgb, #D2A747 14%, var(--background-color)
    );
    border: 1px solid color-mix(
        in srgb, #D2A747 60%, var(--background-color)
    );
    border-left: 5px solid #CBA651;
    border-radius: 14px;
    padding: 20px;
    margin-top: 18px;
}



.st-key-coverage {
    background: var(--secondary-background-color);
    margin-top: 22px;
}



.st-key-slideshow_frame img {
    height: 230px;
    width: 100%;
    object-fit: cover;
    border-radius: 18px;
}



.st-key-farmer_intro::before,
.st-key-technical_intro::before {
    content: "";
    display: block;
    width: 132px;
    height: 100px;
    margin-bottom: 12px;
    background-repeat: no-repeat;
    background-position: left center;
    background-size: contain;
}



.st-key-step_one::before,
.st-key-step_two::before,
.st-key-step_three::before,
.st-key-result_panel::before,
.st-key-metric_rain::before,
.st-key-metric_temp::before,
.st-key-metric_ph::before,
.st-key-metric_humidity::before {
    content: "";
    display: block;
    width: 38px;
    height: 38px;
    margin-bottom: 12px;
    background-repeat: no-repeat;
    background-position: center;
    background-size: contain;
}



.stButton > button {
    background-color: #2F7D4F;
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    font-weight: 600;
}



.stButton > button:hover {
    background-color: #256641;
    color: #FFFFFF;
}



@media (max-width: 640px) {
    .st-key-home_hero,
    .st-key-page_banner,
    .st-key-input_panel,
    .st-key-mode_panel,
    .st-key-score_panel {
        padding: 18px;
    }



    .st-key-slideshow_frame img {
        height: 170px;
    }
}
</style>
"""




st.markdown(BASE_CSS, unsafe_allow_html=True)




ILLUSTRATION_TARGETS = {
    "farmer_intro": "farmer",
    "technical_intro": "technical",
    "step_one": "input",
    "step_two": "analysis",
    "step_three": "consult",
    "result_panel": "seedling",
    "metric_rain": "rain",
    "metric_temp": "temperature",
    "metric_ph": "ph",
    "metric_humidity": "humidity",
}




illustration_rules = []



for container_key, illustration_name in ILLUSTRATION_TARGETS.items():
    svg = ILLUSTRATIONS[illustration_name]
    uri = "data:image/svg+xml," + quote(svg, safe="")



    illustration_rules.append(
        f'.st-key-{container_key}::before '
        f'{{background-image: url("{uri}");}}'
    )



st.markdown(
    "<style>" + "\n".join(illustration_rules) + "</style>",
    unsafe_allow_html=True,
)




# The rest of the app is accessible only after login.
accounts.require_login()




# Send users directly to the Home page after logging in.
if "page" not in st.session_state:
    st.session_state["page"] = "Home"




@st.cache_resource
def load_model():
    saved_model, columns = joblib.load(MODEL_PATH)
    return saved_model, list(columns)




try:
    model, feature_names = load_model()
except Exception:
    logger.exception("Failed to load crop model from %s", MODEL_PATH)
    st.error("The saved crop model could not be loaded.")
    st.stop()




HAS_DRAINAGE = "drainage_score" in feature_names




CROP_IMAGES = {
    "Maize": IMAGES_DIR / "maize.jpg",
    "Cassava": IMAGES_DIR / "cassava.jpg",
    "Beans": IMAGES_DIR / "beans.jpg",
    "Sweet potatoes": IMAGES_DIR / "sweet_potatoes.jpg",
    "Groundnuts": IMAGES_DIR / "groundnuts.jpeg",
}



def show_crop_photo(crop_name):
    image_path = CROP_IMAGES.get(crop_name)


    if image_path and image_path.exists():
        st.image(str(image_path), use_container_width=True)
    else:
        st.caption("Crop photo not available.")




def navigate(page):
    st.session_state["page"] = page




def open_farmer():
    st.session_state["input_mode"] = "Farmer Mode"
    navigate("Crop Recommendation")




def open_technical():
    st.session_state["input_mode"] = "Technical Mode"
    navigate("Crop Recommendation")




def predict(values, mode):
    state_key = f"result_{mode}"



    try:
        encoded = pd.get_dummies(pd.DataFrame([values]))



        missing_numeric = [
            name
            for name in feature_names
            if name not in encoded.columns
            and not name.startswith(
                ("district_", "season_", "soil_type_")
            )
        ]



        if missing_numeric:
            raise ValueError(
                "Unsupported model input columns: "
                + ", ".join(missing_numeric)
            )



        for field in ("district", "season", "soil_type"):
            category_columns = [
                name
                for name in feature_names
                if name.startswith(field + "_")
            ]



            selected = f"{field}_{values[field]}"



            if category_columns and selected not in category_columns:
                raise ValueError(
                    f"The saved feature list does not contain "
                    f"{field}={values[field]!r}. "
                    "Check the training encoding before continuing."
                )



        encoded = encoded.reindex(
            columns=feature_names,
            fill_value=0,
        )



        prediction = model.predict(encoded)[0]
        scores = []



        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(encoded)[0]



            scores = sorted(
                zip(model.classes_, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )[:3]



        st.session_state[state_key] = {
            "crop": str(prediction),
            "scores": scores,
            "inputs": dict(values),
        }



    except Exception:
        logger.exception("Crop prediction failed for mode=%s", mode)
        st.session_state.pop(state_key, None)
        st.error(
            "The prediction could not be completed. "
            "Please check your inputs and try again."
        )
        return



    # History-saving problems must not erase a successful prediction.
    try:
        accounts.save_prediction(
            mode,
            values,
            str(prediction),
        )
    except Exception:
        st.warning(
            "The prediction succeeded, but it could not be saved "
            "to your history. Your result is still shown below."
        )
    else:
        st.success("Prediction saved to My Recommendations.")




def show_metrics(result, mode):
    st.subheader("Submitted conditions")



    if mode == "Farmer Mode":
        source = "Demonstration / rule-assigned"
    else:
        source = "Manually entered"



    st.caption(
        f"{source} values from the last submitted form—not live readings."
    )



    values = result["inputs"]



    metrics = [
        (
            "metric_rain",
            "Rainfall",
            f"{values['rainfall_mm']} mm",
        ),
        (
            "metric_temp",
            "Temperature",
            f"{values['temperature_c']:g} °C",
        ),
        (
            "metric_ph",
            "Soil pH",
            f"{values['ph']:g}",
        ),
        (
            "metric_humidity",
            "Humidity",
            f"{values['humidity']:g}%",
        ),
    ]



    for column, (key, label, value) in zip(st.columns(4), metrics):
        with column:
            with st.container(key=key):
                st.metric(label, value)




def show_result(mode):
    result = st.session_state.get(f"result_{mode}")



    with st.container(key="result_panel"):
        st.caption(f"{mode.upper()} / MODEL OUTPUT")



        if result is None:
            st.subheader("Your result will appear here")
            st.write(
                f"Submit the {mode} form to generate a crop prediction."
            )
        else:
            st.caption("RECOMMENDED CROP")
            st.header(result["crop"])
            show_crop_photo(result["crop"])



            st.write(
                f"{result['inputs']['district']} · "
                f"{result['inputs']['soil_type']}"
            )



            st.caption(result["inputs"]["season"])
            st.caption("Based on the last submitted form.")



    if result is not None:
        with st.container(key="score_panel"):
            st.subheader("Top model scores")



            if result["scores"]:
                for crop, probability in result["scores"]:
                    probability = float(probability)



                    st.write(f"{crop} — {probability:.1%}")
                    st.progress(
                        max(0.0, min(1.0, probability))
                    )



                st.caption(
                    "Model class probabilities—not verified suitability, "
                    "expected yield or a guarantee of success."
                )
            else:
                st.write(
                    "This model does not provide class probabilities."
                )



            with st.expander("View all submitted model inputs"):
                table = pd.DataFrame(
                    [
                        {
                            "Input": name,
                            "Value": str(value),
                        }
                        for name, value in result["inputs"].items()
                    ]
                )



                st.dataframe(
                    table,
                    hide_index=True,
                )



    with st.container(key="project_note"):
        st.markdown("#### Research prototype")
        st.write(
            "Developed using simulated data. Confirm planting decisions "
            "with a local agricultural extension officer."
        )




def farmer_form():
    st.subheader("Tell us about your farm")
    st.caption("Simple questions. No technical measurements required.")



    with st.form("farmer_form"):
        left, right = st.columns(2)



        with left:
            district = st.selectbox(
                "Where is your farm?",
                DISTRICTS,
                key="farmer_district",
            )



            soil = st.selectbox(
                "How does your soil feel?",
                SOILS,
                key="farmer_soil",
            )



            irrigation = st.selectbox(
                "Can you water during dry days?",
                ["No", "A little", "Yes"],
                key="farmer_irrigation",
            )



        with right:
            season = st.selectbox(
                "When do you want to plant?",
                SEASONS,
                key="farmer_season",
            )



            drainage = st.selectbox(
                "After rain, does water stay?",
                list(DRAINAGE),
                key="farmer_drainage",
            )



        st.info(
            "This mode uses demonstration values for unmeasured inputs, "
            "including fixed nutrients: N=60, P=40 and K=50."
        )



        submitted = st.form_submit_button(
            "Recommend a crop",
            type="primary",
        )



    if submitted:
        rainfall = {
            "Mukono": 850,
            "Luweero": 800,
            "Wakiso": 900,
        }[district]



        # Demonstration rules retained from the existing prototype.
        # These are not a physical rainfall or irrigation model.
        if drainage == "Yes, for long":
            rainfall -= 100



        if irrigation != "No":
            rainfall += 100



        values = {
            "district": district,
            "season": season,
            "soil_type": soil,
            "ph": 6.2 if soil in ["Loamy", "Sandy loam"] else 5.8,
            "rainfall_mm": rainfall,
            "temperature_c": 24 if season == SEASONS[0] else 23,
            "humidity": 75,
            "N": 60,
            "P": 40,
            "K": 50,
        }



        if HAS_DRAINAGE:
            values["drainage_score"] = DRAINAGE[drainage]



        predict(values, "Farmer Mode")




def technical_form():
    st.subheader("Enter detailed conditions")
    st.caption(
        "Enter values manually. This form is not connected to sensors."
    )



    with st.form("technical_form"):
        left, right = st.columns(2)



        with left:
            district = st.selectbox(
                "District",
                DISTRICTS,
                key="tech_district",
            )



            soil = st.selectbox(
                "Soil type",
                SOILS,
                key="tech_soil",
            )



            ph = st.number_input(
                "Soil pH",
                min_value=4.0,
                max_value=9.0,
                value=6.2,
                step=0.1,
                key="tech_ph",
            )



            nitrogen = st.number_input(
                "Nitrogen (N)",
                min_value=0,
                max_value=200,
                value=60,
                key="tech_nitrogen",
            )



            phosphorus = st.number_input(
                "Phosphorus (P)",
                min_value=0,
                max_value=150,
                value=40,
                key="tech_phosphorus",
            )



            potassium = st.number_input(
                "Potassium (K)",
                min_value=0,
                max_value=200,
                value=50,
                key="tech_potassium",
            )



        with right:
            season = st.selectbox(
                "Season",
                SEASONS,
                key="tech_season",
            )



            drainage = st.selectbox(
                "After rain, does water stay?",
                list(DRAINAGE),
                disabled=not HAS_DRAINAGE,
                key="tech_drainage",
            )



            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=200,
                max_value=1500,
                value=850,
                key="tech_rainfall",
            )



            temperature = st.number_input(
                "Temperature (°C)",
                min_value=10.0,
                max_value=40.0,
                value=24.0,
                step=0.1,
                key="tech_temperature",
            )



            humidity = st.number_input(
                "Relative humidity (%)",
                min_value=20,
                max_value=100,
                value=75,
                key="tech_humidity",
            )



        st.caption(
            "Input ranges follow the previous demonstration form. "
            "Nutrient units and rainfall accumulation period still "
            "need verification against the training data."
        )



        if not HAS_DRAINAGE:
            st.caption(
                "Drainage is disabled because drainage_score "
                "is absent from the saved feature list."
            )



        submitted = st.form_submit_button(
            "Run technical prediction",
            type="primary",
        )



    if submitted:
        values = {
            "district": district,
            "season": season,
            "soil_type": soil,
            "ph": ph,
            "rainfall_mm": rainfall,
            "temperature_c": temperature,
            "humidity": humidity,
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
        }



        if HAS_DRAINAGE:
            values["drainage_score"] = DRAINAGE[drainage]



        predict(values, "Technical Mode")




PAGES = [
    "Home",
    "Crop Recommendation",
    "My Recommendations",
    "About the Project",
]



if st.session_state.get("page") not in PAGES:
    st.session_state["page"] = "Home"




with st.sidebar:
    st.title("Smart Agri")
    st.caption("AGRICULTURE · DATA · POSSIBILITY")
    st.divider()



    accounts.account_sidebar()



    page = st.radio(
        "Explore",
        PAGES,
        key="page",
    )



    st.divider()
    st.markdown("#### Project coverage")
    st.write("Mukono · Luweero · Wakiso")



    st.markdown("#### Model status")
    st.success("Saved model loaded")
    st.caption("Simulated training data. No live sensors.")




# Top navigation bar
st.markdown("### Smart Agri-Intelligence")


nav_home, nav_farmer, nav_technical, nav_history, nav_about = st.columns(
    5,
    gap="small",
)


with nav_home:
    if st.button(
        "Home",
        use_container_width=True,
        key="top_nav_home",
    ):
        st.session_state["page"] = "Home"
        st.rerun()


with nav_farmer:
    if st.button(
        "Farmer Mode",
        use_container_width=True,
        key="top_nav_farmer",
    ):
        st.session_state["input_mode"] = "Farmer Mode"
        st.session_state["page"] = "Crop Recommendation"
        st.rerun()


with nav_technical:
    if st.button(
        "Technical Mode",
        use_container_width=True,
        key="top_nav_technical",
    ):
        st.session_state["input_mode"] = "Technical Mode"
        st.session_state["page"] = "Crop Recommendation"
        st.rerun()


with nav_history:
    if st.button(
        "My Recommendations",
        use_container_width=True,
        key="top_nav_history",
    ):
        st.session_state["page"] = "My Recommendations"
        st.rerun()


with nav_about:
    if st.button(
        "About",
        use_container_width=True,
        key="top_nav_about",
    ):
        st.session_state["page"] = "About the Project"
        st.rerun()


st.divider()




if page == "Home":
    with st.container(key="home_hero"):
        @st.fragment(run_every="3s")
        def show_slideshow():
            slideshow_images = [
                IMAGES_DIR / "farm_work.jpg",
                IMAGES_DIR / "sunny_farm.jpg",
                IMAGES_DIR / "hilly_view_bananas.jpg",
                IMAGES_DIR / "farmers_at_work.jpg",
                IMAGES_DIR / "soil_in_bucket.jpg",
                IMAGES_DIR / "irrigation.jpg",
                IMAGES_DIR / "test_kit.jpg",
                IMAGES_DIR / "happy_woman.jpg",
            ]


            available_images = [
                str(image) for image in slideshow_images
                if image.exists()
            ]


            if not available_images:
                st.caption("Farm photos are not available.")
                return


            slide_number = st.session_state.get(
                "slideshow_index",
                0,
            )


            slide_number = slide_number % len(available_images)


            with st.container(key="slideshow_frame"):
                st.image(
                    available_images[slide_number],
                    use_container_width=True,
                )


            st.session_state["slideshow_index"] = (
                slide_number + 1
            )


        show_slideshow()


        st.caption("SMART AGRI-INTELLIGENCE / CENTRAL UGANDA")
        st.title("Your land. Your season.")
        st.subheader("A more informed starting point for planting.")



        st.write(
            "Explore crop recommendations using soil and weather "
            "conditions through a simple research prototype."
        )



        st.button(
            "Open Farmer Mode",
            on_click=open_farmer,
            key="home_open_farmer",
        )



    st.subheader("Choose the experience that fits your information")



    farmer_card, technical_card = st.columns(
        2,
        gap="large",
    )



    with farmer_card:
        with st.container(key="farmer_intro"):
            st.caption("SIMPLE INPUTS")
            st.subheader("Farmer Mode")



            st.write(
                "Answer everyday questions about your farm, soil, "
                "drainage and watering options."
            )



            st.caption(
                "Unmeasured inputs use fixed and rule-assigned "
                "demonstration values."
            )



            st.button(
                "Open Farmer Mode",
                on_click=open_farmer,
                key="farmer_card_open_farmer",
            )



    with technical_card:
        with st.container(key="technical_intro"):
            st.caption("DETAILED INPUTS")
            st.subheader("Technical Mode")



            st.write(
                "Manually enter nutrients, pH, rainfall, temperature "
                "and humidity to test model predictions."
            )



            st.caption(
                "Designed for simulation and testing, "
                "not automatic sensor collection."
            )



            st.button(
                "Open Technical Mode",
                on_click=open_technical,
                key="technical_card_open_technical",
            )



    st.write("")
    st.subheader("How it works")



    steps = [
        (
            "step_one",
            "01 / INPUT",
            "Describe the conditions",
            "Choose simple farm questions or detailed manual inputs.",
        ),
        (
            "step_two",
            "02 / EXPLORE",
            "Review the prediction",
            "See the predicted crop and available model class scores.",
        ),
        (
            "step_three",
            "03 / CONFIRM",
            "Discuss your next step",
            "Check the result with a local extension officer.",
        ),
    ]



    for column, (key, number, title, text) in zip(
        st.columns(3, gap="large"),
        steps,
    ):
        with column:
            with st.container(key=key):
                st.caption(number)
                st.markdown(f"#### {title}")
                st.write(text)



    with st.container(key="coverage"):
        st.markdown("#### Designed around Central Uganda")
        st.write("Project coverage: Mukono · Luweero · Wakiso")



        st.caption(
            "Research prototype using simulated data—not a validated "
            "agronomic decision service."
        )




elif page == "My Recommendations":
    accounts.show_history()




elif page == "Crop Recommendation":
    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / RECOMMENDATIONS")
        st.title("Explore your next crop")



        st.write(
            "Choose an input mode, submit your conditions "
            "and review the model output."
        )



    with st.container(key="mode_panel"):
        st.markdown("#### Choose your input mode")



        mode = st.radio(
            "Input experience",
            ["Farmer Mode", "Technical Mode"],
            horizontal=True,
            key="input_mode",
        )



        if mode == "Farmer Mode":
            st.caption(
                "ACTIVE: Simple farm questions with demonstration "
                "values for unmeasured conditions."
            )
        else:
            st.caption(
                "ACTIVE: Detailed soil and weather inputs "
                "entered manually."
            )



    input_column, output_column = st.columns(
        [1.35, 1],
        gap="large",
    )



    with input_column:
        with st.container(key="input_panel"):
            if mode == "Farmer Mode":
                farmer_form()
            else:
                technical_form()



    with output_column:
        show_result(mode)



    result = st.session_state.get(f"result_{mode}")



    if result is not None:
        st.divider()
        show_metrics(result, mode)



        st.caption(
            "These cards show the last submitted values. "
            "Submit the form again to update them."
        )




else:
    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / ABOUT")
        st.title("Built around the farmer")



        st.write(
            "A web-based research prototype exploring seasonal "
            "crop recommendations for Central Uganda."
        )



    with st.container(key="about_scope"):
        st.subheader("Purpose of the study")



        st.write(
            "To design and develop a web-based crop recommendation "
            "prototype for smallholder farmers in Mukono, Luweero "
            "and Wakiso, using soil and weather inputs."
        )



        first, second = st.columns(2, gap="large")



        with first:
            st.markdown("#### What the system does")



            st.write(
                "- Provides local account registration and login.\n"
                "- Provides Farmer and Technical input modes.\n"
                "- Runs an existing saved crop model.\n"
                "- Displays predictions and available model scores.\n"
                "- Shows submitted model inputs.\n"
                "- Saves predictions under the logged-in account."
            )



        with second:
            st.markdown("#### Current limitations")



            st.write(
                "- Developed with simulated training data.\n"
                "- Does not collect live sensor readings.\n"
                "- Does not retrieve weather forecasts.\n"
                "- Farmer Mode uses demonstration assumptions.\n"
                "- Real-world agronomic accuracy is not established.\n"
                "- Account security has not been formally audited.\n"
                "- No password recovery or email verification."
            )



        with st.expander("Technical information"):
            st.write("Saved features:", len(feature_names))



            st.write(
                "Drainage feature:",
                "Included" if HAS_DRAINAGE else "Not included",
            )



            st.caption(
                "The application uses 'Luweero' consistently. "
                "Some earlier report drafts used 'Luwero'."
            )



            st.caption(
                "Accounts and prediction history are stored in "
                "data/smart_agri.db. Use demonstration accounts "
                "during prototype testing."
            )



    with st.container(key="project_note"):
        st.markdown("#### Important interpretation")



        st.write(
            "Model scores are not crop-yield forecasts or verified "
            "suitability percentages. Nutrient units, rainfall period "
            "and the demonstration input rules still need review."
        )




st.divider()



st.caption(
    "Smart Agri-Intelligence · Research prototype · "
    "Simulated data · No live sensor connection"
)