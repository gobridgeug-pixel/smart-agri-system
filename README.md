# Smart Agri-Intelligence System

A crop recommendation website for smallholder farmers in Mukono, Luweero and Wakiso (Central Uganda). It uses a Random Forest model trained on a simulated dataset, with a Streamlit web interface.

> **Note:** All data in this project is simulated. Results are for demonstration only and have not been validated on real farms.

## Live website

**[smartagrisystem.streamlit.app](https://smartagrisystem.streamlit.app)**

## Features

- Create an account and log in
- Farmer Mode: simple questions about the farm
- Technical Mode: detailed soil, weather and nutrient values
- Crop recommendation with model scores
- History of past recommendations

## Crops covered

Maize, Beans, Groundnuts, Cassava and Sweet potatoes.

## Run it on your computer

**You need:** Python 3 ([download](https://www.python.org/downloads/)).

**Step 1.** Download the project (green **Code** button, then **Download ZIP**) and unzip it.

**Step 2.** Open a terminal in the project folder.

**Step 3.** Install the packages:

    pip install -r requirements.txt

**Step 4.** Start the app:

    streamlit run app.py

The app opens in your browser. If it does not, go to http://localhost:8501.

To stop the app, press `Ctrl+C` in the terminal.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit website |
| `models/crop_model_balanced.pkl` | Trained Random Forest model |
| `crop_rules.py` | Simulated crop rules |
| `generate_data_balanced.py` | Creates the simulated dataset (1,500 records, 300 per crop) |
| `requirements.txt` | Packages the app needs |
| `LICENSE` | MIT license text |

## Limitations

- The model learned from simulated data, so its accuracy applies to that data only.
- Drainage is not used as an input.
- The system has not been tested with farmers or extension officers.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Team

Tusiime Ivan, Nalumu Joyce, Awich Rosemary, Ainebyona Destiny, Anyorekire Kevin Johnson

Makerere University Business School, 2026
