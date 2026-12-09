# AutoValue — Used Vehicle Price Estimator

AutoValue is a Streamlit dashboard that estimates used car and bike resale prices in India from real, locally supplied datasets. It compares three scikit-learn regression models, reports held-out performance, and offers an asking-price deal checker.

> **Data and model status:** This repository does not include real vehicle listings or pretrained models. Add real datasets before training. `dataset/interface_sample.csv` contains invented examples for checking the interface only; the trainer explicitly refuses that file and the sample must never be treated as market data.

## Features

- Independent car and bike data/model workflows.
- Dataset cleanup for missing values, duplicates, bad numeric values, and common Kaggle column names.
- Linear Regression, Decision Tree, and Random Forest model comparison.
- Train/validation/test separation with preprocessing fit only inside the training pipelines.
- MAE, RMSE, R², actual-versus-predicted plot, and supported model feature importance.
- Dataset-driven prediction fields, estimated price range, and FAIR DEAL / HIGH PRICE / LOW PRICE checker.
- Interactive price, year, distance, brand, and fuel insights.
- Responsive Streamlit interface with clear missing-data and model status.

## Technologies

Python, Pandas, NumPy, scikit-learn, Streamlit, Matplotlib, Seaborn, Plotly, and Joblib.

## Project layout

```text
app.py
train.py
requirements.txt
README.md
dataset/
  cars.csv                  # add a real dataset
  bikes.csv                 # add a real dataset
  interface_sample.csv      # synthetic UI-only sample; never for training
models/                     # trained artifacts are created here
utils/
  preprocessing.py
  prediction.py
  visualization.py
tests/
  test_autovalue.py
```

## Dataset setup

Preferred source pages:

- Cars: [CarDekho Vehicle dataset (version 4)](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho). Kaggle lists the Open Database License (ODbL) for the database and Database Contents License (DbCL) for the contents.
- Bikes: [Used Bikes Prices in India](https://www.kaggle.com/datasets/saisaathvik/used-bikes-prices-in-india), a roughly 32,000-row Droom.in scrape. Kaggle lists CC0.

The direct Kaggle archive endpoint did not provide an anonymous download in this environment. A pinned, publicly accessible GitHub mirror is available for each dataset, so you can set up both files without Kaggle credentials:

```powershell
python dataset\download_datasets.py
```

The script downloads only the CSVs, validates their headers, reports row count and SHA-256, and refuses to overwrite existing files unless `--force` is provided. Sources are commit-pinned mirrors: [CarDekho CSV](https://github.com/AylinManav/car-price-prediction/blob/d8b7acc3bd9a07a5323d1e41ed4ccfe83eed0086/data/CAR%20DETAILS%20FROM%20CAR%20DEKHO.csv) and [bike CSV](https://github.com/MautKaFarishta/Used_Bike_Price_Prediction/blob/75c16f7b94cfbf7e286f9a03ef99179facfec05b/Used_Bikes.csv). The bike mirror repository identifies Kaggle as its source; the car mirror has the exact filename and byte size listed for Kaggle version 4. Review the upstream licenses and terms before redistributing either dataset.

If you prefer official Kaggle downloads, sign into Kaggle, open the source pages above, click **Download**, and extract `CAR DETAILS FROM CAR DEKHO.csv` (cars) and `Used_Bikes.csv` (bikes) to `dataset\`. Rename them to `cars.csv` and `bikes.csv`.

The recommended common schema is:

| Column | Meaning |
| --- | --- |
| `price_inr` | Listing/resale price in Indian rupees (required target) |
| `year` | Manufacturing year (cars) |
| `age` | Vehicle age in years (bike source) |
| `km_driven` | Odometer distance in kilometres |
| `brand` | Vehicle make/brand |
| `fuel` | Fuel type |
| `transmission` | Transmission type (usually cars) |
| `owner` | Ownership history |
| `power` | Engine power/displacement (bike source) |
| `city` | Listing city (bike source) |

Only the target and one supported feature are required, but useful estimates need representative data and several relevant features. The app displays only the fields available in the trained model.

Common columns are recognized, including `Year`, `Kms_Driven`, `Driven_Kms`, `Fuel_Type`, `Transmission`, `Owner`, bike `age`, `power`, and `city`. For CarDekho, the first word of `name` is used as a broad make/brand category when no dedicated brand column exists. The selected CarDekho file's `selling_price` is in INR; bike `price` is also in INR. The historical CarDekho column exactly named `Selling_Price` is interpreted as lakhs and converted to INR; other target columns such as `price_inr`, `price`, and lowercase `selling_price` are expected to already be in INR. Check and convert units before training—do not mix rupees and lakhs.

The bike source has `bike_name`, `brand`, `price`, `city`, `kms_driven`, `owner`, `age`, and `power`; it has no fuel-type or manufacturing-year column. AutoValue trains it with the available age and bike features and shows no unsupported fuel input. Its age chart replaces the manufacturing-year chart for this dataset.

Datasets must contain real, appropriately licensed records. Do not copy the synthetic UI sample into either training CSV. A dataset with fewer than 10 usable rows is refused because it cannot provide separate train, validation, and test splits.

## Installation

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train models

After adding one or both real datasets:

```powershell
python train.py
```

Or train only one vehicle:

```powershell
python train.py --vehicle car
python train.py --vehicle bike
```

Use `--dataset C:\path\to\your.csv` with one selected vehicle to train from a custom CSV. The model artifacts are written to `models/car_model.joblib` and `models/bike_model.joblib`. The selected model is chosen by validation MAE; MAE, RMSE, and R² shown in the app are calculated on the separate held-out test split. Preprocessors are inside each model pipeline, so imputing, encoding, and scaling are fitted only on training data.

The price interval uses the selected model's 90th-percentile absolute validation residual. It is an empirical estimate, not a statistically guaranteed confidence interval or a promise of sale price. With small datasets, all reported metrics and ranges can be unstable.

Joblib artifacts use Python pickle serialization. Only load model files created by your own trusted local training run; never load an untrusted `.joblib` file.

## Run the application

```powershell
python -m streamlit run app.py
```

Use the sidebar to select Car or Bike and navigate between Home, Price Prediction, Data Insights, and Model Performance. The app can start without datasets or model files; it explains which local files are needed, but it does not invent estimates or model metrics.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The training tests use generated records only as temporary test fixtures. They do not create or claim real-world training data.

## Screenshots

Screenshots will be added after running the application with real datasets and trained models.

## Important note

AutoValue is an educational decision-support tool, not a professional valuation. Inspect the vehicle, verify ownership and registration documents, and check accident and service history. A low asking price is not automatically a good deal.
