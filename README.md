# Restaurant Analytics

A small project for exploring restaurant ratings, recommendations, cuisine
categories, and maps. It uses Yelp data, OpenStreetMap, a FastAPI service, and
basic MLOps tools.

This repository implements the four tasks in the
[original assignment](https://github.com/AshsmashR/ML-Tasks/blob/main/README.md):

- **Rating prediction:** clean and explore restaurant data, train regression
  models, and compare their results.
- **Recommendations:** combine restaurant similarity, user ratings, and
  clustering to suggest places.
- **Cuisine classification:** predict cuisine categories from restaurant data
  and review text. Results are still weak.
- **Geospatial analysis:** map Yelp and Astana restaurants, and build a global
  OSM map with clusters and category correlations. OSM processing is not yet
  complete.

## Set up

Use Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The Yelp dataset is not included. Download the
[Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/)
for educational use, save it as `data\yelp-open-dataset.zip`, then run:

```powershell
python -m scripts.prepare_yelp_dataset
python -m scripts.verify_data
```

## Run

```powershell
python -m src.train
python src\recommender.py
python src\cuisine_classifier.py
python src\geo_clustering.py
```

Start the prediction API with `uvicorn api.app:app --reload`, then open
<http://127.0.0.1:8000/docs>. The `/predict` endpoint accepts:

```json
{"features": [1200, 4, 2, 2, 1]}
```

The values are review count, category count, cuisine count, price range, and
open status. The API can fill in the last three values when omitted.

## Global map

The optional OpenStreetMap planet file is about 89 GB and takes time and disk
space to process. Put it at `data\planet-latest.osm.pbf`, then run:

```powershell
python -m scripts.prepare_osm_dataset --pbf data\planet-latest.osm.pbf
python src\geo_clustering.py
```

Maps are written to `reports\maps\`. Yelp covers 11 North American metro areas.
OSM shows mapped places, not restaurant demand, ratings, or quality.

## Results

- Rating model: RMSE 0.7308, MAE 0.5836, R² 0.2063.
- 82.9% of rating predictions are within one star; this is not accuracy.
- Cuisine model: 28.91% accuracy across 61 classes; results are still weak.
- Yelp data is for educational use. Check its current terms before sharing it.
  OSM data is licensed under ODbL.

Run tests with `python -m pytest -q`. To start the API and monitoring stack,
run `docker compose up --build -d`.

For a short file guide, see [PROJECT_CODE_GUIDE.md](./PROJECT_CODE_GUIDE.md).
