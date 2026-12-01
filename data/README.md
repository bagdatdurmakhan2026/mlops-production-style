# Local data

Keep downloaded and generated datasets in this folder. They are not normally
committed to Git.

## Yelp

Download the [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/)
for educational use, save it as `yelp-open-dataset.zip`, then run this from
the project root:

```powershell
python -m scripts.prepare_yelp_dataset
python -m scripts.verify_data
```

The script creates:

- `yelp-restaurants.csv` — restaurant details, ratings, and coordinates.
- `yelp-restaurant-reviews.csv` — user ratings for recommendations.
- `yelp-restaurant-review-text.csv.gz` — review text for classification.

Yelp covers 11 North American metro areas. Check its current terms before
sharing source or generated data.

## OpenStreetMap

Download the planet PBF from the
[official OSM site](https://planet.openstreetmap.org/pbf/) to this folder.
The current file is about 89 GB and needs extra time and disk space to process:

```powershell
python -m scripts.prepare_osm_dataset --pbf data\planet-latest.osm.pbf
```

This creates `osm-global-food-places.csv.gz`. Run
`python src\geo_clustering.py` to build the map. OSM tags are incomplete and
do not include Yelp-style ratings or reviews. OSM data uses the
[ODbL](https://www.openstreetmap.org/copyright); follow its attribution and
share-alike requirements.

## Astana

`zomato_astana_dirty_full.csv` is kept separate from Yelp. Its source and
licence have not been verified. If GPS coordinates are missing, the map uses
clearly labelled demo coordinates.
