import csv
import gzip
import json
import math
import tarfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARCHIVE_PATH = DATA_DIR / "yelp-open-dataset.zip"
BUSINESSES_PATH = DATA_DIR / "yelp-restaurants.csv"
INTERACTIONS_PATH = DATA_DIR / "yelp-restaurant-reviews.csv"
REVIEW_TEXT_PATH = DATA_DIR / "yelp-restaurant-review-text.csv.gz"
BUSINESS_MEMBER_SUFFIX = "yelp_academic_dataset_business.json"
REVIEW_MEMBER_SUFFIX = "yelp_academic_dataset_review.json"
BUSINESS_FIELDS = (
    "business_id",
    "name",
    "address",
    "city",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "price_range",
    "categories",
    "cuisines",
)
INTERACTION_FIELDS = ("user_id", "business_id", "rating", "date")
REVIEW_TEXT_FIELDS = ("business_id", "text")


def _find_direct_member(archive, suffix):
    candidates = [
        name for name in archive.namelist()
        if Path(name).name.endswith(suffix)
    ]
    if len(candidates) > 1:
        raise ValueError(
            f"Expected at most one {suffix} in Yelp archive, found {len(candidates)}."
        )
    return candidates[0] if candidates else None


def _parse_object(line, member_name):
    try:
        value = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON line in {member_name}.") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {member_name}.")
    return value


def _price_range(attributes):
    if not isinstance(attributes, dict):
        return ""
    value = attributes.get("RestaurantsPriceRange2")
    if value is None:
        return ""
    try:
        price = int(value)
    except (TypeError, ValueError):
        return ""
    return price if 1 <= price <= 4 else ""


def _restaurant_record(business):
    categories = [
        category.strip()
        for category in str(business.get("categories") or "").split(",")
        if category.strip()
    ]
    if not any(category.casefold() == "restaurants" for category in categories):
        return None

    try:
        latitude = float(business["latitude"])
        longitude = float(business["longitude"])
        stars = float(business["stars"])
        review_count = int(business["review_count"])
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not math.isfinite(stars)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
        or not 0 <= stars <= 5
        or review_count < 0
    ):
        return None

    business_id = str(business.get("business_id", "")).strip()
    if not business_id:
        return None

    non_cuisine_categories = {
        "restaurants",
        "food",
        "nightlife",
        "bars",
        "event planning & services",
        "shopping",
        "hotels & travel",
        "active life",
        "adult entertainment",
        "amusement parks",
        "arts & crafts",
        "bar crawl",
        "bartenders",
        "beaches",
        "bed & breakfast",
        "beverage store",
        "beer",
        "beer bar",
        "beer gardens",
        "breweries",
        "brewpubs",
        "butcher",
        "cafes",
        "cafeteria",
        "candy stores",
        "caterers",
        "cheese shops",
        "chocolatiers & shops",
        "comedy clubs",
        "cooking schools",
        "cooking classes",
        "country clubs",
        "day spas",
        "department stores",
        "dinner theater",
        "dive bars",
        "do-it-yourself food",
        "arcades",
        "art galleries",
        "arts & entertainment",
        "automotive",
        "beauty & spas",
        "books",
        "boating",
        "boat charters",
        "bowling",
        "casinos",
        "cabaret",
        "champagne bars",
        "cigar bars",
        "cocktail bars",
        "colleges & universities",
        "community service/non-profit",
        "cinema",
        "convenience stores",
        "dance clubs",
        "drugstores",
        "education",
        "eatertainment",
        "fashion",
        "festivals",
        "farmers market",
        "fitness & instruction",
        "florists",
        "flowers & gifts",
        "food delivery services",
        "food court",
        "food stands",
        "food trucks",
        "food tours",
        "fruits & veggies",
        "gas stations",
        "gay bars",
        "gift shops",
        "golf",
        "grocery",
        "health & medical",
        "health markets",
        "herbs & spices",
        "hookah bars",
        "home decor",
        "home & garden",
        "home services",
        "hotels",
        "imported food",
        "indoor playcentre",
        "international grocery",
        "internet cafes",
        "irish pub",
        "jazz & blues",
        "karaoke",
        "kids activities",
        "kitchen & bath",
        "landmarks & historical buildings",
        "lounges",
        "local services",
        "local flavor",
        "mags",
        "massage",
        "meat shops",
        "music venues",
        "music & video",
        "museums",
        "nurseries & gardening",
        "organic stores",
        "party & event planning",
        "performing arts",
        "personal chefs",
        "pets",
        "photography stores & services",
        "piano bars",
        "pool halls",
        "pop-up restaurants",
        "pop-up shops",
        "professional services",
        "public markets",
        "public services & government",
        "pubs",
        "real estate",
        "religious organizations",
        "resorts",
        "seafood markets",
        "shopping centers",
        "social clubs",
        "specialty food",
        "specialty schools",
        "sports clubs",
        "sports bars",
        "sporting goods",
        "speakeasies",
        "swimming pools",
        "tobacco shops",
        "tiki bars",
        "tours",
        "tennis",
        "travel services",
        "transportation",
        "venues & event spaces",
        "whiskey bars",
        "wine bars",
        "wedding planning",
        "wineries",
        "wholesale stores",
        "wine & spirits",
        "wine tasting room",
        "distilleries",
        "nutritionists",
        "themed cafes",
        "women's clothing",
        "yoga",
    }
    cuisines = [
        category
        for category in categories
        if category.casefold() not in non_cuisine_categories
    ]
    is_open = business.get("is_open")
    if is_open not in (0, 1, False, True):
        is_open = ""
    else:
        is_open = int(is_open)
    attributes = business.get("attributes")

    return {
        "business_id": business_id,
        "name": str(business.get("name") or "").strip(),
        "address": str(business.get("address") or "").strip(),
        "city": str(business.get("city") or "").strip(),
        "state": str(business.get("state") or "").strip(),
        "postal_code": str(business.get("postal_code") or "").strip(),
        "latitude": latitude,
        "longitude": longitude,
        "stars": stars,
        "review_count": review_count,
        "is_open": is_open,
        "price_range": _price_range(attributes),
        "categories": ", ".join(categories),
        "cuisines": ", ".join(cuisines),
    }


def _write_businesses(source, member_name, writer, restaurant_ids):
    count = 0
    for line in source:
        business = _parse_object(line, member_name)
        record = _restaurant_record(business)
        if record is None:
            continue
        restaurant_ids.add(record["business_id"])
        writer.writerow(record)
        count += 1
    return count


def _write_reviews(source, member_name, writer, text_writer, restaurant_ids):
    count = 0
    text_count = 0
    for line in source:
        review = _parse_object(line, member_name)
        business_id = str(review.get("business_id", "")).strip()
        if business_id not in restaurant_ids:
            continue
        try:
            rating = float(review["stars"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(rating) or not 1 <= rating <= 5:
            continue
        user_id = str(review.get("user_id", "")).strip()
        if not user_id:
            continue
        writer.writerow(
            {
                "user_id": user_id,
                "business_id": business_id,
                "rating": rating,
                "date": str(review.get("date", "")),
            }
        )
        text = str(review.get("text") or "").strip()
        if text:
            text_writer.writerow({"business_id": business_id, "text": text})
            text_count += 1
        count += 1
    return count, text_count


def prepare_yelp_archive(
    archive_path=ARCHIVE_PATH,
    businesses_path=BUSINESSES_PATH,
    interactions_path=INTERACTIONS_PATH,
    review_text_path=None,
):
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Yelp archive not found: {archive_path}")
    businesses_path = Path(businesses_path)
    interactions_path = Path(interactions_path)
    review_text_path = (
        Path(review_text_path)
        if review_text_path is not None
        else interactions_path.with_name(REVIEW_TEXT_PATH.name)
    )
    businesses_path.parent.mkdir(parents=True, exist_ok=True)
    interactions_path.parent.mkdir(parents=True, exist_ok=True)
    review_text_path.parent.mkdir(parents=True, exist_ok=True)
    business_temp = businesses_path.with_suffix(businesses_path.suffix + ".tmp")
    interactions_temp = interactions_path.with_suffix(
        interactions_path.suffix + ".tmp"
    )
    review_text_temp = review_text_path.with_suffix(
        review_text_path.suffix + ".tmp"
    )
    restaurant_ids = set()
    business_count = 0
    review_count = 0
    review_text_count = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            business_member = _find_direct_member(archive, BUSINESS_MEMBER_SUFFIX)
            review_member = _find_direct_member(archive, REVIEW_MEMBER_SUFFIX)
            if bool(business_member) != bool(review_member):
                raise ValueError(
                    "Yelp ZIP must contain both business and review JSON files, "
                    "or a tar archive containing both."
                )
            with (
                business_temp.open("w", encoding="utf-8", newline="") as output,
                interactions_temp.open("w", encoding="utf-8", newline="") as review_output,
                gzip.open(
                    review_text_temp, "wt", encoding="utf-8", newline=""
                ) as text_output,
            ):
                business_writer = csv.DictWriter(
                    output, fieldnames=BUSINESS_FIELDS
                )
                business_writer.writeheader()
                review_writer = csv.DictWriter(
                    review_output, fieldnames=INTERACTION_FIELDS
                )
                review_writer.writeheader()
                text_writer = csv.DictWriter(
                    text_output, fieldnames=REVIEW_TEXT_FIELDS
                )
                text_writer.writeheader()

                if business_member:
                    with archive.open(business_member) as source:
                        business_count = _write_businesses(
                            source,
                            business_member,
                            business_writer,
                            restaurant_ids,
                        )
                    if not restaurant_ids:
                        raise ValueError(
                            "No Yelp restaurant businesses with valid coordinates."
                        )
                    with archive.open(review_member) as source:
                        review_count, review_text_count = _write_reviews(
                            source,
                            review_member,
                            review_writer,
                            text_writer,
                            restaurant_ids,
                        )
                else:
                    tar_candidates = [
                        name for name in archive.namelist()
                        if name.lower().endswith(".tar")
                        and not Path(name).name.startswith("._")
                    ]
                    if len(tar_candidates) != 1:
                        raise ValueError(
                            "Expected one Yelp tar archive in ZIP, found "
                            f"{len(tar_candidates)}."
                        )
                    saw_business = False
                    saw_review = False
                    with archive.open(tar_candidates[0]) as source:
                        with tarfile.open(fileobj=source, mode="r|*") as tar:
                            for member in tar:
                                if not member.isfile():
                                    continue
                                member_name = Path(member.name).name
                                if member_name.endswith(BUSINESS_MEMBER_SUFFIX):
                                    if saw_business:
                                        raise ValueError(
                                            "Yelp tar archive contains multiple "
                                            "business JSON files."
                                        )
                                    member_source = tar.extractfile(member)
                                    if member_source is None:
                                        raise ValueError(
                                            f"Unable to read {member.name} from Yelp tar."
                                        )
                                    with member_source:
                                        business_count = _write_businesses(
                                            member_source,
                                            member.name,
                                            business_writer,
                                            restaurant_ids,
                                        )
                                    saw_business = True
                                elif member_name.endswith(REVIEW_MEMBER_SUFFIX):
                                    if not saw_business:
                                        raise ValueError(
                                            "Yelp review JSON appeared before business "
                                            "JSON in the tar archive."
                                        )
                                    if saw_review:
                                        raise ValueError(
                                            "Yelp tar archive contains multiple "
                                            "review JSON files."
                                        )
                                    member_source = tar.extractfile(member)
                                    if member_source is None:
                                        raise ValueError(
                                            f"Unable to read {member.name} from Yelp tar."
                                        )
                                    with member_source:
                                        review_count, review_text_count = _write_reviews(
                                            member_source,
                                            member.name,
                                            review_writer,
                                            text_writer,
                                            restaurant_ids,
                                        )
                                    saw_review = True
                    if not saw_business or not saw_review:
                        raise ValueError(
                            "Yelp tar archive must contain business and review JSON."
                        )
                    if not restaurant_ids:
                        raise ValueError(
                            "No Yelp restaurant businesses with valid coordinates."
                        )

        business_temp.replace(businesses_path)
        interactions_temp.replace(interactions_path)
        review_text_temp.replace(review_text_path)
    finally:
        business_temp.unlink(missing_ok=True)
        interactions_temp.unlink(missing_ok=True)
        review_text_temp.unlink(missing_ok=True)

    return {
        "restaurant_businesses": business_count,
        "restaurant_reviews": review_count,
        "review_text_rows": review_text_count,
        "businesses_path": businesses_path,
        "interactions_path": interactions_path,
        "review_text_path": review_text_path,
    }


def main():
    result = prepare_yelp_archive()
    print(f"Yelp restaurant businesses: {result['restaurant_businesses']}")
    print(f"Restaurant reviews for collaborative filtering: {result['restaurant_reviews']}")
    print(f"Restaurant review texts for cuisine classification: {result['review_text_rows']}")
    print(f"Businesses: {result['businesses_path']}")
    print(f"Interactions: {result['interactions_path']}")
    print(f"Review text: {result['review_text_path']}")
    print(
        "Source: Yelp Open Dataset for educational use; see "
        "https://business.yelp.com/data/resources/open-dataset/"
    )


if __name__ == "__main__":
    main()
