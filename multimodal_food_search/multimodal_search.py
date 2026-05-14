import argparse
from collections import defaultdict
from datetime import datetime
import json
import shutil
from pathlib import Path

import clip
import torch
from PIL import Image

from config import CLIP_MODEL_NAME, DATASET_DIR, INDEX_PATH, TOP_K
from food_labels import (
    CATEGORY_INFO,
    category_from_path,
    category_query,
    category_title,
    category_url,
    normalize_query,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
METADATA_PATH = DATASET_DIR / "metadata.json"
METRICS_DIR = Path(__file__).resolve().parent / "metrics"
TEXT_CATEGORY_BOOST = 0.18
IMAGE_CLASSIFIER_WEIGHT = 0.25
IMAGE_CLASSIFIER_MIN_CONFIDENCE = 0.35


def load_clip_model():
    model, preprocess = clip.load(CLIP_MODEL_NAME, device=DEVICE)
    model.eval()
    return model, preprocess


def get_image_paths(dataset_dir: Path):
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    image_paths = []
    for extension in image_extensions:
        image_paths.extend(dataset_dir.rglob(extension))
    return sorted(image_paths)


def load_external_metadata():
    if not METADATA_PATH.exists():
        return {}

    with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
        rows = json.load(metadata_file)

    metadata = {}
    for row in rows:
        image_path = row.get("image_path")
        if image_path:
            metadata[str(Path(image_path))] = row
    return metadata


def make_metadata(image_path: Path, external_metadata=None):
    external_metadata = external_metadata or {}
    stored = external_metadata.get(str(image_path), {})
    category = stored.get("category") or category_from_path(image_path)
    title = stored.get("title") or category_title(category)
    url = stored.get("recipe_url") or stored.get("url") or category_url(category)

    return {
        "image_path": str(image_path),
        "category": category,
        "title": title,
        "url": url,
    }


def build_index():
    model, preprocess = load_clip_model()
    image_paths = get_image_paths(DATASET_DIR)

    if not image_paths:
        raise RuntimeError(f"No images found in dataset folder: {DATASET_DIR}")

    image_vectors = []
    kept_paths = []
    external_metadata = load_external_metadata()

    print(f"Device: {DEVICE}")
    print(f"Found images: {len(image_paths)}")

    with torch.no_grad():
        for number, image_path in enumerate(image_paths, start=1):
            try:
                image = Image.open(image_path).convert("RGB")
                image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

                image_features = model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                image_vectors.append(image_features.cpu())
                kept_paths.append(image_path)
                print(f"[{number}/{len(image_paths)}] {image_path}")
            except Exception as error:
                print(f"[SKIP] {image_path}: {error}")

    if not image_vectors:
        raise RuntimeError("No valid images were encoded.")

    image_vectors = torch.cat(image_vectors, dim=0)
    metadata = [make_metadata(path, external_metadata) for path in kept_paths]

    torch.save(
        {
            "image_paths": [str(path) for path in kept_paths],
            "image_vectors": image_vectors,
            "metadata": metadata,
            "clip_model": CLIP_MODEL_NAME,
        },
        INDEX_PATH,
    )

    print(f"\nIndex saved: {INDEX_PATH}")


def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Index file not found: {INDEX_PATH}\n"
            "Run first: python multimodal_search.py build-index"
        )

    index = torch.load(INDEX_PATH, map_location="cpu")
    image_paths = index["image_paths"]
    image_vectors = index["image_vectors"].to(DEVICE)
    metadata = index.get("metadata")

    if not metadata:
        external_metadata = load_external_metadata()
        metadata = [make_metadata(Path(path), external_metadata) for path in image_paths]

    return image_paths, image_vectors, metadata


def make_results(scores, indices, image_paths, metadata):
    results = []
    for score, index in zip(scores.tolist(), indices.tolist()):
        row = dict(metadata[index])
        row["score"] = float(score)
        row["image_path"] = image_paths[index]
        results.append(row)
    return results


def category_lookup():
    lookup = {}
    for category, (title, query, _url) in CATEGORY_INFO.items():
        values = {
            category,
            category.replace("_", " "),
            title,
            query,
        }
        for value in values:
            normalized = " ".join(value.lower().replace("_", " ").split())
            lookup[normalized] = category
    return lookup


def infer_query_categories(query):
    normalized_query = " ".join(query.lower().replace("_", " ").split())
    normalized_query = normalize_query(normalized_query).lower()
    normalized_query = " ".join(normalized_query.replace("_", " ").split())
    lookup = category_lookup()

    categories = set()
    if normalized_query in lookup:
        categories.add(lookup[normalized_query])

    for phrase, category in lookup.items():
        if phrase and (phrase in normalized_query or normalized_query in phrase):
            categories.add(category)

    return categories


def category_prior(metadata, category_weights):
    values = [
        float(category_weights.get(row["category"], 0.0))
        for row in metadata
    ]
    return torch.tensor(values, dtype=torch.float32, device=DEVICE)


def minmax_normalize(scores):
    minimum = scores.min()
    maximum = scores.max()
    if (maximum - minimum).abs() < 1e-8:
        return torch.zeros_like(scores)
    return (scores - minimum) / (maximum - minimum)


def show_results(results):
    print("\nSearch results:")
    for place, row in enumerate(results, start=1):
        print(
            f"{place}. score={row['score']:.4f} | {row['title']} | "
            f"{row['image_path']} | {row.get('url', '')}"
        )


def save_results(results, output_dir="search_results"):
    output_path = Path(output_dir)

    if output_path.exists():
        shutil.rmtree(output_path)

    output_path.mkdir(parents=True, exist_ok=True)

    links_path = output_path / "links.txt"
    with links_path.open("w", encoding="utf-8") as links_file:
        for place, row in enumerate(results, start=1):
            source_path = Path(row["image_path"])
            new_name = f"{place}_{source_path.parent.name}_{source_path.name}"
            shutil.copy(source_path, output_path / new_name)
            links_file.write(
                f"{place}. {row['title']} | score={row['score']:.4f} | "
                f"{row.get('url', '')} | {source_path}\n"
            )

    print(f"\nImages and links saved to: {output_path}")


def encode_text_query(model, query: str):
    normalized_query = normalize_query(query)
    prompts = [
        f"a photo of {normalized_query} food",
        f"a close-up food photo of {normalized_query}",
        f"a recipe photo of {normalized_query}",
        normalized_query,
    ]
    text_tokens = clip.tokenize(prompts).to(DEVICE)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    text_features = text_features.mean(dim=0, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features, prompts[0]


def search_by_text(query: str, top_k: int, save=True):
    model, _ = load_clip_model()
    image_paths, image_vectors, metadata = load_index()

    with torch.no_grad():
        text_features, prompt = encode_text_query(model, query)
        similarities = (text_features @ image_vectors.T).squeeze(0)
        scores_for_ranking = similarities

        matched_categories = infer_query_categories(query)
        if matched_categories:
            weights = {category: 1.0 for category in matched_categories}
            scores_for_ranking = scores_for_ranking + TEXT_CATEGORY_BOOST * category_prior(metadata, weights)

        scores, indices = scores_for_ranking.topk(min(top_k, len(image_paths)))

    results = make_results(scores, indices, image_paths, metadata)

    print(f"\nText query: {query}")
    print(f"CLIP prompt: {prompt}")
    if matched_categories:
        print(f"Category boost: {', '.join(sorted(matched_categories))}")
    show_results(results)
    if save:
        save_results(results)
    return results


def classifier_category_weights(image_path: Path, top_k=5):
    try:
        from classifier_bridge import predict_food_class

        predictions = predict_food_class(image_path, top_k=top_k)
    except Exception as error:
        print(f"[WARN] Classifier fusion skipped: {error}")
        return {}, []

    if not predictions or predictions[0][1] < IMAGE_CLASSIFIER_MIN_CONFIDENCE:
        return {}, predictions

    return {category: confidence for category, confidence in predictions}, predictions


def search_by_image(image_path: Path, top_k: int, save=True, use_classifier=True):
    model, preprocess = load_clip_model()
    image_paths, image_vectors, metadata = load_index()

    image = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        query_features = model.encode_image(image_tensor)
        query_features = query_features / query_features.norm(dim=-1, keepdim=True)

        similarities = (query_features @ image_vectors.T).squeeze(0)
        scores_for_ranking = similarities
        classifier_predictions = []

        if use_classifier:
            weights, classifier_predictions = classifier_category_weights(image_path)
            if weights:
                clip_scores = minmax_normalize(similarities)
                class_scores = category_prior(metadata, weights)
                scores_for_ranking = (
                    (1.0 - IMAGE_CLASSIFIER_WEIGHT) * clip_scores
                    + IMAGE_CLASSIFIER_WEIGHT * class_scores
                )

        scores, indices = scores_for_ranking.topk(min(top_k, len(image_paths)))

    results = make_results(scores, indices, image_paths, metadata)

    print(f"\nImage query: {image_path}")
    if classifier_predictions:
        print("Classifier fusion:")
        for category, confidence in classifier_predictions:
            print(f"  {category}: {confidence:.2%}")
    show_results(results)
    if save:
        save_results(results)
    return results


def search_by_predicted_class(image_path: Path, top_k: int, save=True):
    from classifier_bridge import predict_food_class

    predictions = predict_food_class(image_path, top_k=3)
    best_class = predictions[0][0]
    query = category_query(best_class)
    results = search_by_text(query, top_k, save=save)
    return predictions, results


def precision_at_k(relevant_flags, k):
    return sum(relevant_flags[:k]) / k


def recall_at_k(relevant_flags, total_relevant, k):
    if total_relevant == 0:
        return 0.0
    return sum(relevant_flags[:k]) / total_relevant


def hit_at_k(relevant_flags, k):
    return 1.0 if any(relevant_flags[:k]) else 0.0


def reciprocal_rank_at_k(relevant_flags, k):
    for rank, is_relevant in enumerate(relevant_flags[:k], start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(relevant_flags, total_relevant, k):
    if total_relevant == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevant_flags[:k], start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank

    return precision_sum / min(total_relevant, k)


def summarize_metric_rows(rows, top_k_values):
    summary = {}
    for k in top_k_values:
        summary[f"precision@{k}"] = sum(row[f"precision@{k}"] for row in rows) / len(rows)
        summary[f"recall@{k}"] = sum(row[f"recall@{k}"] for row in rows) / len(rows)
        summary[f"hit@{k}"] = sum(row[f"hit@{k}"] for row in rows) / len(rows)
        summary[f"mrr@{k}"] = sum(row[f"mrr@{k}"] for row in rows) / len(rows)
        summary[f"map@{k}"] = sum(row[f"map@{k}"] for row in rows) / len(rows)
    return summary


def evaluate_text_retrieval(model, image_vectors, metadata, top_k_values):
    max_k = max(top_k_values)
    categories = sorted({row["category"] for row in metadata})
    category_counts = defaultdict(int)
    for row in metadata:
        category_counts[row["category"]] += 1

    rows = []
    with torch.no_grad():
        for category in categories:
            query = category_query(category)
            text_features, _ = encode_text_query(model, query)
            similarities = (text_features @ image_vectors.T).squeeze(0)
            similarities = similarities + TEXT_CATEGORY_BOOST * category_prior(metadata, {category: 1.0})
            _, indices = similarities.topk(min(max_k, len(metadata)))

            relevant_flags = [
                metadata[index]["category"] == category
                for index in indices.tolist()
            ]

            row = {
                "query": query,
                "category": category,
                "total_relevant": category_counts[category],
            }
            for k in top_k_values:
                row[f"precision@{k}"] = precision_at_k(relevant_flags, k)
                row[f"recall@{k}"] = recall_at_k(relevant_flags, category_counts[category], k)
                row[f"hit@{k}"] = hit_at_k(relevant_flags, k)
                row[f"mrr@{k}"] = reciprocal_rank_at_k(relevant_flags, k)
                row[f"map@{k}"] = average_precision_at_k(relevant_flags, category_counts[category], k)
            rows.append(row)

    return {
        "summary": summarize_metric_rows(rows, top_k_values),
        "per_query": rows,
    }


def evaluate_image_retrieval(image_vectors, metadata, top_k_values):
    max_k = max(top_k_values)
    category_counts = defaultdict(int)
    for row in metadata:
        category_counts[row["category"]] += 1

    rows = []
    with torch.no_grad():
        similarities = image_vectors @ image_vectors.T
        similarities.fill_diagonal_(-float("inf"))

        for query_index, query_row in enumerate(metadata):
            category = query_row["category"]
            total_relevant = max(category_counts[category] - 1, 0)
            _, indices = similarities[query_index].topk(min(max_k, len(metadata) - 1))

            relevant_flags = [
                metadata[index]["category"] == category
                for index in indices.tolist()
            ]

            row = {
                "image_path": query_row["image_path"],
                "category": category,
                "total_relevant": total_relevant,
            }
            for k in top_k_values:
                row[f"precision@{k}"] = precision_at_k(relevant_flags, k)
                row[f"recall@{k}"] = recall_at_k(relevant_flags, total_relevant, k)
                row[f"hit@{k}"] = hit_at_k(relevant_flags, k)
                row[f"mrr@{k}"] = reciprocal_rank_at_k(relevant_flags, k)
                row[f"map@{k}"] = average_precision_at_k(relevant_flags, total_relevant, k)
            rows.append(row)

    return {
        "summary": summarize_metric_rows(rows, top_k_values),
        "per_image": rows,
    }


def write_metrics_report(metrics, output_path):
    text_path = output_path.with_suffix(".txt")
    with output_path.open("w", encoding="utf-8") as json_file:
        json.dump(metrics, json_file, ensure_ascii=False, indent=2)

    with text_path.open("w", encoding="utf-8") as report_file:
        report_file.write("Multimodal Rambler Food Search metrics\n")
        report_file.write(f"Created: {metrics['created_at']}\n")
        report_file.write(f"CLIP model: {metrics['clip_model']}\n")
        report_file.write(f"Images: {metrics['dataset']['images']}\n")
        report_file.write(f"Classes: {metrics['dataset']['classes']}\n")
        report_file.write(f"Top-K values: {metrics['top_k_values']}\n\n")

        for block_name, title in (
            ("text_to_image", "Text -> Image retrieval"),
            ("image_to_image", "Image -> Image retrieval"),
        ):
            report_file.write(title + "\n")
            report_file.write("-" * len(title) + "\n")
            for metric, value in metrics[block_name]["summary"].items():
                report_file.write(f"{metric}: {value:.4f}\n")
            report_file.write("\n")

    return text_path


def evaluate_retrieval(top_k_values=None, output_dir=METRICS_DIR):
    top_k_values = top_k_values or [1, 5, 10, 20]
    top_k_values = sorted(set(top_k_values))

    model, _ = load_clip_model()
    image_paths, image_vectors, metadata = load_index()
    max_k = max(top_k_values)
    if max_k > len(image_paths):
        raise ValueError(f"Max K={max_k} is larger than index size={len(image_paths)}")

    classes = sorted({row["category"] for row in metadata})
    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "clip_model": CLIP_MODEL_NAME,
        "device": DEVICE,
        "index_path": str(INDEX_PATH),
        "dataset": {
            "path": str(DATASET_DIR),
            "images": len(image_paths),
            "classes": len(classes),
            "class_names": classes,
        },
        "top_k_values": top_k_values,
        "text_to_image": evaluate_text_retrieval(model, image_vectors, metadata, top_k_values),
        "image_to_image": evaluate_image_retrieval(image_vectors, metadata, top_k_values),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "search_metrics.json"
    text_path = write_metrics_report(metrics, output_path)

    print(f"\nMetrics saved:")
    print(f"  JSON: {output_path}")
    print(f"  TXT:  {text_path}")

    print("\nText -> Image summary:")
    for metric, value in metrics["text_to_image"]["summary"].items():
        print(f"  {metric}: {value:.4f}")

    print("\nImage -> Image summary:")
    for metric, value in metrics["image_to_image"]["summary"].items():
        print(f"  {metric}: {value:.4f}")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multimodal recipe search with CLIP ViT-B/32."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("build-index", help="Build CLIP vector index from dataset images.")

    text_parser = subparsers.add_parser("text", help="Search recipes by text query.")
    text_parser.add_argument("query", type=str)
    text_parser.add_argument("--top-k", type=int, default=TOP_K)

    image_parser = subparsers.add_parser("image", help="Search similar recipes by image.")
    image_parser.add_argument("image_path", type=Path)
    image_parser.add_argument("--top-k", type=int, default=TOP_K)

    predict_parser = subparsers.add_parser(
        "predict-image",
        help="Classify image first, then search recipes by predicted dish class.",
    )
    predict_parser.add_argument("image_path", type=Path)
    predict_parser.add_argument("--top-k", type=int, default=TOP_K)

    metrics_parser = subparsers.add_parser(
        "metrics",
        help="Evaluate retrieval quality and save metrics/search_metrics.json.",
    )
    metrics_parser.add_argument(
        "--top-k-values",
        type=int,
        nargs="+",
        default=[1, 5, 10, 20],
        help="K values for Precision@K, Recall@K, Hit@K, MRR@K and mAP@K.",
    )
    metrics_parser.add_argument("--output-dir", type=Path, default=METRICS_DIR)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.command == "build-index":
        build_index()
    elif args.command == "text":
        search_by_text(args.query, args.top_k)
    elif args.command == "image":
        search_by_image(args.image_path, args.top_k)
    elif args.command == "predict-image":
        predictions, _ = search_by_predicted_class(args.image_path, args.top_k)
        print("\nClassifier predictions:")
        for class_name, confidence in predictions:
            print(f"  {class_name}: {confidence:.2%}")
    elif args.command == "metrics":
        evaluate_retrieval(args.top_k_values, args.output_dir)
