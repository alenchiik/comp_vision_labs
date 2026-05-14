"""
Multimodal Rambler food search

The project uses CLIP ViT-B/32: text and images are encoded into one vector
space, then cosine similarity returns the nearest recipe images.
Search is strengthened with category-aware reranking: Russian dish names are
mapped to dataset classes, and image search can fuse CLIP similarity with the
trained food classifier.

Commands:

1) Rebuild vector index:
python multimodal_search.py build-index

2) Search by text:
python multimodal_search.py text "гамбургеры" --top-k 5
python multimodal_search.py text "hot dog" --top-k 10

3) Search by image:
python multimodal_search.py image C:\\path\\to\\food.jpg --top-k 5

4) Classify image first, then search recipes by predicted dish:
python multimodal_search.py predict-image C:\\path\\to\\food.jpg --top-k 5

5) GUI:
python app.py

6) Metrics:
python multimodal_search.py metrics --top-k-values 1 5 10 20

CLI results are copied to search_results/. The links.txt file contains Rambler
links for the found categories. If the dataset later gets metadata.json with
exact recipe URLs, the same code will show exact recipe links automatically.

Metrics are saved to metrics/search_metrics.json and metrics/search_metrics.txt.
"""
