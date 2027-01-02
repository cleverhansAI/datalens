# DataLens

DataLens is a local computer-vision workspace for exploring, filtering, scoring, and curating detection datasets. Open a COCO, YOLO, or VOC set, inspect every box, slice the corpus by class or metadata, evaluate a detector, and search visually with embeddings — all from one browser UI.

The screenshots below come from a live session on `osint_val`, with the **COCO_VAL** metadata view active: 4,705 images and 33,717 labeled objects.

![DataLens gallery of COCO_VAL images with labeled bounding boxes](docs/gallery/03-image-gallery.png)

## Quick start

Python 3.11 or newer is required. The installed app serves its own UI, so Node is only needed when you change the frontend.

```bash
pip install -e ".[dev]"
datalens
```

`datalens` starts the API and web UI at [http://127.0.0.1:8000](http://127.0.0.1:8000) and opens a browser. Stop it with Ctrl+C. If port 8000 is taken, it picks a free port; pass `--port` to choose one yourself.

Import a dataset as the app starts:

```bash
datalens open /path/to/annotations.json --images /path/to/images --name my-dataset
```

You can also load a file from the **Dataset** panel in the UI. Images stay on disk. The searchable index is stored in `.datalens/` inside the current project, or in `~/.local/share/datalens` outside a project. Running `datalens` again reopens that index and does not re-read the annotation file.

Optional extras for embeddings and UMAP:

```bash
pip install -e ".[ml]"
```

Install from another repository with:

```bash
pip install "git+https://github.com/<your-org>/datalens.git"
```

## What you can do

| Area | What it is for |
| --- | --- |
| Gallery | Browse labeled images or object crops, then open any item for inspection |
| Metadata and filters | Keep a slice of a large corpus by source, class, box size, tags, or quality |
| Statistics | See class balance, object size, density, and spatial bias for the current view |
| Views | Save, reload, and export the exact subset you curated |
| Predictions | Overlay detections, compute metrics, and hunt false positives and misses |
| Embeddings | Map the dataset, lasso a neighborhood, and find visually similar images |

Every filter, chart click, and saved view updates the same workspace: counts, charts, and the gallery stay in sync.

## Gallery and inspection

The image field is a justified gallery. Each thumbnail keeps its aspect ratio and draws the boxes that belong to the current view. **Large Viewer** favors inspection; **Dense Grid** packs more images onto the screen.

![Dense grid of COCO_VAL images](docs/gallery/04-dense-grid.png)

Open an image to inspect it at full resolution. The viewer supports zoom, pan, previous/next navigation, tags, and a side panel with file details, metadata, and per-class boxes. Click a box to highlight it; expand a class to read the exact `bbox` and area. Segmentation polygons are drawn when the source annotations include them.

![Image inspection with boxes, metadata, and annotation details](docs/gallery/05-image-inspection.png)

Switch the gallery from **Images** to **Objects** to turn every matching box into its own crop. That view is the fastest way to audit one class, compare instances, or spot odd labels.

![Object gallery of aircraft_plane crops](docs/gallery/09-object-gallery.png)

## Metadata, filters, and statistics

Large mixed corpora often hide several sources in one file. The **Metadata** panel lists every image attribute that was imported — source, camera, origin, thermal flag, scene flags, and similar fields. Search a long list, select `COCO_VAL`, and the gallery, counts, and charts shrink to that slice.

![Metadata panel with source COCO_VAL selected](docs/gallery/02-metadata-coco-val.png)

**Filters** add the rest of the usual detection constraints:

- **Image directory** — keep one or more folders
- **Class** — keep images that contain the selected labels; the gallery then draws only those boxes
- **Bounding-box size** — constrain width and height in pixels
- **Tags** — keep images or boxes you marked during review
- **Quality** — after **Score images**, filter by blur, brightness, and related scores
- **Objects per image** — click a bar on the density chart to keep sparse or crowded scenes

![Class filter and live statistics for aircraft_plane](docs/gallery/07-class-filter-stats.png)

Clicking a class on the chart is the same as selecting it in the filter list. In the example above, `aircraft_plane` leaves 97 COCO_VAL images and 143 planes, and the charts recompute for that slice.

![Gallery showing only aircraft_plane boxes](docs/gallery/08-class-filter-gallery.png)

The statistics board describes the current view before you open a single file:

- **Class distribution** — instance counts, clickable to filter
- **Size buckets** — small, medium, and large boxes per class
- **Objects per image** — density histogram with median and mean
- **Box centers** — a heatmap of where objects sit in the frame

![Class distribution, size buckets, objects per image, and box-center heatmap](docs/gallery/01-stats-overview.png)

## Saved views and export

The **View** panel is the summary of whatever slice is active: image count, annotation count, average size, and status. From here you can reload the view, save it under a name, reopen a saved view later, reset to the full dataset, or export the current slice as COCO.

![View panel with counts, save, and COCO export](docs/gallery/06-view-panel.png)

Saved views are useful as named working sets: a validation split, a hard class, a metadata source, or a hand-tagged review pile. Export writes the images and annotations that belong to the current filters.

## Prediction review

Load a detection JSON from the **Predictions** panel, or attach one when you start the app:

```bash
datalens open /path/to/annotations.json --images /path/to/images --predictions /path/to/detections.json
```

Once a run is open, DataLens matches predictions to ground truth on the **current view** and reports precision, recall, F1, AP50, AP50:95, calibration error, and per-class TP / FP / FN counts.

![Prediction metrics table for the COCO_VAL view](docs/gallery/10-prediction-metrics.png)

The evaluation charts are interactive. Click the precision-recall curve to change the score threshold, click a calibration bin to keep that score range, click a size bin to keep objects of that scale, and click a confusion pair to open the images behind that error.

![Precision-recall, calibration, recall by size, and confusion pairs](docs/gallery/11-prediction-curves.png)

On the gallery, ground-truth boxes and scored predictions are drawn together. Score and IoU thresholds, ignored classes, and box-size limits all apply live.

![Gallery overlay of ground truth and scored predictions](docs/gallery/12-prediction-overlay-gallery.png)

Turn on **Color by error** to paint true positives, false positives, and misses in different colors. That makes failure hunting a visual pass over the data.

![Gallery with boxes colored by match outcome](docs/gallery/13-prediction-error-colors.png)

Further review tools in the same panel:

- Show only true positives, false positives, or false negatives
- Rank images by miss rate, mean IoU, false-positive count, F1, or likely wrong labels, then keep the best or worst percentile
- Show false-alarm images
- Compare two runs and keep the images where they disagree
- Embed failure crops so similar mistakes cluster together

## Embeddings and similarity

Install the ML extras, then compute embeddings for the current view. DataLens stores the vectors, builds a nearest-neighbor index, and opens a 2D map. PCA is the default projection; UMAP is available when those extras are installed. The map can cover a filtered view or, as below, a full 303,740-image corpus with cluster colors.

![PCA embedding map of the full dataset](docs/gallery/14-embedding-map.png)

On the map you can:

- Drag a loop around points to keep only those images
- Select a point and ask for its nearest images
- Switch between PCA and UMAP
- Reopen a saved embedding later without recomputing it

With an embedding open, **Find similar images** on any inspected image replaces the gallery with the 50 nearest neighbors, ranked by the embedding. Use that to grow a class, check whether a scene is unique, or collect near-duplicates.

![Fifty nearest images to a night highway scene](docs/gallery/15-similar-images.png)

## Curation helpers

A few review actions live under **Filters**:

- **Score images** computes blur, brightness, hue, and perceptual hashes
- **Show duplicates** groups images that share a visual hash
- **Split leaks** finds near-duplicate images that landed in different directories or splits, using the open embedding

Tags can be added on an open image or box, then used as a gallery filter. Deleting a tag removes it everywhere.

## Command line and Python

```bash
datalens --help
datalens list-datasets
datalens predictions /path/to/detections.json
datalens export-coco <dataset-id>
```

From Python, `DataLensClient` talks to a running app, or reads the project index directly when the app is closed:

```python
from datalens import DataLensClient

client = DataLensClient(api_base="http://127.0.0.1:8000/api/v1")
datasets = client.list_datasets()
print(datasets[0]["name"], datasets[0]["image_count"])
```

More integration notes: [docs/pip_package_usage.md](docs/pip_package_usage.md).

## Local UI development

Use these processes only when changing the web UI:

```bash
datalens-server start --reload
```

```bash
cd frontend
pnpm install
pnpm dev
```

Rebuild the bundled UI after frontend changes:

```bash
pnpm --dir frontend build
rm -rf sdk/python/datalens/ui
cp -a frontend/out sdk/python/datalens/ui
```

## Repository layout

- `backend/` — FastAPI services for ingest, views, stats, predictions, embeddings, and export
- `frontend/` — Next.js web app
- `cli/` — `datalens` command line
- `sdk/python/` — Python package, launcher, and bundled UI
- `docs/` — gallery, architecture, and packaging notes
