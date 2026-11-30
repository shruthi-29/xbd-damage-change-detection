# Dataset card: xBD building damage (xView2 Challenge training set)

## Source and access

| Item | Value |
|---|---|
| Dataset | xBD (Gupta et al., 2019, arXiv:1911.09296), released for the xView2 Challenge |
| Version used | xView2 Challenge training set, `train_images_labels_targets.tar` (~7.8 GB, SHA1 `b37a4ef4ee9c909e2b19d046e49d42ee3965714b`) |
| Access | free registration at https://xview2.org/download-links; place the archive at `data/train_images_labels_targets.tar` |
| Licence | CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) |
| Imagery | Maxar Open Data satellite imagery, as distributed with xBD |
| Access check | `notebooks/00a_dataset_access_check.ipynb`: files found and readable, pre/post pairing, annotations parsed, a building crop generated |

## Inputs, targets and annotation format

- **Inputs:** 2,799 pairs of pre- and post-disaster RGB images, 1024 × 1024 PNG, covering 10 disaster events.
- **Annotations:** one JSON file per image. Each building is a polygon in pixel coordinates (WKT under `features.xy`; geographic coordinates under `features.lng_lat`) with a unique building ID. Post-disaster files add a damage label (`subtype`).
- **Target:** one damage class per building, from the xBD Joint Damage Scale: `no-damage`, `minor-damage`, `major-damage`, `destroyed`. Labels were assigned by annotators from the imagery.
- **Excluded:** 2,993 `un-classified` buildings, leaving **159,794** four-class buildings out of 162,787 post-disaster polygons. The proposal's access check counted 325,574 records because it parsed both the pre and post JSON files, so every building was counted twice.
- **Not used:** the segmentation mask images (`targets/`) in the archive.

## Sample counts and class distribution

Buildings per event (`xbd_results/event_class_counts.csv`):

| Event | No damage | Minor | Major | Destroyed | Total |
|---|---:|---:|---:|---:|---:|
| guatemala-volcano | 639 | 9 | 9 | 25 | 682 |
| hurricane-florence | 4,689 | 132 | 1,245 | 54 | 6,120 |
| hurricane-harvey | 11,423 | 2,663 | 8,238 | 401 | 22,725 |
| hurricane-matthew | 2,515 | 6,548 | 1,945 | 2,147 | 13,155 |
| hurricane-michael | 14,588 | 5,207 | 1,902 | 757 | 22,454 |
| mexico-earthquake | 32,066 | 110 | 18 | 2 | 32,196 |
| midwest-flooding | 8,128 | 149 | 119 | 75 | 8,471 |
| palu-tsunami | 25,455 | 1 | 571 | 4,966 | 30,993 |
| santa-rosa-wildfire | 9,285 | 78 | 63 | 3,471 | 12,897 |
| socal-fire | 8,638 | 83 | 51 | 1,329 | 10,101 |
| **All** | **117,426** | **14,980** | **14,161** | **13,227** | **159,794** |

## Split

The split is by disaster event and frozen in `xbd_results/event_split.json` (`xbd_results/split_composition.csv`). It was chosen by a label-count rule: every class has at least 100 buildings in each split, and building shares are as close as possible to 70/15/15. The rule uses labels only, never model outputs.

| Split | Events | Scenes | Buildings | No damage | Minor | Major | Destroyed |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | hurricane-florence, hurricane-michael, mexico-earthquake, midwest-flooding, palu-tsunami, santa-rosa-wildfire | 1,327 | 113,131 | 83.3% | 5.0% | 3.5% | 8.2% |
| Validation | hurricane-matthew, socal-fire | 600 | 23,256 | 48.0% | 28.5% | 8.6% | 14.9% |
| Test | guatemala-volcano, hurricane-harvey | 314 | 23,407 | 51.5% | 11.4% | 35.2% | 1.8% |

Leakage checks: 0 events, 0 scenes and 0 building IDs are shared between any two splits. Class weights are computed from the training split only.

## Preprocessing and augmentation

- **Crops:** for each building, a square pre crop and post crop centred on the building's pre- and post-annotation centres, with a common side of 1.5 × the longer side of the post-polygon bounding box, clamped to [32, 384] px. Crops are resized to 128 × 128 and normalised with ImageNet mean and standard deviation. Crops that extend past the image border are black-padded.
- **Cache:** crops are cached as memory-mapped arrays (about 14.6 GB).
- **Augmentation (training only):** horizontal and vertical flips, 90° rotations, and brightness × U(0.85, 1.15), applied identically to the pre and post crop so that augmentation cannot create a false "change". Follow-up B uses a different recipe (`configs/followup_B_recipe_v2.json`).

## Representative examples

- `reports/progress_report/figures/examples.png`: eight annotated pre/post pairs, sampled at random from each outcome group, including correct predictions and failures.
- `notebooks/00a_dataset_access_check.ipynb`: a full image with an annotated polygon and the generated crop.

## Questionable samples and data-quality findings

1. **Class imbalance:** no-damage is 83% of the training buildings.
2. **Label shift between splits:** major damage is 3.5% of training but 35.2% of test.
3. **Very small buildings:** 32,906 buildings (20.6%) hit the 32 px minimum crop, and 2,796 have a longest side under 10 px.
4. **Padded crops:** 24,562 crops (15.4%) extend past the 1024 px image border and are black-padded.
5. **Few test examples of some classes:** guatemala-volcano has only 9 minor and 9 major buildings, so its per-class results are unreliable. Hurricane-harvey contributes 97.1% of the test buildings.
6. **Registration:** the pre and post annotation centres coincide within 1 px for 97.9% of buildings (maximum 21 px), but image-to-image registration accuracy was not measured.
7. **Label ambiguity:** many Harvey buildings labelled minor or major damage (flooding) look intact from above in RGB imagery. This is a plausible explanation for the low test recall on those classes, not a verified one.
8. **Duplicates:** no duplicate building IDs were found.

## Privacy, bias and intended use

- **Privacy:** the images are overhead satellite views of homes and neighbourhoods. They contain no names or personal labels, but buildings can be geolocated from the `lng_lat` coordinates. We do not redistribute the dataset; the only images in this repository are the small example crops in the progress report, shared under the dataset's licence.
- **Bias and coverage:** 10 events, 6 of them in the United States, dominated by hurricanes and wildfires. Building types, construction materials and image conditions elsewhere are under-represented, so results may not transfer to other regions or disaster types. Labels come from visual inspection of imagery, not ground surveys, so damage that is not visible from above (for example, interior flood damage) is likely under-labelled or inconsistently labelled.
- **Intended use:** research and teaching on held-out-event generalisation of damage classifiers. The models in this repository score a macro-F1 of about 0.22–0.24 on the held-out test events and miss most minor and major damage on hurricane-harvey. They must not be used for operational damage assessment, aid allocation or insurance decisions.
