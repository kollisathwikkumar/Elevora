# Elevation Studio

Elevation Studio implements *Auditing Aerial Elevation Models with Alternative Surfaces*. It uses the study's numerical implementation for footprint conservation, curvature minimisation, alternative surface construction and area-to-point regression kriging.

## Run on Windows

Double-click **Launch Studio.cmd**. This starts the local server and opens the app. If dependencies are missing, open a terminal in this folder and run `python -m pip install -r requirements.txt`. You can also run `python app.py` and open <http://127.0.0.1:8765/>.

The repository includes the paper PDF and research archive under `study/`.

### Explore the interface

The overview opens with a reconstruction from the paper’s French FLAIR-HUB example. It turns once every two minutes while visible. Switch between aerial imagery and 2 m contours, drag or use the arrow keys to adjust the angle, or press Home to return to the starting angle. The orbit continues through each interaction. Browsers without WebGL can switch between two rendered views of the same surface. [FLAIR-HUB dataset](https://huggingface.co/datasets/IGNF/FLAIR-HUB)

Below the overview, choose two layers from the aerial image, reconstruction, capped alternative and reference. Drag the divider or focus it and use the arrow keys to compare the same two sample squares across both layers.

In the [workspace](http://127.0.0.1:8765/#workspace), preview your own image before reconstructing it. Use **Swipe** to compare two aligned layers or the **Loupe** to inspect fine edges. In the scene tools, **Inspect** samples a pixel and lets you pin a reading for comparison with another location. **Audit** controls the contrast cap for metric scenes. **Export** lists the files available for the current reconstruction.

In [Study results](http://127.0.0.1:8765/#research), move the cross-section slider to compare elevations at the same location on the two French surfaces. Select a cohort to examine elevation error or a country to explore how often an alternative met the contrast cap.

The interface serves Three.js, GSAP, Chart.js and the Archivo typeface locally. The survey atlas layout follows the [Unslop design workflow](https://github.com/heydamir/unslop). The raster divider adapts the 21st.dev [Dice UI Compare Slider](https://21st.dev/@diceui/components/compare-slider), and the moving tab indicators adapt [SmoothUI Animated Tabs](https://21st.dev/@educalvolpz/components/animated-tabs). The original [Dice UI](web/vendor/dice-ui-LICENSE.txt) and [SmoothUI](web/vendor/smoothui-LICENSE.txt) MIT notices are included. The tab and panel transitions respect reduced motion. The overview relief continues its slow orbit while visible.

The launcher stores logs and the frozen checkpoint cache in `D:\ElevationStudioCache` when D: exists. Otherwise it uses the Windows user's local app data directory. Automatic uses the prepared FusedSeg-HE checkpoint for image-only uploads. If it is absent, Automatic uses Depth Anything V2 Small for relative relief. The first Small run retrieves its pinned checkpoint if needed. Inference uses CUDA when available and otherwise runs on CPU. Three.js and the font are bundled with their licences. The server uses loopback and stores up to six active scenes in memory.

Select **Depth Anything V2 Base · experimental** in the import form to try the larger frozen checkpoint. Its first use downloads about 390 MB. The active variant appears in **Scene measurements** and the checkpoint revision is recorded in the audit JSON. [Base model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf)

## Reconstruct and audit

1. Drop an aerial image into the upload area or use **Select image**, then click **Reconstruct scene**. To run a metric audit, expand **Add a coarse DSM for metric elevation** and select the matching DSM before reconstructing.
2. Choose an automatic pair or select two regions on the map. Each region covers 16 × 16 working pixels. The contrast is the mean of A minus the mean of B. Set the cap and run the audit. Infeasibility applies to the surface family and shifts in the paper.
3. Compare the base, alternative, difference and coarse observations. The **3D** tab defaults to **Above local ground**. Choose **Absolute elevation · reconstruction** to see the original metric terrain and slope, or **Raw depth rank** to inspect the camera-relative input. The textured viewer offers orbit and first-person navigation on an independent flat base.
4. Use **Compute comparison methods** to add bilinear, terrain-only, one-gain, four-gain nominal and ATPRK layers. The ATPRK raster contains NoData outside the inner comparison area. Its 3D preview extends nearest valid edges at the border.
5. Export both elevation surfaces, the dimensionless rank, the audit JSON or a textured OBJ ZIP. TIFFs store numerical elevations. Custom metric exports retain the projected horizontal CRS and transform. Vertical datum and units come from the supplied DSM.

The **Scene measurements** sidebar shows the image dimensions, detected roof count and, when FusedSeg-HE is active, the number of measurable roofs and their median estimated height. With a coarse DSM, it shows the reconstructed and alternative contrasts, erasure margin and number of coarse observations for the current audit.

The interactive mesh uses all 512 × 512 height samples. Its aerial texture uses the source image or the matching GeoTIFF crop, up to 4096 pixels on the long edge. **Slope-aware texture** uses broad local color and directional shading on steep faces where overhead coverage is poor. **Original aerial drape** shows the photograph across the entire mesh. The OBJ download uses a lighter mesh with the aerial drape.

## Bring your own data

- **Point inspector.** Select **Choose point on image**, then click the orthophoto. The sidebar shows the reconstructed surface elevation in the supplied DSM’s vertical datum and an estimated height above local ground when ground support is available. On an image-only upload, click a highlighted roof in the comparison view to read its representative height. FusedSeg-HE gives a learned estimate in metres above local ground. Depth Anything supplies relative relief. Arrow keys move one working-grid pixel at a time.
- **Image-only mode.** Upload a near-nadir aerial PNG, JPEG, WebP or TIFF. The viewer outlines roofs and displays textured relief. Horizontal distance and absolute elevation have no surveyed reference.
- **Metric mode.** Upload an RGB GeoTIFF and a matching single-band coarse DSM GeoTIFF. Use north-up rasters with the same projected metre CRS and vertical units in metres. The solver uses the central 16 × 16 coarse-cell window of the overlap, with 196 valid interior measurements and a one-cell border for registration candidates. RGB is resampled to a 512 × 512 working grid. The coarse cell values should represent area means. Reprojecting, vertical-datum conversion, larger-area tiling and selecting a different crop can be handled in GIS before import.

The two surfaces can choose different alignments. Their shifts and maximum footprint discrepancies are displayed separately. The **Study results** tab includes the French development and Dutch external evaluation results and links the reproduction archive.

### Inspect trees near structures

In **Above local ground**, **Modeled trees & buildings** is the default presentation view. It splits the woody mask at interior peaks, uses the local 90th-percentile relief as a crown height estimate, and builds deterministic trunks and branching foliage. Polygonal building footprints use a representative interior roof height and the aerial image as a roof texture. Roofs are modeled as flat sections; façade openings, branches, crown counts and ground obscured by objects are illustrative. The modeled view uses a flat local ground plane. **Canopy points** displays the selected image-colored samples at their estimated heights, and **Continuous relief** displays the source relief. Raster and mesh exports use the original study surfaces.

Choose **Inspect tree canopy** to see the vegetation footprint and a canopy-reduced preview. A [frozen FLAIR aerial land-cover checkpoint](https://huggingface.co/alanoix/segformer_b0_flair_one) scores the image in its original and horizontally mirrored orientations. The viewer averages tree evidence across both passes. For brushwood it requires agreement and a local green signal. Building and herbaceous scores limit extension into roofs and lawns. Teal marks areas interpolated from nearby likely ground. Amber marks areas with insufficient support, which appear blank in the canopy-reduced preview. The contrast inspector reports detected canopy overlap in the selected regions.

The vegetation footprint was compared with the deciduous, coniferous and brushwood annotations (classes 12–14) in the [IGN FLAIR-HUB toy dataset](https://huggingface.co/datasets/IGNF/FLAIR-HUB). On eight development tiles the pooled mask intersection-over-union changed from 93.5% to 93.4%. On eight additional tiles checked after setting the thresholds it changed from 60.9% to 75.6%, with recall increasing from 63.9% to 80.0%. One woody tile contributed most of the additional true positives. These checks measure footprint agreement. The viewer uses the existing height estimate at each displayed crown point.

The preview changes only detected canopy pixels. When there is enough nearby support, it uses a distance-weighted local estimate from likely ground pixels, excluding detected buildings. It cannot observe the ground under a canopy or recover a hidden roof. The original DSM, contrast audit and exports use the original paper method. The land-cover checkpoint download is cached alongside the depth model on D: when available.

### Interpret the above-ground view

The view uses visible likely ground from the frozen land-cover model to fit a robust ground trend. It subtracts that trend, with a local correction where supported, from the entire source raster. The land-cover mask guides the ground fit and the mesh stays connected through missed roof labels. Where grass or paving is scarce, the broader ground trend keeps the surface continuous and object heights are less certain. For RGB-only uploads, the mesh uses a relative vertical display scale because the horizontal pixel size is unknown. Numerical FusedSeg-HE roof readings are displayed separately in estimated metres. In metric mode the height is a DSM-derived estimate relative to inferred ground. TIFF and textured mesh downloads continue to expose the original study surfaces.

### Roof outlines and height measurements

For RGB uploads, the viewer checks large fragmented roofs at a second image scale. The wider view can connect roof sections separated by rooftop equipment or a change in roof colour. The finer view supplies the edges. At a known pixel size of 15 cm or coarser, the viewer uses the native segmentation to retain detail between neighbouring buildings.

For a georeferenced survey, expand **Add a coarse DSM for metric elevation**. Two optional inputs support building-level measurements.

- **Building footprints** accepts a GeoJSON FeatureCollection of polygons or multipolygons. Use WGS84 longitude and latitude or declare the horizontal CRS. Supply one feature per building and include the buildings you want to model. The viewer uses the outlines and ignores any supplied height attributes. Adjacent footprints retain their separate identities, and each footprint receives one representative interior height.
- **Bare-earth terrain** accepts a single-band georeferenced DTM in metres on the same vertical datum as the DSM. The viewer subtracts this ground elevation from the reconstructed surface. It interpolates local gaps beneath roofs and reports an error for insufficient terrain coverage.

Open **3D** and choose **Vegetation & buildings** to view the model. In the point inspector, the pixel reading samples the surface at the selected location. The 3D roof reading gives the height used for the whole roof. If woody vegetation covers at least half the mapped roof interior and too few pixels show exposed roof, the viewer omits the extrusion and labels the roof height unavailable. This check depends on the land-cover classifier. A building hidden by trees can still have a large error.

### Vegetation and experimental aerial height

The **Vegetation & buildings** view uses frozen FLAIR predictions for tree crowns, brushwood, and herbaceous cover. Trees have trunks, shrubs form low clusters, and grass keeps the aerial texture on the flat ground. The scene indicator reports modeled counts and the fraction of image area classified as grass-like. Dimensions of procedural plants are illustrative.

To enable the optional [FusedSeg-HE](https://github.com/Furkangultekin/FusedHE) estimator, install Git and the matching torchvision build for your PyTorch installation, install timm (`python -m pip install "timm>=1,<2"`), then run `python prepare_fused.py` from the project directory with Python 3.11 or later. The script checks the authors' 727 MB checkpoint, traces the frozen height head and verifies its output against eager inference. Allow about 3 GB of temporary disk space. Files are cached on D: when available. The upstream model is licensed for research and evaluation.

With the checkpoint prepared, leave **Automatic** selected for a PNG or JPEG. The image-only path evaluates the original scene at two long-edge sizes (160 and 256 pixels) in four orientations, removes the reflected border, and averages the eight aligned height predictions. Each detected roof receives the median prediction inside its eroded outline. A weak signal at or below 0.1 m leaves the outline visible and its height unavailable. The estimate depends on scene context, viewing angle and image quality. Cropping a roof tightly can change its estimate even when its physical height stays the same.

### Separating attached houses in an RGB upload

Under **RGB building outlines**, the default checks a roof block for visible boundaries, cast shadows and divisions between neighbouring gardens. **Also look for individual houses in pitched-roof rows (experimental)** additionally searches for rows *inside* a merged block. It checks for a visible ridge, two eaves, repeating roof detail and corresponding exterior edges. It skips a row when the apparent ridge ends short of a stronger roof boundary. **Keep continuous roofs together** skips both division methods. Each returned outline can be inspected in the 2D map, the point reader and the 3D view.

In the 11-image Dutch development comparison, the experimental mode matched 17 of 185 registered attached buildings individually, compared with 3 for the default. Across 35 new images from eight other municipalities, both modes matched 3 of 586 attached buildings. In 11 more images from the Duiven neighbourhood, the experimental mode raised the count from 0 to 4 of 137 and separated three previously merged adjacent pairs. Two inferred dividers extended more than one metre inside registered footprints. The reference for these tests was the registered building footprint. A match required a distinct prediction with intersection-over-union of at least 0.50. [PDOK imagery](https://www.pdok.nl/introductie/-/article/pdok-luchtfoto-rgb-open-) · [3DBAG geometry](https://docs.3dbag.nl/en/schema/layers/)
