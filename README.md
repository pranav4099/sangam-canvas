# Sangam Canvas

Sangam Canvas is an interactive OpenCV and MediaPipe installation. A webcam tracks a participant's right wrist, maps that point onto configured screen regions, and uses the wrist position to scrub through image sequences representing Indian states. In wrist mode, the app can also use a live pose mask to reveal an alternate region inside the participant's silhouette.

## Project Layout

```text
.
|-- assets/
|   |-- audio/
|   |   |-- music/          # Intro/background music
|   |   |-- narration/      # Voiceover drafts and narration assets
|   |   `-- sfx/            # Interaction and region-switch sound effects
|   `-- images/
|       `-- states/         # Download separately; see Asset Setup
|-- config/
|   |-- sangam_canvas.json  # Production config for the main installation
|   `-- explain_demo.json   # Config for the auxiliary explainer scene
|-- src/
|   |-- sangam_canvas.py    # Main production app
|   `-- explain_demo.py     # Auxiliary silhouette/orb explainer
|-- requirements.txt
`-- README.md
```

## Main App

Run the production installation with:

```powershell
python src/sangam_canvas.py
```

By default, the app loads [config/sangam_canvas.json](config/sangam_canvas.json). You can pass a different config if needed:

```powershell
python src/sangam_canvas.py --config config/sangam_canvas.json
```

The config paths are resolved relative to the JSON file, so the app does not depend on being launched from a specific working directory.

## Controls

`Q`: quit.

`D`: toggle the debug overlay.

`M`: switch between wrist control and mouse control.

`P`: toggle pose-mask compositing.

`R`: choose a new alternate region for the silhouette reveal.

`T`: toggle geometric pose mask versus MediaPipe segmentation mask.

`A`: during an indefinite intro, fade out into the main scene.

## Installation

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The app expects a webcam at `camera_index` from the config. If the wrong camera opens, change `camera_index` in [config/sangam_canvas.json](config/sangam_canvas.json).

## Asset Setup

The generated image sequences are too large to keep in Git. They are intentionally ignored by `.gitignore`.

Ask the repo admin for the image asset download link. Download the provided ZIP, extract it, and place the extracted `images` folder inside [assets](assets), so the final structure looks like this:

```text
assets/
`-- images/
    `-- states/
        |-- AP/
        |-- GJ/
        |-- JK/
        |-- TN/
        |-- UP/
        `-- WB/
```

After setup, the config paths in [config/sangam_canvas.json](config/sangam_canvas.json) should resolve to folders such as `assets/images/states/GJ` and `assets/images/states/UP`.

## How The Interaction Works

The screen is divided into normalized regions in [config/sangam_canvas.json](config/sangam_canvas.json). The participant's right wrist position selects the region by `y` coordinate, then scrubs through that region's numbered image sequence by `x` coordinate.

The current production regions are:

```text
Jammu & Kashmir  y=0.00..0.20
Uttar Pradesh    y=0.20..0.40
Gujarat          x=0.00..0.50, y=0.40..0.60
West Bengal      x=0.50..1.00, y=0.40..0.60
Andhra Pradesh   y=0.60..0.80
Tamil Nadu       y=0.80..1.00
```

Each image folder must contain numerically named image frames such as `1.png`, `2.png`, `3.png`. The loader uses natural sorting so frame `10.png` comes after `9.png`.

## Explainer Scene

The auxiliary explainer can be run with:

```powershell
python src/explain_demo.py
```

It uses [config/explain_demo.json](config/explain_demo.json), renders a Gujarat image sequence inside a live silhouette, and lets the operator press `K` to reveal the next glowing touch target.

## Asset Notes

This repository expects the large generated image sequences to be downloaded separately. Ask the repo admin for the image asset link, then place the downloaded `images` folder inside [assets](assets).

Narration drafts are stored under [assets/audio/narration/voiceover_drafts](assets/audio/narration/voiceover_drafts).

## Public Repo Checklist

Do not commit `assets/images/`; it is intentionally ignored. Upload the image ZIP separately and share the link with users who need to run the installation.

Do a dry run with the webcam and projector/display attached before a public demo. The visual pipeline is real-time and depends on camera performance, disk speed, and available RAM.
