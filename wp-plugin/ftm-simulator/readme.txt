=== FTM Simulator ===
Contributors: you
Requires at least: 6.0
Tested up to: 6.x
Stable tag: 1.0.0
License: GPLv2 or later

Upload a JSON to run the dockerized FTM model via Flask API and display a 2x2 grid of PNG outputs (GWP, Unemployment, Largest training run, Automation levels).

== Description ==
This plugin provides a shortcode [ftm_simulator] that renders an upload form and a 2x2 image grid. It sends the JSON to a Flask API endpoint you configure under Settings → FTM Simulator.

== Installation ==
1. Zip the `ftm-simulator/` folder and upload via Plugins → Add New → Upload Plugin, or copy it into `wp-content/plugins/`.
2. Activate the plugin.
3. Go to Settings → FTM Simulator and set the API Endpoint (default `http://localhost:8000`).
4. Add the shortcode `[ftm_simulator]` to a page.

== API ==
POST {API}/run
- multipart/form-data with field `file` containing the JSON.
Response: { status, images: { 'gwp.png', 'unemployment_rate.png', 'largest_training_run.png', 'automation_percent.png' } } 