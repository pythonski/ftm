<?php
/**
 * Plugin Name: FTM Simulator Dashboard
 * Description: Displays an interactive dashboard (Plotly) powered by a Flask API. Use shortcode [ftm_simulator].
 * Version: 0.1.1
 * Author: FTM Team
 */

if (!defined('ABSPATH')) {
    exit;
}

// Force the API base to the Cloud Run URL for this environment
add_filter('ftm_simulator_api_base', function ($default) {
    return 'https://ftm-382113146584.europe-west1.run.app';
});

function ftm_simulator_enqueue_assets() {
    // Plotly from CDN (lite) to reduce size; full is also fine
    wp_register_script(
        'plotly',
        'https://cdn.plot.ly/plotly-2.27.0.min.js',
        array(),
        '2.27.0',
        true
    );

    // Our app script with cache-busting using file modification time
    $app_js_url = plugins_url('js/app.js', __FILE__);
    $app_js_path = plugin_dir_path(__FILE__) . 'js/app.js';
    $app_js_ver = file_exists($app_js_path) ? filemtime($app_js_path) : '0.1.1';

    wp_register_script(
        'ftm-simulator-app',
        $app_js_url,
        array('plotly'),
        $app_js_ver,
        true
    );

    // Pass API base to JS; default to localhost:5000, can be overridden via filter
    $default_api_base = 'http://127.0.0.1:5000';
    $api_base = apply_filters('ftm_simulator_api_base', $default_api_base);
    wp_localize_script('ftm-simulator-app', 'ftmSimulatorSettings', array(
        'apiBase' => esc_url_raw($api_base)
    ));
}
add_action('wp_enqueue_scripts', 'ftm_simulator_enqueue_assets');

function ftm_simulator_shortcode($atts) {
    // Ensure scripts are enqueued when shortcode is used
    wp_enqueue_script('plotly');
    wp_enqueue_script('ftm-simulator-app');

    // Unique wrapper id to avoid collisions
    $wrapper_id = 'ftm-simulator-root';

    ob_start();
    ?>
    <style>
    #<?php echo esc_attr($wrapper_id); ?> {
        max-width: 1400px;
        margin: 20px auto;
        font-family: Arial, sans-serif;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-controls {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-scenario-select {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-top: 6px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-grid-wrapper {
        position: relative;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        grid-template-rows: auto auto;
        gap: 20px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-grid-toggle {
        position: absolute;
        top: 50%;
        right: -18px;
        transform: translateY(-50%);
        width: 34px;
        height: 34px;
        border-radius: 50%;
        border: 1px solid #e0e0e0;
        background: #fff;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        cursor: pointer;
        line-height: 1;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-grid-toggle:hover {
        border-color: #d0d0d0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-plot {
        min-height: 460px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-upload {
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sliders-container {
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sliders-title {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        position: relative;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-help {
        display: inline-flex;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        border: 1px solid #999;
        color: #555;
        font-weight: bold;
        font-size: 12px;
        align-items: center;
        justify-content: center;
        cursor: help;
        user-select: none;
        background: #fff;
        position: relative;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-tooltip {
        position: absolute;
        top: calc(100% + 8px);
        left: 0;
        z-index: 1000;
        width: 540px;
        max-width: min(92vw, 540px);
        padding: 12px 14px;
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.12);
        opacity: 0;
        visibility: hidden;
        transform: translateY(-4px);
        transition: opacity 140ms ease, transform 140ms ease, visibility 140ms;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-help:hover .ftm-tooltip,
    #<?php echo esc_attr($wrapper_id); ?> .ftm-help:focus .ftm-tooltip {
        opacity: 1;
        visibility: visible;
        transform: translateY(0);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-tooltip p { margin: 0 0 8px 0; line-height: 1.35; }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-tooltip p:last-child { margin-bottom: 0; }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-tooltip strong { font-weight: normal; }

    /* Toolbar row combining scenario selector and action cards */
    #<?php echo esc_attr($wrapper_id); ?> .ftm-toolbar-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        margin-top: 12px;
    }

    /* Scenario selector as button-like toggles */
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sel-btn {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 12px;
        border: 1px solid #e0e0e0;
        border-radius: 18px;
        background: #fff;
        font-size: 14px;
        line-height: 1;
        cursor: pointer;
        user-select: none;
        transition: border-color 140ms ease, box-shadow 140ms ease, background-color 140ms ease;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sel-btn:hover {
        border-color: #d0d0d0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sel-btn.is-selected {
        background: #f7f7f7;
        border-color: #c8c8c8;
        box-shadow: inset 0 0 0 1px rgba(0,0,0,0.04);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-sel-btn input[type="checkbox"] {
        position: absolute;
        opacity: 0;
        pointer-events: none;
        width: 0;
        height: 0;
        margin: 0;
        padding: 0;
    }

    /* Card-style clickable buttons for custom scenario actions */
    #<?php echo esc_attr($wrapper_id); ?> .ftm-card-button {
        display: inline-flex;
        align-items: center;
        padding: 10px 14px;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        background: #fff;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        cursor: pointer;
        transition: box-shadow 140ms ease, border-color 140ms ease, transform 80ms ease;
        user-select: none;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-card-button:hover {
        border-color: #d0d0d0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-card-button:active {
        transform: translateY(1px);
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-card-button.is-disabled {
        opacity: 0.55;
        cursor: not-allowed;
        box-shadow: none;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-card-button button {
        background: transparent;
        border: none;
        padding: 0;
        margin: 0;
        font: inherit;
        color: inherit;
        pointer-events: none;
    }

    /* Mobile responsive: stack plots vertically on smaller screens */
    @media (max-width: 768px) {
        #<?php echo esc_attr($wrapper_id); ?> .ftm-grid {
            grid-template-columns: 1fr;
            grid-template-rows: auto;
        }
        #<?php echo esc_attr($wrapper_id); ?> .ftm-toolbar-row {
            flex-direction: column;
            align-items: stretch;
        }
        #<?php echo esc_attr($wrapper_id); ?> .ftm-scenario-select {
            justify-content: center;
        }
    }
    </style>

    <div id="<?php echo esc_attr($wrapper_id); ?>" data-api-base="<?php echo esc_attr(esc_url_raw(apply_filters('ftm_simulator_api_base', 'http://127.0.0.1:5000'))); ?>">
        <div class="ftm-controls">
            <div style="margin-left:auto" class="ftm-upload">
                <input type="file" id="ftm-upload-input" accept="application/json" />
                <button id="ftm-run-btn" disabled>Run</button>
            </div>
        </div>
        <div class="ftm-grid-wrapper" id="ftm-grid-wrapper">
            <div class="ftm-grid ftm-grid-page" id="ftm-grid-page-1">
                <div class="ftm-plot" id="ftm-plot-gwp"></div>
                <div class="ftm-plot" id="ftm-plot-automation"></div>
                <div class="ftm-plot" id="ftm-plot-ltr"></div>
                <div class="ftm-plot" id="ftm-plot-unemployment"></div>
            </div>
            <div class="ftm-grid ftm-grid-page" id="ftm-grid-page-2" style="display:none;">
                <div class="ftm-plot" id="ftm-plot2-a"></div>
                <div class="ftm-plot" id="ftm-plot2-b"></div>
                <div class="ftm-plot" id="ftm-plot2-c"></div>
                <div class="ftm-plot" id="ftm-plot2-d"></div>
            </div>
            <button id="ftm-grid-toggle" class="ftm-grid-toggle" type="button" aria-label="Next page">-&gt;</button>
        </div>
        <div class="ftm-toolbar-row">
            <div>
                <strong style="display:block; margin-bottom:6px;">Scenarios:</strong>
                <div class="ftm-scenario-select" id="ftm-scenario-select"></div>
            </div>
            <div style="display:flex; justify-content:flex-end; gap:8px;">
                <div class="ftm-card-button" id="ftm-add-custom-card" role="button" tabindex="0" aria-disabled="false">
                    <button id="ftm-add-custom-btn">Add custom scenario</button>
                </div>
                <div class="ftm-card-button is-disabled" id="ftm-run-custom-card" role="button" tabindex="0" aria-disabled="true">
                    <button id="ftm-run-custom-btn" disabled>Run custom scenario</button>
                </div>
            </div>
        </div>
        <div class="ftm-sliders" style="margin-top:16px;">
            <div class="ftm-sliders-title" style="font-weight:bold; margin-bottom:6px;">
                Model parameters
            </div>
            <div id="ftm-sliders-container" class="ftm-sliders-container"></div>
        </div>
    </div>
    <?php
    return ob_get_clean();
}
add_shortcode('ftm_simulator', 'ftm_simulator_shortcode');
