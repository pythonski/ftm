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
        max-width: 1200px;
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
        gap: 12px;
        margin-top: 6px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        grid-template-rows: auto auto;
        gap: 16px;
    }
    #<?php echo esc_attr($wrapper_id); ?> .ftm-plot {
        border: 1px solid #e0e0e0;
        padding: 8px;
        border-radius: 6px;
        background: #fff;
        min-height: 360px;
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
    </style>

    <div id="<?php echo esc_attr($wrapper_id); ?>" data-api-base="<?php echo esc_attr(esc_url_raw(apply_filters('ftm_simulator_api_base', 'http://127.0.0.1:5000'))); ?>">
        <div class="ftm-controls">
            <div>
                <strong>Scenarios:</strong>
                <div class="ftm-scenario-select" id="ftm-scenario-select"></div>
            </div>
            <div style="margin-left:auto" class="ftm-upload">
                <input type="file" id="ftm-upload-input" accept="application/json" />
                <button id="ftm-run-btn" disabled>Run</button>
            </div>
        </div>
        <div class="ftm-grid">
            <div class="ftm-plot" id="ftm-plot-gwp"></div>
            <div class="ftm-plot" id="ftm-plot-automation"></div>
            <div class="ftm-plot" id="ftm-plot-ltr"></div>
            <div class="ftm-plot" id="ftm-plot-unemployment"></div>
        </div>
        <div class="ftm-sliders" style="margin-top:16px;">
            <div style="font-weight:bold; margin-bottom:6px;">AGI training requirements</div>
            <div id="ftm-sliders-container" class="ftm-sliders-container"></div>
        </div>
    </div>
    <?php
    return ob_get_clean();
}
add_shortcode('ftm_simulator', 'ftm_simulator_shortcode');
